#!/usr/bin/env python3
"""Local FastAPI studio backend for magicDJ."""
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from analyze import (
    SUPPORTED_EXTS,
    analyze_paths,
    load_all_meta,
    refresh_track_analysis,
    separate_stems,
    stem_paths,
)
from director import has_anthropic_key, run_claude_director, run_local_director
from highlights import build_highlight_plan
from engine import (
    ALL_MODES,
    AUDITION_PACK,
    BASE_DIR,
    BASE_MODES,
    DEFAULT_FX,
    DELAY_DIVS,
    OUT_DIR,
    PRESET_FX,
    PRESET_GROUPS,
    PREVIEW_DIR,
    auto_order_tracks,
    export_full_mix,
    is_harmonic,
    shift_camelot,
    render_previews_for_gap,
    render_single_preview,
)

PLAN_PATH = BASE_DIR / "mix_plan.json"
PLAYLIST_DIR = BASE_DIR / "playlists"
HISTORY_DIR = BASE_DIR / "cache" / "history"
HISTORY_KEEP = 20
STATIC_DIR = BASE_DIR / "static"
DEFAULT_FOLDER = str(Path.home() / "Desktop" / "music")

# Dedicated single-thread executor so MLX Metal streams stay pinned to one thread
_STEM_EXECUTOR = ThreadPoolExecutor(max_workers=1)

app = FastAPI(title="magicDJ")


@app.middleware("http")
async def reject_cross_site(request: Request, call_next):
    """Block other websites from driving the local API."""
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD", "OPTIONS") and origin:
        if urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-site request blocked"}, status_code=403)
    return await call_next(request)


# Rejects other host names, which is how DNS rebinding reaches a local server.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


class ScanRequest(BaseModel):
    folder: str = DEFAULT_FOLDER
    model: str = "final0"
    with_stems: bool = False


class PlanPayload(BaseModel):
    tracks: list[dict]
    name: str | None = None


class PlaylistRequest(BaseModel):
    name: str
    tracks: list[dict] | None = None


class AIMixRequest(BaseModel):
    engine: str = "local"  # "claude" | "local"
    prompt: str = ""
    seg_target_s: float = 90.0
    api_key: str | None = None
    model: str | None = None


def default_entry(meta: dict) -> dict:
    dur = float(meta["duration"])
    sug_in = float(meta.get("suggested_in", 0.0))
    sug_out = float(meta.get("suggested_out", min(dur - 2.0, 100.0) if dur > 20 else dur))
    return {
        "id": meta["id"],
        "rough_in": round(sug_in, 2),
        "rough_out": round(sug_out, 2),
        "window_bars": 2,
        "beats": 8,
        "bpm_factor": 1.0,
        "transition": "auto",
    }


def write_plan_file(path: Path, plan: dict) -> None:
    """Write via a temp file so a reader never sees half a plan."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(plan, indent=2))
    tmp.replace(path)


def clean_name(name: str) -> str:
    s = re.sub(r"[^\w \-]", "", unicodedata.normalize("NFC", name or "")).strip()[:60]
    if not s:
        raise HTTPException(status_code=400, detail="Playlist name needs letters or numbers.")
    return s


def snapshot() -> None:
    """Keep a copy of the current plan so the next change can be undone."""
    if not PLAN_PATH.exists():
        return
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    (HISTORY_DIR / f"{time.time_ns()}.json").write_text(PLAN_PATH.read_text())
    for old in sorted(HISTORY_DIR.glob("*.json"))[:-HISTORY_KEEP]:
        old.unlink()


def load_plan() -> dict:
    metas = load_all_meta()
    if PLAN_PATH.exists():
        plan = json.loads(PLAN_PATH.read_text())
        plan["tracks"] = [t for t in plan.get("tracks", []) if t.get("id") in metas]
        return plan
    plan = {"tracks": [default_entry(m) for m in metas.values()]}
    if metas:
        write_plan_file(PLAN_PATH, plan)
    return plan


def save_plan(plan: dict) -> None:
    """Save the plan, keeping entries whose files are temporarily unavailable."""
    tracks = list(plan["tracks"])
    if PLAN_PATH.exists():
        metas = load_all_meta()
        have = {t.get("id") for t in tracks}
        for i, old in enumerate(json.loads(PLAN_PATH.read_text()).get("tracks", [])):
            if old.get("id") not in metas and old.get("id") not in have:
                tracks.insert(min(i, len(tracks)), old)
    if tracks or PLAN_PATH.exists():
        write_plan_file(PLAN_PATH, {"tracks": tracks})


def _config_payload() -> dict:
    return {
        "default_folder": DEFAULT_FOLDER,
        "base_modes": BASE_MODES,
        "delay_divs": list(DELAY_DIVS.keys()),
        "default_fx": DEFAULT_FX,
        "preset_groups": PRESET_GROUPS,
        "preset_fx": PRESET_FX,
        "all_modes": ALL_MODES,
        "audition_pack": AUDITION_PACK,
        "claude_key_configured": has_anthropic_key(),
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def get_config():
    return _config_payload()


@app.get("/api/state")
def get_state(playlist: str = ""):
    metas = load_all_meta()
    plan = load_plan()
    last_export = None
    stem = clean_name(playlist) if playlist else "my_krnb_mix"
    mix_path = OUT_DIR / f"{stem}.m4a"
    tl_path = OUT_DIR / ("tracklist.txt" if stem == "my_krnb_mix" else f"{stem}.tracklist.txt")
    if mix_path.exists():
        last_export = {
            "filename": mix_path.name,
            "size_mb": round(mix_path.stat().st_size / (1024 * 1024), 2),
            "tracklist": tl_path.read_text() if tl_path.exists() else "",
            "ts": int(mix_path.stat().st_mtime),
        }
    return {
        "plan": plan,
        "metas": metas,
        "last_export": last_export,
        "config": _config_payload(),
    }


@app.post("/api/plan")
def update_plan(payload: PlanPayload):
    plan = {"tracks": payload.tracks}
    save_plan(plan)
    return {"ok": True}


@app.get("/api/playlists")
def list_playlists():
    names = sorted(p.stem for p in PLAYLIST_DIR.glob("*.json")) if PLAYLIST_DIR.exists() else []
    return {"playlists": names, "can_undo": any(HISTORY_DIR.glob("*.json"))}


@app.post("/api/playlists/save")
def save_playlist(req: PlaylistRequest):
    name = clean_name(req.name)
    if req.tracks is not None:
        save_plan({"tracks": req.tracks})
    # The Mac disk ignores case: keep the existing spelling when replacing a playlist.
    name = next((p.stem for p in PLAYLIST_DIR.glob("*.json") if p.stem.casefold() == name.casefold()), name)
    write_plan_file(PLAYLIST_DIR / f"{name}.json", json.loads(PLAN_PATH.read_text()))
    return {"name": name}


@app.post("/api/playlists/load")
def load_playlist(req: PlaylistRequest):
    path = PLAYLIST_DIR / f"{clean_name(req.name)}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Playlist not found")
    snapshot()
    write_plan_file(PLAN_PATH, json.loads(path.read_text()))
    return {"plan": load_plan()}


@app.post("/api/undo")
def undo():
    history = sorted(HISTORY_DIR.glob("*.json"))
    if not history:
        raise HTTPException(status_code=400, detail="Nothing to undo.")
    write_plan_file(PLAN_PATH, json.loads(history[-1].read_text()))
    history[-1].unlink()
    return {"plan": load_plan()}


@app.post("/api/scan")
def scan_folder(req: ScanRequest):
    folder = Path(req.folder).expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder not found: {folder}")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    if not files:
        raise HTTPException(status_code=400, detail="No supported audio files found in folder.")

    skipped: list[str] = []
    analyzed = analyze_paths(files, model_name=req.model, device="auto", with_stems=False, errors=skipped)
    if req.with_stems:
        def _do_batch():
            for m in analyzed:
                separate_stems(m["id"], Path(m["wav"]))
                refresh_track_analysis(m)
        _STEM_EXECUTOR.submit(_do_batch).result()

    metas = load_all_meta()
    plan = load_plan()
    existing_ids = {t["id"] for t in plan["tracks"]}
    for m in analyzed:
        fresh = metas.get(m["id"], m)
        if m["id"] not in existing_ids:
            plan["tracks"].append(default_entry(fresh))
            existing_ids.add(m["id"])
    save_plan(plan)
    return {"plan": plan, "metas": metas, "count": len(analyzed), "skipped": skipped}


def _separate_and_refresh_one(tid: str) -> dict:
    metas = load_all_meta()
    if tid not in metas:
        raise FileNotFoundError("Track not found")
    m = metas[tid]
    separate_stems(tid, Path(m["wav"]))
    return refresh_track_analysis(m)


@app.post("/api/stems/{tid}")
def extract_stems_one(tid: str):
    try:
        updated = _STEM_EXECUTOR.submit(_separate_and_refresh_one, tid).result()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"meta": updated}


@app.post("/api/stems-all")
def extract_stems_all():
    metas = load_all_meta()
    if not metas:
        raise HTTPException(status_code=400, detail="No analyzed tracks yet.")

    def _run_all():
        updated = {}
        for tid, m in metas.items():
            separate_stems(tid, Path(m["wav"]))
            updated[tid] = refresh_track_analysis(m)
        return updated

    try:
        updated = _STEM_EXECUTOR.submit(_run_all).result()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"metas": updated, "count": len(updated)}


@app.get("/api/stem-audio/{tid}/{kind}")
def stream_stem_audio(tid: str, kind: str):
    if kind not in ("vocals", "no_vocals"):
        raise HTTPException(status_code=400, detail="kind must be 'vocals' or 'no_vocals'")
    sp = stem_paths(tid)
    p = sp[kind]
    if not p.exists():
        raise HTTPException(status_code=404, detail="Stem not extracted yet")
    return FileResponse(p, media_type="audio/wav")


@app.post("/api/auto-order")
def reorder_tracks(payload: PlanPayload):
    metas = load_all_meta()
    ordered = auto_order_tracks(payload.tracks, metas)
    plan = {"tracks": ordered}
    snapshot()
    save_plan(plan)
    return {"plan": plan}


@app.post("/api/highlights")
def highlight_mix(payload: PlanPayload):
    """Pick each track's hook, order by key and tempo, and use smooth transitions."""
    metas = load_all_meta()
    entries = [t for t in payload.tracks if t.get("id") in metas]
    if len(entries) < 2:
        raise HTTPException(status_code=400, detail="Add at least 2 tracks first.")
    save_plan({"tracks": payload.tracks})
    snapshot()
    plan = {"tracks": build_highlight_plan(entries, metas, is_harmonic, shift_camelot)}
    save_plan(plan)
    return {"plan": plan}


@app.post("/api/ai-mix")
def ai_mix_director(req: AIMixRequest):
    metas = load_all_meta()
    if len(metas) < 2:
        raise HTTPException(status_code=400, detail="Analyze at least 2 tracks first.")
    # Direct the tracks in the current playlist, not the whole library.
    current = load_plan()["tracks"]
    in_plan = {t["id"] for t in current}
    shifts = {t["id"]: int(t["key_shift"]) for t in current if t.get("key_shift")}
    if len(in_plan) >= 2:
        metas = {tid: m for tid, m in metas.items() if tid in in_plan}
    metas = {
        tid: {**m, "camelot": shift_camelot(m["camelot"], shifts[tid])} if tid in shifts else m
        for tid, m in metas.items()
    }
    try:
        if req.engine == "claude":
            result = run_claude_director(
                metas,
                prompt=req.prompt,
                seg_target_s=req.seg_target_s,
                api_key=req.api_key,
                model=req.model,
            )
        else:
            result = run_local_director(
                metas,
                prompt=req.prompt,
                seg_target_s=req.seg_target_s,
            )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    for t in result["tracks"]:
        if t["id"] in shifts:
            t["key_shift"] = shifts[t["id"]]
    plan = {"tracks": result["tracks"]}
    snapshot()
    save_plan(plan)
    return {
        "plan": plan,
        "engine_used": result["engine_used"],
        "mix_title": result["mix_title"],
        "notes": result["notes"],
    }


@app.get("/api/audio/{tid}")
def stream_audio(tid: str):
    metas = load_all_meta()
    if tid not in metas:
        raise HTTPException(status_code=404, detail="Track not found")
    return FileResponse(metas[tid]["source"])


@app.post("/api/preview-custom/{gap_idx}")
def build_custom_preview(gap_idx: int, payload: PlanPayload):
    plan = {"tracks": payload.tracks}
    save_plan(plan)
    try:
        info = render_single_preview(plan, gap_idx)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    stamp = int(time.time() * 1000)
    info["url"] = f"/api/preview-file/{info['filename']}?t={stamp}"
    return info


@app.post("/api/preview/{gap_idx}")
def build_preview(
    gap_idx: int,
    payload: PlanPayload,
    mode: str = Query("pack", pattern="^(pack|all)$"),
):
    plan = {"tracks": payload.tracks}
    save_plan(plan)
    try:
        modes = ALL_MODES if mode == "all" else None
        info = render_previews_for_gap(plan, gap_idx, modes=modes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    stamp = int(time.time() * 1000)
    for p in info["previews"]:
        p["url"] = f"/api/preview-file/{p['filename']}?t={stamp}"
    return info


@app.get("/api/preview-file/{filename}")
def get_preview_file(filename: str):
    path = PREVIEW_DIR / Path(filename).name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(path, media_type="audio/wav")


@app.post("/api/export")
def run_export(payload: PlanPayload):
    plan = {"tracks": payload.tracks}
    save_plan(plan)
    try:
        output = f"{clean_name(payload.name)}.m4a" if payload.name else "my_krnb_mix.m4a"
        res = export_full_mix(plan, output)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    res["url"] = f"/api/export-file/{res['filename']}?t={int(time.time() * 1000)}"
    return res


@app.get("/api/export-file/{filename}")
def get_export_file(filename: str):
    path = OUT_DIR / Path(filename).name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Export not found")
    return FileResponse(path, filename=path.name)
