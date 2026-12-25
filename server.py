#!/usr/bin/env python3
"""Local FastAPI studio backend for magicDJ."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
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
    normalize_fx,
    render_previews_for_gap,
    render_single_preview,
)

PLAN_PATH = BASE_DIR / "mix_plan.json"
STATIC_DIR = BASE_DIR / "static"
DEFAULT_FOLDER = "/Users/derek/Desktop/music"

# Dedicated single-thread executor so MLX Metal streams stay pinned to one thread
_STEM_EXECUTOR = ThreadPoolExecutor(max_workers=1)

app = FastAPI(title="magicDJ")


class ScanRequest(BaseModel):
    folder: str = DEFAULT_FOLDER
    model: str = "final0"
    with_stems: bool = False


class PlanPayload(BaseModel):
    tracks: list[dict]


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
        "window_bars": 6,
        "beats": 8,
        "bpm_factor": 1.0,
        "transition": "auto",
        "fx": normalize_fx(None, "bass_swap"),
    }


def load_plan() -> dict:
    metas = load_all_meta()
    if PLAN_PATH.exists():
        plan = json.loads(PLAN_PATH.read_text())
        plan["tracks"] = [t for t in plan.get("tracks", []) if t.get("id") in metas]
        return plan
    plan = {"tracks": [default_entry(m) for m in metas.values()]}
    PLAN_PATH.write_text(json.dumps(plan, indent=2))
    return plan


def save_plan(plan: dict) -> None:
    PLAN_PATH.write_text(json.dumps(plan, indent=2))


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
def get_state():
    metas = load_all_meta()
    plan = load_plan()
    last_export = None
    mix_path = OUT_DIR / "my_krnb_mix.m4a"
    tl_path = OUT_DIR / "tracklist.txt"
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


@app.post("/api/scan")
def scan_folder(req: ScanRequest):
    folder = Path(req.folder).expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder not found: {folder}")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    if not files:
        raise HTTPException(status_code=400, detail="No supported audio files found in folder.")

    analyzed = analyze_paths(files, model_name=req.model, device="auto", with_stems=False)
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
    return {"plan": plan, "metas": metas, "count": len(analyzed)}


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
    save_plan(plan)
    return {"plan": plan}


@app.post("/api/ai-mix")
def ai_mix_director(req: AIMixRequest):
    metas = load_all_meta()
    if len(metas) < 2:
        raise HTTPException(status_code=400, detail="Analyze at least 2 tracks first.")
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

    plan = {"tracks": result["tracks"]}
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
        res = export_full_mix(plan, "my_krnb_mix.m4a")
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
