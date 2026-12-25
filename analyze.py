#!/usr/bin/env python3
"""Analyze local audio files with CPJKU/beat_this, librosa sections/key, and optional demucs-mlx stems."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from beat_this.inference import File2Beats
from scipy.signal import butter, sosfiltfilt

SR = 44100
BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
WAV_DIR = CACHE_DIR / "wav"
META_DIR = CACHE_DIR / "meta"
STEMS_DIR = CACHE_DIR / "stems"
SUPPORTED_EXTS = {".mp3", ".m4a", ".wav", ".flac", ".aiff", ".aif", ".ogg"}

KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CAMELOT_MAJOR = {0: "8B", 7: "9B", 2: "10B", 9: "11B", 4: "12B", 11: "1B",
                 6: "2B", 1: "3B", 8: "4B", 3: "5B", 10: "6B", 5: "7B"}
CAMELOT_MINOR = {9: "8A", 4: "9A", 11: "10A", 6: "11A", 1: "12A", 8: "1A",
                 3: "2A", 10: "3A", 5: "4A", 0: "5A", 7: "6A", 2: "7A"}

_BRACKET_NOISE = re.compile(
    r"[\[\(][^\]\)]*(?:color\s*coded|han[\s•·/+_-]*rom|rom[\s•·/+_-]*eng|hangul|romaniz|lyrics?|가사|official\s*(?:mv|audio|video))[^\]\)]*[\]\)]",
    re.IGNORECASE,
)


def track_id(path: Path) -> str:
    h = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:8]
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in path.stem).strip("_")
    return f"{safe[:40]}_{h}"


def clean_display_title(stem: str) -> str:
    s = _BRACKET_NOISE.sub("", stem)
    s = re.sub(r"\bLyrics\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s{2,}", " ", s).strip(" -–—·•")
    return s or stem


def parse_artist(stem: str) -> str:
    cleaned = clean_display_title(stem)
    for sep in (" - ", " – ", ".-"):
        if sep in cleaned:
            return cleaned.split(sep, 1)[0].strip(" '\"")
    return ""


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def source_signature(src: Path) -> list[int]:
    st = src.stat()
    return [st.st_size, st.st_mtime_ns]


def decode_to_wav(src: Path, dst: Path, force: bool = False) -> None:
    if dst.exists() and not force:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.tmp.wav")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(src),
                "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(tmp),
            ],
            check=True,
        )
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def estimate_key(wav_path: Path) -> tuple[str, str]:
    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    best_r, best_name, best_cam = -2.0, "C major", "8B"
    for tonic in range(12):
        for mode, prof, cam_map in (
            ("major", KS_MAJOR, CAMELOT_MAJOR),
            ("minor", KS_MINOR, CAMELOT_MINOR),
        ):
            r = float(np.corrcoef(chroma, np.roll(prof, tonic))[0, 1])
            if r > best_r:
                best_r = r
                best_name = f"{NOTE_NAMES[tonic]} {mode}"
                best_cam = cam_map[tonic]
    return best_name, best_cam


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    return "mps" if torch.backends.mps.is_available() else "cpu"


def stem_paths(tid: str) -> dict[str, Path]:
    d = STEMS_DIR / tid
    return {"dir": d, "vocals": d / "vocals.wav", "no_vocals": d / "no_vocals.wav"}


def has_stems(tid: str) -> bool:
    sp = stem_paths(tid)
    return sp["vocals"].exists() and sp["no_vocals"].exists()


def separate_stems(
    tid: str,
    wav_path: Path,
    model_name: str = "htdemucs",
    shifts: int = 0,
    force: bool = False,
) -> dict[str, str]:
    """Run demucs-mlx on Apple Silicon and cache vocals.wav + no_vocals.wav."""
    sp = stem_paths(tid)
    if not force and sp["vocals"].exists() and sp["no_vocals"].exists():
        print(f"[stems cached] {tid}")
        return {"vocals": str(sp["vocals"]), "no_vocals": str(sp["no_vocals"])}

    # Lazy import because demucs_mlx initializes MLX/Metal on import
    from demucs_mlx import Separator

    sp["dir"].mkdir(parents=True, exist_ok=True)
    print(f"[stems] Separating {wav_path.name} with demucs-mlx ({model_name}, shifts={shifts}) ...")
    sep = Separator(model=model_name, shifts=shifts, overlap=0.25, progress=False)
    try:
        mix_np, stems = sep.separate_audio_file(str(wav_path), return_mx=False)
    finally:
        sep.close()

    vocals = np.asarray(stems["vocals"], dtype=np.float32)  # (C, T)
    inst = np.zeros_like(vocals, dtype=np.float32)
    for k, arr in stems.items():
        if k != "vocals":
            inst += np.asarray(arr, dtype=np.float32)

    # Guard against clipping while keeping exact relative gain between stems
    peak = max(float(np.max(np.abs(vocals))), float(np.max(np.abs(inst))), 1e-6)
    if peak > 0.99:
        scale = 0.98 / peak
        vocals *= scale
        inst *= scale

    sr_out = int(sep.samplerate)
    for key, audio in (("vocals", vocals), ("no_vocals", inst)):
        tmp = sp[key].with_name(f".{key}.tmp.wav")
        sf.write(str(tmp), audio.T, sr_out, subtype="PCM_16")
        tmp.replace(sp[key])
    print(f"  -> saved vocals.wav & no_vocals.wav ({sr_out} Hz)")
    return {"vocals": str(sp["vocals"]), "no_vocals": str(sp["no_vocals"])}


def _norm01(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if len(arr) == 0:
        return arr
    lo = float(np.percentile(arr, 5))
    hi = float(np.percentile(arr, 98))
    if hi - lo < 1e-6:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _bar_bounds(downbeats: list[float], bpm: float, duration: float) -> list[tuple[float, float]]:
    bar_dur = (60.0 / max(bpm, 40.0)) * 4.0
    if len(downbeats) >= 3:
        pts = [0.0] + [float(d) for d in downbeats if 0.25 < d < duration - 0.25] + [duration]
        bounds = []
        for a, b in zip(pts[:-1], pts[1:]):
            if b - a >= 0.4:
                bounds.append((a, b))
        if len(bounds) >= 3:
            return bounds
    # Fallback regular 4-beat bars
    pts = list(np.arange(0.0, duration, bar_dur))
    if not pts or duration - pts[-1] > 0.4:
        pts.append(duration)
    return [(float(a), float(b)) for a, b in zip(pts[:-1], pts[1:]) if b - a >= 0.4]


def compute_sections_and_profile(
    wav_path: Path,
    downbeats: list[float],
    bpm: float,
    duration: float,
    vocals_path: Path | None = None,
) -> dict:
    """Compute bar-level energy/vocal/bass profile, phrase sections, and suggested In/Out."""
    sr_an = 22050
    y, _ = librosa.load(str(wav_path), sr=sr_an, mono=True)
    vocal_source = "bandpass"
    if vocals_path and vocals_path.exists():
        yv, _ = librosa.load(str(vocals_path), sr=sr_an, mono=True)
        n = min(len(y), len(yv))
        yv = yv[:n]
        y = y[:n]
        vocal_source = "demucs"
    else:
        sos_v = butter(3, [300, 3500], btype="band", fs=sr_an, output="sos")
        yv = sosfiltfilt(sos_v, y).astype(np.float32) if len(y) > 64 else y

    sos_low = butter(3, 200, btype="low", fs=sr_an, output="sos")
    y_low = sosfiltfilt(sos_low, y).astype(np.float32) if len(y) > 64 else y

    # Frame features for structural segmentation
    hop = 512
    mfcc = librosa.feature.mfcc(y=y, sr=sr_an, n_mfcc=13, hop_length=hop)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr_an, hop_length=hop)

    bounds = _bar_bounds(downbeats, bpm, duration)
    n_bars = len(bounds)
    energies, basses, vocals = [], [], []
    bar_vecs = []

    for a, b in bounds:
        i0, i1 = max(0, int(a * sr_an)), min(len(y), int(b * sr_an))
        if i1 - i0 < 64:
            energies.append(0.0)
            basses.append(0.0)
            vocals.append(0.0)
        else:
            energies.append(float(np.sqrt(np.mean(y[i0:i1] ** 2) + 1e-12)))
            basses.append(float(np.sqrt(np.mean(y_low[i0:i1] ** 2) + 1e-12)))
            vocals.append(float(np.sqrt(np.mean(yv[i0:i1] ** 2) + 1e-12)))

        f0 = max(0, int(a * sr_an / hop))
        f1 = max(f0 + 1, min(mfcc.shape[1], int(b * sr_an / hop)))
        mv = mfcc[:, f0:f1].mean(axis=1)
        cv = chroma[:, f0:f1].mean(axis=1)
        bar_vecs.append(np.concatenate([mv, cv * 2.5]))

    en_n = _norm01(np.array(energies))
    ba_n = _norm01(np.array(basses))
    vo_n = _norm01(np.array(vocals))

    # Build bar feature matrix and run agglomerative segmentation
    raw_sections: list[tuple[int, int]] = []
    if n_bars >= 8:
        X = np.vstack(bar_vecs).T  # (feat, n_bars)
        X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-6)
        # Include smoothed energy + vocal so sections track musical dynamics
        dyn = np.vstack([en_n, vo_n]) * 1.4
        feat_mat = np.vstack([X, dyn])
        k = int(np.clip(round(duration / 28.0), 4, min(8, max(4, n_bars // 4))))
        seg_idx = list(librosa.segment.agglomerative(feat_mat, k))
        seg_idx = sorted(set([0] + [int(s) for s in seg_idx if 0 < int(s) < n_bars] + [n_bars]))

        # Merge tiny segments (< 4 bars) into previous/next neighbor
        segs = [(a, b) for a, b in zip(seg_idx[:-1], seg_idx[1:])]
        merged: list[tuple[int, int]] = []
        for a, b in segs:
            if b - a < 4 and merged:
                pa, _ = merged[-1]
                merged[-1] = (pa, b)
            else:
                merged.append((a, b))
        if len(merged) >= 2 and (merged[0][1] - merged[0][0]) < 4:
            merged[1] = (merged[0][0], merged[1][1])
            merged = merged[1:]
        raw_sections = merged
    else:
        raw_sections = [(0, n_bars)]

    # Describe sections + repetition cosine similarity for labeling
    vec_arr = np.vstack(bar_vecs) if bar_vecs else np.zeros((1, 25))
    sec_stats = []
    for a, b in raw_sections:
        sv = vec_arr[a:b].mean(axis=0)
        sv_norm = sv / (np.linalg.norm(sv) + 1e-6)
        sec_stats.append({
            "bar_start": a,
            "bar_end": b,
            "bars": b - a,
            "start": round(bounds[a][0], 2),
            "end": round(bounds[b - 1][1], 2),
            "energy": round(float(en_n[a:b].mean()), 3),
            "vocal": round(float(vo_n[a:b].mean()), 3),
            "bass": round(float(ba_n[a:b].mean()), 3),
            "_vec": sv_norm,
        })

    # Repetition score per section against other sections
    n_sec = len(sec_stats)
    for i, s in enumerate(sec_stats):
        sims = [
            float(np.dot(s["_vec"], sec_stats[j]["_vec"]))
            for j in range(n_sec) if j != i
        ]
        s["_rep"] = max(sims) if sims else 0.0

    # Heuristic K-R&B / pop section labels
    chorus_scores = [s["energy"] * 0.65 + s["_rep"] * 0.35 for s in sec_stats]
    med_en = float(np.median([s["energy"] for s in sec_stats])) if sec_stats else 0.5
    top_thresh = max(med_en + 0.08, float(np.percentile(chorus_scores, 65))) if n_sec >= 3 else 0.6

    for i, s in enumerate(sec_stats):
        dur_s = s["end"] - s["start"]
        if i == 0 and (s["energy"] < med_en + 0.05 or dur_s <= 24.0):
            s["label"] = "intro"
        elif i == n_sec - 1 and (s["energy"] < med_en + 0.05 or dur_s <= 28.0):
            s["label"] = "outro"
        elif chorus_scores[i] >= top_thresh and s["energy"] >= med_en:
            s["label"] = "chorus"
        elif i >= n_sec - 2 and s["energy"] < med_en - 0.02 and n_sec >= 5:
            s["label"] = "bridge"
        elif s["vocal"] < 0.25 and dur_s <= 28.0:
            s["label"] = "break"
        else:
            s["label"] = "verse"

    # Ensure at least one chorus if none qualified
    if sec_stats and not any(s["label"] == "chorus" for s in sec_stats):
        mid = range(1, max(2, n_sec - 1)) if n_sec >= 3 else range(n_sec)
        best_c = max(mid, key=lambda idx: sec_stats[idx]["energy"])
        sec_stats[best_c]["label"] = "chorus"

    # Label rising section right before a chorus as pre-chorus
    for i in range(n_sec - 1):
        if (
            sec_stats[i]["label"] == "verse"
            and sec_stats[i + 1]["label"] == "chorus"
            and sec_stats[i]["energy"] >= med_en - 0.05
            and (sec_stats[i]["end"] - sec_stats[i]["start"]) <= 28.0
        ):
            sec_stats[i]["label"] = "pre-chorus"

    sections = [
        {
            "label": s["label"],
            "start": s["start"],
            "end": s["end"],
            "bars": s["bars"],
            "energy": s["energy"],
            "vocal": s["vocal"],
            "bass": s["bass"],
        }
        for s in sec_stats
    ]

    # Pick suggested YOUNAP-style highlight (~65-110s, hits chorus, clean low-vocal exit)
    sug_in, sug_out = 0.0, min(duration, 95.0)
    if duration > 30.0 and sec_stats:
        target_len = float(np.clip(duration * 0.55, 65.0, 110.0))
        best_score = -1e9
        for i in range(n_sec):
            for j in range(i, n_sec):
                t0 = sec_stats[i]["start"]
                t1 = sec_stats[j]["end"]
                span = t1 - t0
                if span < 35.0 or span > min(duration, 145.0):
                    continue
                labels = [sec_stats[k]["label"] for k in range(i, j + 1)]
                has_ch = 1.0 if "chorus" in labels else 0.0
                len_pen = abs(span - target_len) / 40.0
                entry_bonus = 0.35 if sec_stats[i]["label"] in ("intro", "verse", "chorus") else 0.0
                # Vocal activity right before t1 (prefer low vocal tail)
                end_bar = max(0, sec_stats[j]["bar_end"] - 1)
                exit_vocal = float(vo_n[end_bar]) if end_bar < len(vo_n) else 0.5
                score = has_ch * 1.6 + entry_bonus - 0.55 * len_pen - 0.45 * exit_vocal
                if score > best_score:
                    best_score = score
                    sug_in, sug_out = t0, t1

    # Compact per-bar profile (rounded to 2 decimals for small JSON & LLM context)
    bar_profile = {
        "t": [round((a + b) * 0.5, 2) for a, b in bounds],
        "energy": [round(float(x), 2) for x in en_n],
        "vocal": [round(float(x), 2) for x in vo_n],
        "bass": [round(float(x), 2) for x in ba_n],
    }

    return {
        "sections": sections,
        "bar_profile": bar_profile,
        "suggested_in": round(float(sug_in), 2),
        "suggested_out": round(float(sug_out), 2),
        "has_stems": bool(vocals_path and vocals_path.exists()),
        "vocal_source": vocal_source,
    }


def refresh_track_analysis(meta: dict) -> dict:
    """Recompute sections, bar profile, and stem flags for an already-analyzed track."""
    tid = meta["id"]
    wav_path = Path(meta["wav"])
    meta_path = META_DIR / f"{tid}.json"
    sp = stem_paths(tid)
    voc_path = sp["vocals"] if sp["vocals"].exists() else None
    extra = compute_sections_and_profile(
        wav_path, meta.get("downbeats", []), float(meta["bpm"]), float(meta["duration"]), voc_path
    )
    meta.update(extra)
    meta["display_title"] = clean_display_title(meta.get("title", tid))
    if sp["vocals"].exists() and sp["no_vocals"].exists():
        meta["stems"] = {"vocals": str(sp["vocals"]), "no_vocals": str(sp["no_vocals"])}
    else:
        meta["stems"] = None
    write_json_atomic(meta_path, meta)
    return meta


def analyze_paths(
    paths: list[Path],
    model_name: str = "final0",
    device: str = "auto",
    force: bool = False,
    with_stems: bool = False,
    stem_model: str = "htdemucs",
    errors: list[str] | None = None,
) -> list[dict]:
    """Analyze audio files and return their metadata dicts (cached in cache/meta).

    A file that fails is reported in `errors` and does not stop the others.
    """
    META_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    dev = pick_device(device)
    model = None
    results = []

    def analyze_one(src: Path) -> dict:
        nonlocal model, dev
        tid = track_id(src)
        wav_path = WAV_DIR / f"{tid}.wav"
        meta_path = META_DIR / f"{tid}.json"

        signature = source_signature(src)
        meta = None
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
            except json.JSONDecodeError:
                print(f"[warn] unreadable cache entry, re-analyzing: {src.name}")
        # A replaced source file invalidates the decoded audio and stems.
        changed = bool(meta) and meta.get("source_signature", signature) != signature

        if meta and wav_path.exists() and not force and not changed:
            if "source_signature" not in meta:
                meta["source_signature"] = signature
                write_json_atomic(meta_path, meta)
            needs_refresh = "sections" not in meta or "display_title" not in meta
            if with_stems and not has_stems(tid):
                separate_stems(tid, wav_path, model_name=stem_model)
                needs_refresh = True
            if needs_refresh:
                meta = refresh_track_analysis(meta)
            print(
                f"[cached] {clean_display_title(src.stem)} -> "
                f"{meta['bpm']:.2f} BPM | {meta['camelot']} | stems={meta.get('has_stems', False)}"
            )
            return meta

        print(f"[analyze] {src.name} ({model_name} on {dev}) ...")
        had_stems = has_stems(tid)
        decode_to_wav(src, wav_path, force=force or changed)
        if changed:
            sp_old = stem_paths(tid)
            sp_old["vocals"].unlink(missing_ok=True)
            sp_old["no_vocals"].unlink(missing_ok=True)
        info = sf.info(str(wav_path))

        if model is None:
            model = File2Beats(checkpoint_path=model_name, device=dev, dbn=False)

        try:
            beats, downbeats = model(str(wav_path))
        except Exception as e:
            if dev != "cpu":
                print(f"  [warn] {dev} failed ({e}); switching to cpu")
                dev = "cpu"
                model = File2Beats(checkpoint_path=model_name, device="cpu", dbn=False)
                beats, downbeats = model(str(wav_path))
            else:
                raise

        beats_list = [round(float(t), 4) for t in beats]
        downbeats_list = [round(float(t), 4) for t in downbeats]

        if len(beats_list) >= 2:
            diffs = np.diff(beats_list)
            valid = diffs[(diffs > 0.25) & (diffs < 1.5)]
            if len(valid):
                med_d = float(np.median(valid))
                inliers = valid[np.abs(valid - med_d) <= 0.10 * med_d]
                bpm = float(60.0 / np.mean(inliers)) if len(inliers) else float(60.0 / med_d)
            else:
                bpm = 100.0
        else:
            bpm = 100.0

        key_name, camelot = estimate_key(wav_path)
        stems_info = None
        voc_path = None
        if with_stems or (changed and had_stems):
            stems_info = separate_stems(tid, wav_path, model_name=stem_model, force=force)
            voc_path = Path(stems_info["vocals"])
        elif has_stems(tid):
            sp = stem_paths(tid)
            stems_info = {"vocals": str(sp["vocals"]), "no_vocals": str(sp["no_vocals"])}
            voc_path = sp["vocals"]

        extra = compute_sections_and_profile(
            wav_path, downbeats_list, bpm, float(info.duration), voc_path
        )
        meta = {
            "id": tid,
            "title": src.stem,
            "display_title": clean_display_title(src.stem),
            "artist": parse_artist(src.stem),
            "source": str(src),
            "source_signature": signature,
            "wav": str(wav_path),
            "duration": round(float(info.duration), 3),
            "bpm": round(bpm, 2),
            "key": key_name,
            "camelot": camelot,
            "beats": beats_list,
            "downbeats": downbeats_list,
            "stems": stems_info,
            **extra,
        }
        write_json_atomic(meta_path, meta)
        print(
            f"  -> {meta['bpm']:.2f} BPM | {camelot} ({key_name}) | "
            f"{len(beats_list)} beats, {len(downbeats_list)} downbeats | "
            f"{len(meta['sections'])} sections | stems={meta['has_stems']}"
        )
        return meta

    for raw in paths:
        src = Path(raw).expanduser().resolve()
        # "._name" files are macOS metadata sidecars, not audio.
        if src.name.startswith(".") or not src.exists() or src.suffix.lower() not in SUPPORTED_EXTS:
            continue
        try:
            results.append(analyze_one(src))
        except Exception as e:
            print(f"[skip] {src.name}: {type(e).__name__}")
            if errors is not None:
                errors.append(src.name)

    return results


def load_all_meta() -> dict[str, dict]:
    if not META_DIR.exists():
        return {}
    out = {}
    for p in sorted(META_DIR.glob("*.json")):
        try:
            m = json.loads(p.read_text())
        except json.JSONDecodeError:
            print(f"[warn] skipping unreadable cache entry: {p.name}")
            continue
        if Path(m.get("wav", "")).exists() and Path(m.get("source", "")).exists():
            m.setdefault("display_title", clean_display_title(m.get("title", m["id"])))
            m.setdefault("has_stems", has_stems(m["id"]))
            out[m["id"]] = m
    return out


def main():
    ap = argparse.ArgumentParser(description="Analyze tracks using beat_this + optional demucs-mlx stems.")
    ap.add_argument("targets", nargs="+", help="Audio files or folders")
    ap.add_argument("--model", default="final0", choices=["final0", "small0"])
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stems", action="store_true", help="Separate vocals/instrumental via demucs-mlx")
    ap.add_argument("--stem-model", default="htdemucs", help="demucs-mlx model (default: htdemucs)")
    ap.add_argument("--resection", action="store_true", help="Recompute sections/profiles on cached tracks")
    args = ap.parse_args()

    collected: list[Path] = []
    for t in args.targets:
        p = Path(t).expanduser().resolve()
        if p.is_dir():
            collected.extend(sorted(x for x in p.iterdir() if x.suffix.lower() in SUPPORTED_EXTS))
        elif p.is_file():
            collected.append(p)

    if not collected:
        raise SystemExit("No supported audio files found.")

    metas = analyze_paths(
        collected,
        model_name=args.model,
        device=args.device,
        force=args.force,
        with_stems=args.stems,
        stem_model=args.stem_model,
    )
    if args.resection:
        for m in metas:
            ref = refresh_track_analysis(m)
            print(
                f"[resection] {ref['display_title']}: "
                f"{len(ref['sections'])} sections | suggested {ref['suggested_in']}s->{ref['suggested_out']}s "
                f"| vocal={ref['vocal_source']}"
            )


if __name__ == "__main__":
    main()
