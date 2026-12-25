#!/usr/bin/env python3
"""Modular DSP transition engine & CLI runner driven by beat_this metadata and demucs-mlx stems."""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyrubberband as pyrb
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfiltfilt

from analyze import SR, load_all_meta, stem_paths, track_id
from smooth import smooth_transition

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "out"
PREVIEW_DIR = OUT_DIR / "previews"

BASE_MODES = ["smooth", "blend", "loop", "loop_roll", "stem_swap", "brake", "backspin", "cut"]
DELAY_DIVS = {"quarter": 1.0, "dotted8": 0.75, "half": 0.5, "triplet": 1.0 / 3.0}

DEFAULT_FX: dict = {
    "base": "blend",
    "loop_beats": 4,
    "hpf_sweep": False,
    "lpf_muffle": False,
    "ping_pong_echo": False,
    "reverb_wash": False,
    "stutter_gate": False,
    "breath_gap": False,
    "vocal_echo_out": False,
    "delay_div": "dotted8",
    "fx_mix": 0.65,
}

# Categorized presets that expand cleanly into the modular FX rack
PRESET_GROUPS: list[dict] = [
    {
        "group": "Clean Blends",
        "items": [
            {"id": "smooth", "label": "Smooth", "desc": "Beat-locked stem blend, vocals take turns, tempo eases over"},
            {"id": "bass_swap", "label": "Bass Swap", "desc": "Equal-power blend + midpoint bass swap"},
            {"id": "filter_sweep", "label": "HPF Sweep", "desc": "Track A thins out smoothly via high-pass"},
            {"id": "lpf_underwater", "label": "Underwater LPF", "desc": "A muffles underwater as B opens bright"},
        ],
    },
    {
        "group": "Loop + FX",
        "items": [
            {"id": "loop_blend", "label": "Loop Blend", "desc": "Clean 1-bar groove loop + bass swap"},
            {"id": "loop_roll_build", "label": "Loop Roll Build", "desc": "4→2→1→½ beat roll + HPF + echo"},
            {"id": "loop_echo_wash", "label": "Loop Echo Wash", "desc": "Loop melts into ping-pong + reverb"},
            {"id": "loop_filter_rise", "label": "Loop Filter Rise", "desc": "Loop + rising HPF + reverb swell"},
            {"id": "loop_drop_cut", "label": "Loop Drop Cut", "desc": "½-bar loop + echo + breath gap drop"},
        ],
    },
    {
        "group": "FX Cuts",
        "items": [
            {"id": "ping_pong_echo", "label": "Ping-Pong Echo", "desc": "Wide L/R dotted-8th delay throw"},
            {"id": "echo_out", "label": "Echo Out", "desc": "Tight centered half-beat delay tail"},
            {"id": "reverb_wash", "label": "Reverb Wash", "desc": "Lush stereo reverb dissolve into B"},
            {"id": "backspin", "label": "Backspin", "desc": "Turntable spin-back + echo throw"},
            {"id": "vinyl_brake", "label": "Vinyl Brake", "desc": "Turntable deceleration + gap drop"},
            {"id": "stutter_drop", "label": "Stutter Drop", "desc": "1/8-beat gate chop + HPF into B"},
            {"id": "hard_cut", "label": "Hard Cut", "desc": "Clean beat-1 cut with 15 ms de-click"},
        ],
    },
    {
        "group": "Stem FX",
        "items": [
            {"id": "vocal_echo_out", "label": "Vocal Echo Out", "desc": "Echo A's vocals out over B's beat"},
            {"id": "stem_inst_loop", "label": "Inst Loop Wash", "desc": "Mute A vocals, loop pure instrumental"},
        ],
    },
]

PRESET_FX: dict[str, dict] = {
    "smooth": {"base": "smooth", "fx_mix": 0.5},
    "bass_swap": {"base": "blend", "fx_mix": 0.5},
    "filter_sweep": {"base": "blend", "hpf_sweep": True, "fx_mix": 0.7},
    "lpf_underwater": {"base": "blend", "lpf_muffle": True, "fx_mix": 0.75},
    "loop_blend": {"base": "loop", "loop_beats": 4, "fx_mix": 0.5},
    "loop_roll_build": {
        "base": "loop_roll", "loop_beats": 4, "hpf_sweep": True,
        "ping_pong_echo": True, "delay_div": "half", "fx_mix": 0.7,
    },
    "loop_echo_wash": {
        "base": "loop", "loop_beats": 4, "lpf_muffle": True,
        "ping_pong_echo": True, "reverb_wash": True, "delay_div": "dotted8", "fx_mix": 0.75,
    },
    "loop_filter_rise": {
        "base": "loop", "loop_beats": 4, "hpf_sweep": True,
        "reverb_wash": True, "fx_mix": 0.65,
    },
    "loop_drop_cut": {
        "base": "loop", "loop_beats": 2, "breath_gap": True,
        "ping_pong_echo": True, "delay_div": "quarter", "fx_mix": 0.72,
    },
    "ping_pong_echo": {
        "base": "cut", "ping_pong_echo": True, "delay_div": "dotted8", "fx_mix": 0.8,
    },
    "echo_out": {
        "base": "cut", "delay_div": "half", "fx_mix": 0.75,
    },
    "reverb_wash": {
        "base": "blend", "reverb_wash": True, "hpf_sweep": True, "fx_mix": 0.82,
    },
    "backspin": {
        "base": "backspin", "ping_pong_echo": True, "delay_div": "half", "fx_mix": 0.7,
    },
    "vinyl_brake": {"base": "brake", "breath_gap": True, "fx_mix": 0.65},
    "stutter_drop": {
        "base": "blend", "stutter_gate": True, "hpf_sweep": True, "fx_mix": 0.68,
    },
    "hard_cut": {"base": "cut", "fx_mix": 0.0},
    "vocal_echo_out": {
        "base": "stem_swap", "vocal_echo_out": True, "ping_pong_echo": True,
        "reverb_wash": True, "delay_div": "dotted8", "fx_mix": 0.78,
    },
    "stem_inst_loop": {
        "base": "loop", "loop_beats": 4, "vocal_echo_out": True,
        "lpf_muffle": True, "reverb_wash": True, "fx_mix": 0.72,
    },
}

ALL_MODES = list(PRESET_FX.keys())
AUDITION_PACK = [
    "bass_swap",
    "lpf_underwater",
    "loop_roll_build",
    "loop_echo_wash",
    "ping_pong_echo",
    "reverb_wash",
    "backspin",
    "vocal_echo_out",
]

# Cached stereo reverb impulse response (lazy-initialized)
_REVERB_IR_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _get_reverb_ir(rt60_s: float = 2.4) -> tuple[np.ndarray, np.ndarray]:
    key = f"{rt60_s:.2f}"
    if key in _REVERB_IR_CACHE:
        return _REVERB_IR_CACHE[key]
    n = int(rt60_s * SR)
    rng = np.random.default_rng(2026)
    t = np.arange(n, dtype=np.float32) / SR
    env = np.exp(-6.9 * t / rt60_s)
    # Soft pre-delay fade-in prevents harsh slap
    attack_n = int(0.018 * SR)
    env[:attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
    ir_l = rng.standard_normal(n).astype(np.float32) * env
    ir_r = rng.standard_normal(n).astype(np.float32) * env
    sos = butter(2, [220.0, 5600.0], btype="band", fs=SR, output="sos")
    ir_l = sosfiltfilt(sos, ir_l).astype(np.float32)
    ir_r = sosfiltfilt(sos, ir_r).astype(np.float32)
    norm = max(float(np.sqrt(np.sum(ir_l ** 2))), 1e-6)
    ir_l /= norm
    ir_r /= norm
    _REVERB_IR_CACHE[key] = (ir_l, ir_r)
    return ir_l, ir_r


def normalize_fx(fx: dict | None, fallback_preset: str = "bass_swap") -> dict:
    base_cfg = dict(DEFAULT_FX)
    if fallback_preset in PRESET_FX:
        base_cfg.update(PRESET_FX[fallback_preset])
    if isinstance(fx, dict):
        for k, v in fx.items():
            if k not in DEFAULT_FX:
                continue
            if k == "base":
                base_cfg[k] = v if v in BASE_MODES else base_cfg[k]
            elif k == "delay_div":
                base_cfg[k] = v if v in DELAY_DIVS else base_cfg[k]
            elif k == "loop_beats":
                try:
                    lb = int(v)
                    base_cfg[k] = lb if lb in (1, 2, 4, 8) else 4
                except (TypeError, ValueError):
                    pass
            elif k == "fx_mix":
                try:
                    base_cfg[k] = float(np.clip(float(v), 0.0, 1.0))
                except (TypeError, ValueError):
                    pass
            else:
                base_cfg[k] = bool(v)
    return base_cfg


def parse_time(val) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val)
    parts = [float(p) for p in str(val).strip().split(":")]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    raise ValueError(f"Invalid timestamp: {val}")


def parse_camelot(code: str) -> tuple[int, str]:
    return int(code[:-1]), code[-1]


def is_harmonic(cam_a: str, cam_b: str) -> bool:
    na, la = parse_camelot(cam_a)
    nb, lb = parse_camelot(cam_b)
    if na == nb:
        return True
    diff = min((na - nb) % 12, (nb - na) % 12)
    return diff == 1 and la == lb


def shift_camelot(code: str, semitones: int) -> str:
    """Camelot code after transposing by semitones (one semitone is seven steps)."""
    num, letter = parse_camelot(code)
    return f"{(num - 1 + 7 * semitones) % 12 + 1}{letter}"


def shift_key(entry: dict, wav, voc, inst):
    """Apply an entry's optional key_shift (semitones, tempo unchanged) to (mix, vocals, inst)."""
    n = int(entry.get("key_shift", 0) or 0)
    if not n:
        return wav, voc, inst
    if voc is None or inst is None:
        return pyrb.pitch_shift(wav, SR, n).astype(np.float32), voc, inst
    # Shift both stems in one pass so they stay in phase, and rebuild the mix from them.
    total = voc + inst
    g = float(np.clip(np.sum(wav * total) / max(float(np.sum(total ** 2)), 1e-9), 0.7, 1.4))
    both = pyrb.pitch_shift(np.hstack([voc, inst]) * g, SR, n).astype(np.float32)
    voc, inst = both[:, :2], both[:, 2:]
    return voc + inst, voc, inst


def effective_bpm(meta: dict, bpm_factor: float = 1.0) -> float:
    return max(40.0, float(meta["bpm"]) * float(bpm_factor or 1.0))


def effective_bpm_ratio(bpm_a: float, bpm_b: float) -> tuple[float, float]:
    cands = [bpm_b, bpm_b * 0.5, bpm_b * 2.0]
    best_b = min(cands, key=lambda c: abs(c - bpm_a) / max(bpm_a, 1.0))
    rate = float(np.clip(bpm_a / max(best_b, 1.0), 0.5, 2.0))
    return rate, best_b


def choose_auto_mode(
    bpm_a: float,
    cam_a: str,
    bpm_b: float,
    cam_b: str,
    has_stems_pair: bool = False,
) -> str:
    if has_stems_pair and abs(bpm_b - bpm_a) / max(bpm_a, 1.0) <= 0.12:
        return "smooth"
    _, matched_b = effective_bpm_ratio(bpm_a, bpm_b)
    diff = abs(matched_b - bpm_a) / max(bpm_a, 1.0)
    harm = is_harmonic(cam_a, cam_b)
    if diff <= 0.04 and harm:
        return "vocal_echo_out" if has_stems_pair else "bass_swap"
    if diff <= 0.06 and harm:
        return "loop_echo_wash"
    if diff <= 0.08:
        return "vocal_echo_out" if has_stems_pair else "ping_pong_echo"
    if diff <= 0.14:
        return "lpf_underwater"
    return "backspin"


def safe_peak(arr: np.ndarray, limit: float = 0.96) -> np.ndarray:
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak > limit:
        return (arr * (limit / peak)).astype(np.float32)
    return arr.astype(np.float32)


def _load_stems_for(meta: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    sp = stem_paths(meta["id"])
    if sp["vocals"].exists() and sp["no_vocals"].exists():
        voc, _ = sf.read(str(sp["vocals"]), dtype="float32", always_2d=True)
        inst, _ = sf.read(str(sp["no_vocals"]), dtype="float32", always_2d=True)
        return voc, inst
    return None, None


def vocal_band_rms(
    wav: np.ndarray, start_s: float, end_s: float, vocals_wav: np.ndarray | None = None
) -> float:
    src = vocals_wav if vocals_wav is not None else wav
    i0 = max(0, int(start_s * SR))
    i1 = min(len(src), int(end_s * SR))
    if i1 - i0 < 512:
        return 1.0
    mono = src[i0:i1].mean(axis=1)
    if vocals_wav is not None:
        return float(np.sqrt(np.mean(mono ** 2) + 1e-12))
    sos = butter(3, [300, 3500], btype="band", fs=SR, output="sos")
    try:
        filt = sosfiltfilt(sos, mono)
    except ValueError:
        filt = mono
    return float(np.sqrt(np.mean(filt ** 2) + 1e-12))


def snap_downbeat(
    meta: dict,
    wav: np.ndarray,
    rough_t: float,
    window_bars: int = 2,
    role: str = "out",
    bpm_factor: float = 1.0,
    vocals_wav: np.ndarray | None = None,
) -> float:
    downbeats = meta.get("downbeats") or meta.get("beats", [])[::4]
    dur = float(meta["duration"])
    rough_t = max(0.0, min(dur, float(rough_t)))
    if not downbeats:
        return rough_t

    bpm = effective_bpm(meta, bpm_factor)
    beat_dur = 60.0 / bpm
    bar_dur = beat_dur * 4.0
    # Plans saved with the old 6/8-bar options fall back to the 2-bar default.
    if window_bars > 4:
        window_bars = 2
    half_win = max(bar_dur, window_bars * bar_dur)

    cands = [d for d in downbeats if (rough_t - half_win) <= d <= (rough_t + half_win)]
    if not cands:
        return float(min(downbeats, key=lambda d: abs(d - rough_t)))

    v_weight = 14.0 if vocals_wav is not None else 10.0
    scores = []
    for d in cands:
        if role == "out":
            v_rms = vocal_band_rms(wav, d - beat_dur, d + 0.15 * beat_dur, vocals_wav)
        else:
            v_rms = vocal_band_rms(wav, d, d + 2.0 * beat_dur, vocals_wav)
        dist_pen = abs(d - rough_t) / half_win
        scores.append((v_rms * v_weight + 0.25 * dist_pen, float(d)))
    return min(scores, key=lambda x: x[0])[1]


def eq_split(seg: np.ndarray, cutoff_hz: float) -> tuple[np.ndarray, np.ndarray]:
    if len(seg) < 64:
        return np.zeros_like(seg), seg.copy()
    cutoff_hz = float(np.clip(cutoff_hz, 40.0, SR * 0.45))
    sos = butter(4, cutoff_hz, btype="low", fs=SR, output="sos")
    low = sosfiltfilt(sos, seg, axis=0)
    return low.astype(np.float32), (seg - low).astype(np.float32)


def sweep_filter(
    seg: np.ndarray,
    btype: str,
    f_start: float,
    f_end: float,
    stages: int = 8,
) -> np.ndarray:
    """Silky click-free dynamic HPF/LPF sweep via crossfaded log-spaced Butterworth stages."""
    n = len(seg)
    if n < 256:
        return seg.copy()
    freqs = np.geomspace(
        np.clip(f_start, 35.0, SR * 0.44),
        np.clip(f_end, 35.0, SR * 0.44),
        stages,
    )
    t = np.linspace(0.0, float(stages - 1), n, dtype=np.float32)
    out = np.zeros_like(seg, dtype=np.float32)
    for k, fc in enumerate(freqs):
        w = np.clip(1.0 - np.abs(t - k), 0.0, 1.0)
        if not np.any(w > 0):
            continue
        sos = butter(3, float(fc), btype=btype, fs=SR, output="sos")
        try:
            filt = sosfiltfilt(sos, seg, axis=0).astype(np.float32)
        except ValueError:
            filt = seg
        out += filt * w[:, None]

    # A sweep that starts "open" must begin on the dry signal, otherwise the
    # filter's edge transient steps against the preceding audio (audible click).
    if (btype == "high" and f_start <= 60.0) or (btype == "low" and f_start >= 16000.0):
        ramp = min(n, int(0.04 * SR))
        g = np.linspace(0.0, 1.0, ramp, dtype=np.float32)[:, None]
        out[:ramp] = seg[:ramp] * (1.0 - g) + out[:ramp] * g
    return out


def stretch_to_len(seg: np.ndarray, rate: float, target_len: int) -> np.ndarray:
    if len(seg) < 128:
        return np.zeros((target_len, 2), dtype=np.float32)
    if abs(rate - 1.0) >= 0.004:
        out = pyrb.time_stretch(seg, SR, rate)
        if out.ndim == 1:
            out = np.column_stack([out, out])
    elif len(seg) != target_len:
        # Tempo gap too small for rubberband: resample so no silence is padded on.
        src = np.arange(len(seg), dtype=np.float64)
        pos = np.linspace(0.0, len(seg) - 1, target_len)
        out = np.column_stack([np.interp(pos, src, seg[:, 0]), np.interp(pos, src, seg[:, 1])])
    else:
        out = seg.copy()
    if len(out) >= target_len:
        return out[:target_len].astype(np.float32)
    pad = np.zeros((target_len - len(out), 2), dtype=np.float32)
    return np.vstack([out.astype(np.float32), pad])


def _join_slices(wav: np.ndarray, start_idx: int, lengths: list[int], target_len: int, xf: int) -> np.ndarray:
    """Repeat slices of wav from start_idx so each one begins exactly `length` after the last.

    The crossfade uses the audio before each slice, so the beat grid and downbeats are untouched.
    """
    out = np.zeros((target_len, 2), dtype=np.float32)
    pos = 0
    for i, length in enumerate(lengths):
        if pos >= target_len:
            break
        pre = min(xf, start_idx, pos) if i > 0 else 0
        piece = wav[start_idx - pre:start_idx + length].copy()
        if len(piece) < pre + length:
            piece = np.vstack([piece, np.zeros((pre + length - len(piece), 2), dtype=np.float32)])
        fade_n = pre if pre > 0 else (min(int(0.001 * SR), length) if i > 0 else 0)
        if fade_n:
            fade = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
            piece[:fade_n] *= fade
            out[pos - fade_n:pos] *= 1.0 - fade
        start = pos - pre
        end = min(target_len, start + len(piece))
        out[start:end] += piece[:end - start]
        pos += length
    return out


def make_loop(wav: np.ndarray, start_idx: int, unit_len: int, target_len: int) -> np.ndarray:
    xf = min(int(0.012 * SR), max(8, unit_len // 16))
    repeats = int(np.ceil(target_len / max(1, unit_len))) + 1
    return _join_slices(wav, start_idx, [unit_len] * repeats, target_len, xf)


def make_loop_roll(wav: np.ndarray, start_idx: int, unit_len: int, target_len: int) -> np.ndarray:
    """Progressive DJ loop roll: full -> 1/2 -> 1/4 -> 1/8 beat-synced stutter build."""
    xf = min(int(0.008 * SR), max(6, unit_len // 24))
    lengths: list[int] = []
    acc = 0
    share_end = 0.0
    for frac, share in [(1.0, 0.42), (0.5, 0.25), (0.25, 0.19), (0.125, 0.14)]:
        slice_len = max(512, int(unit_len * frac))
        share_end += share * target_len
        added = 0
        # Every stage plays at least once; later stages repeat until their share is used.
        while acc < target_len and (added == 0 or acc + slice_len <= share_end):
            lengths.append(slice_len)
            acc += slice_len
            added += 1
    while acc < target_len:
        lengths.append(lengths[-1])
        acc += lengths[-1]
    return _join_slices(wav, start_idx, lengths, target_len, xf)


def apply_echo_tail(
    src_tail: np.ndarray,
    delay_sec: float,
    tail_sec: float,
    feedback: float = 0.56,
    include_dry: bool = True,
    ping_pong: bool = False,
) -> np.ndarray:
    delay_n = max(1, int(delay_sec * SR))
    out_len = len(src_tail) + int(tail_sec * SR)
    buf = np.zeros((out_len, 2), dtype=np.float32)
    if include_dry:
        buf[:len(src_tail)] = src_tail
    tap = src_tail.copy()
    sos = butter(2, [260.0, 3600.0], btype="band", fs=SR, output="sos")
    offset = delay_n
    tap_idx = 0
    while offset < out_len and float(np.max(np.abs(tap))) > 1e-4:
        if len(tap) > 64:
            tap = (sosfiltfilt(sos, tap, axis=0) * feedback).astype(np.float32)
        else:
            tap = (tap * feedback).astype(np.float32)
        end = min(out_len, offset + len(tap))
        chunk = tap[:end - offset]
        if ping_pong:
            mono = chunk.mean(axis=1)
            if tap_idx % 2 == 0:
                buf[offset:end, 0] += mono * 0.95
                buf[offset:end, 1] += mono * 0.28
            else:
                buf[offset:end, 0] += mono * 0.28
                buf[offset:end, 1] += mono * 0.95
        else:
            buf[offset:end] += chunk
        offset += delay_n
        tap_idx += 1
    fade_len = min(int(0.25 * SR), out_len)
    if fade_len > 0:
        buf[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)[:, None]
    return buf


def apply_reverb_wash(seg: np.ndarray, rt60_s: float = 2.4, tail_sec: float = 0.0) -> np.ndarray:
    """Warm stereo convolution reverb wash (returns wet-only buffer)."""
    ir_l, ir_r = _get_reverb_ir(rt60_s)
    wet_l = fftconvolve(seg[:, 0], ir_l, mode="full").astype(np.float32)
    wet_r = fftconvolve(seg[:, 1], ir_r, mode="full").astype(np.float32)
    wet = np.column_stack([wet_l, wet_r])
    out_len = len(seg) + int(tail_sec * SR)
    if len(wet) >= out_len:
        wet = wet[:out_len]
    else:
        wet = np.vstack([wet, np.zeros((out_len - len(wet), 2), dtype=np.float32)])
    fade = min(int(0.35 * SR), len(wet))
    if fade > 0:
        wet[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    return wet


def apply_stutter_gate(seg: np.ndarray, beat_a: float, mix: float = 0.7) -> np.ndarray:
    """Rhythmic 1/8-beat (then 1/16) cosine-smoothed gate chop."""
    n = len(seg)
    if n < 256:
        return seg
    gate = np.ones(n, dtype=np.float32)
    t_s = np.arange(n, dtype=np.float32) / SR
    half_t = (n / SR) * 0.55
    step_slow = max(0.05, 0.5 * beat_a)
    step_fast = max(0.04, 0.25 * beat_a)
    phase = np.where(
        t_s < half_t,
        (t_s % step_slow) / step_slow,
        ((t_s - half_t) % step_fast) / step_fast,
    )
    # Ramp strength in across the transition so onset stays natural
    strength = np.linspace(0.25, 1.0, n, dtype=np.float32) * float(np.clip(mix, 0.0, 1.0))
    env = np.where(phase < 0.55, 1.0, 0.08).astype(np.float32)
    # Smooth edges to avoid clicks
    win = max(5, int(0.008 * SR))
    kernel = np.ones(win, dtype=np.float32) / win
    env = np.convolve(env, kernel, mode="same")
    gate = 1.0 - strength * (1.0 - env)
    return (seg * gate[:, None]).astype(np.float32)


def _render_fx_tail_send(
    src_a: np.ndarray,
    beat_a: float,
    tail_n: int,
    fx: dict,
) -> np.ndarray:
    """Compute wet echo and/or reverb send tail from Track A (never includes dry)."""
    pre_n = len(src_a)
    out = np.zeros((pre_n + tail_n, 2), dtype=np.float32)
    mix = float(fx.get("fx_mix", 0.65))
    div = DELAY_DIVS.get(fx.get("delay_div", "dotted8"), 0.75)

    # Take last ~1.5–2 beats for echo throw so it sounds intentional and tight
    echo_src_n = min(pre_n, int(1.8 * beat_a * SR))
    echo_src = src_a[-echo_src_n:]
    _, echo_hp = eq_split(echo_src, 260.0)

    if fx.get("ping_pong_echo"):
        ebuf = apply_echo_tail(
            echo_hp,
            delay_sec=div * beat_a,
            tail_sec=tail_n / SR,
            feedback=0.52 + 0.14 * mix,
            include_dry=False,
            ping_pong=True,
        )
        start = pre_n - echo_src_n
        end = min(len(out), start + len(ebuf))
        out[start:end] += ebuf[:end - start] * (0.55 + 0.45 * mix)

    if fx.get("reverb_wash"):
        # Smoothly swell send gain toward the cut so tail blooms naturally
        send_env = np.linspace(0.15, 1.0, pre_n, dtype=np.float32)[:, None]
        _, rev_hp = eq_split(src_a * send_env, 220.0)
        rbuf = apply_reverb_wash(rev_hp, rt60_s=2.0 + 1.0 * mix, tail_sec=tail_n / SR)
        end = min(len(out), len(rbuf))
        out[:end] += rbuf[:end] * (0.65 * mix)

    return out


def render_transition(
    mode: str,
    wav_a: np.ndarray,
    wav_b: np.ndarray,
    bpm_a: float,
    bpm_b: float,
    out_t: float,
    in_t: float,
    beats_ov: int = 8,
    min_a_start: int = 0,
    fx_override: dict | None = None,
    voc_a: np.ndarray | None = None,
    inst_a: np.ndarray | None = None,
    voc_b: np.ndarray | None = None,
    inst_b: np.ndarray | None = None,
    meta_a: dict | None = None,
    meta_b: dict | None = None,
    harmonic: bool = True,
) -> tuple[np.ndarray, int, int]:
    """Return (transition_audio, a_pre_cut_sample, b_post_start_sample)."""
    preset_id = mode if mode in PRESET_FX else "bass_swap"
    fx = normalize_fx(fx_override, fallback_preset=preset_id)
    base = fx["base"]
    mix = float(fx.get("fx_mix", 0.65))
    div = DELAY_DIVS.get(fx.get("delay_div", "dotted8"), 0.75)

    beat_a = 60.0 / max(bpm_a, 40.0)
    rate_b, _ = effective_bpm_ratio(bpm_a, bpm_b)
    out_idx = max(0, min(len(wav_a), int(out_t * SR)))
    in_idx = max(0, min(len(wav_b) - 1, int(in_t * SR)))
    floor_a = max(0, min_a_start)
    avail_a = max(0, out_idx - floor_a)
    ov_len = min(int(beats_ov * beat_a * SR), avail_a)
    b_raw_len = min(max(1, int(round(ov_len * rate_b))), len(wav_b) - in_idx - 1)

    has_stems_a = voc_a is not None and inst_a is not None
    has_stems_b = voc_b is not None and inst_b is not None

    if base == "smooth":
        stems = (voc_a, inst_a, voc_b, inst_b)
        if meta_a and meta_b and all(x is not None for x in stems):
            done = smooth_transition(
                wav_a, voc_a, inst_a, wav_b, voc_b, inst_b, meta_a, meta_b,
                out_t, in_t, bpm_a, bpm_b, harmonic, beats=beats_ov, min_a_start=floor_a,
            )
            if done:
                return done
        # No stems, or tempos too far apart to lock: a plain echo or blend instead.
        if abs(bpm_b - bpm_a) / bpm_a > 0.12:
            base = "cut"
        elif has_stems_a:
            base = "stem_swap"  # keeps the two singers apart
        else:
            base = "blend"
            ov_len = min(ov_len, int(8 * beat_a * SR))  # no stems: keep the double vocals short
            b_raw_len = min(max(1, int(round(ov_len * rate_b))), len(wav_b) - in_idx - 1)

    # Tiny safety fallback
    if ov_len < 1024 or b_raw_len < 1024:
        mf = max(1, min(int(0.015 * SR), avail_a, max(0, len(wav_b) - in_idx)))
        a_cut = wav_a[out_idx - mf:out_idx] * np.linspace(1, 0, mf, dtype=np.float32)[:, None]
        b_in = wav_b[in_idx:in_idx + mf] * np.linspace(0, 1, mf, dtype=np.float32)[:, None]
        return (a_cut + b_in).astype(np.float32), out_idx - mf, in_idx + mf

    # ── CUT / ECHO-THROW BASE ────────────────────────────────────────────────
    if base == "cut":
        if not fx["ping_pong_echo"] and not fx["reverb_wash"] and mode == "hard_cut":
            mf = max(1, min(int(0.015 * SR), avail_a, max(0, len(wav_b) - in_idx)))
            a_cut = wav_a[out_idx - mf:out_idx] * np.linspace(1, 0, mf, dtype=np.float32)[:, None]
            b_in = wav_b[in_idx:in_idx + mf] * np.linspace(0, 1, mf, dtype=np.float32)[:, None]
            return (a_cut + b_in).astype(np.float32), out_idx - mf, in_idx + mf

        pre_n = max(64, min(int(1.6 * beat_a * SR), avail_a))
        tail_sec = max(2.2, 4.0 * beat_a)
        tail_n = max(1, min(int(tail_sec * SR), len(wav_b) - in_idx - 1))
        src_tail = wav_a[out_idx - pre_n:out_idx].copy()
        if fx["hpf_sweep"]:
            src_tail = sweep_filter(src_tail, "high", 50.0, 2600.0)
        if fx["lpf_muffle"]:
            src_tail = sweep_filter(src_tail, "low", 18000.0, 320.0)
        if fx["stutter_gate"]:
            src_tail = apply_stutter_gate(src_tail, beat_a, mix)

        # Centered echo_out preset vs modular ping-pong/reverb tail
        if not fx["ping_pong_echo"] and not fx["reverb_wash"]:
            _, src_hp = eq_split(src_tail, 260.0)
            tail_buf = apply_echo_tail(
                src_hp,
                delay_sec=div * beat_a,
                tail_sec=tail_n / SR,
                feedback=0.52 + 0.1 * mix,
                include_dry=False,
                ping_pong=False,
            ) * 0.85
        else:
            tail_buf = _render_fx_tail_send(src_tail, beat_a, tail_n, fx)

        fade_dry = np.linspace(1.0, 0.0, pre_n, dtype=np.float32)[:, None]
        tail_buf[:pre_n] += src_tail * fade_dry
        if fx["breath_gap"]:
            gap_n = min(int(0.22 * beat_a * SR), tail_n // 3)
            b_drop = pre_n + gap_n
        else:
            b_drop = pre_n
        b_slice = wav_b[in_idx:in_idx + tail_n]
        if b_drop > pre_n:
            tail_buf[pre_n:b_drop] *= np.linspace(1.0, 0.15, b_drop - pre_n, dtype=np.float32)[:, None]
        end_idx = min(len(tail_buf), b_drop + len(b_slice))
        tail_buf[b_drop:end_idx] += b_slice[:end_idx - b_drop]
        return (tail_buf).astype(np.float32), out_idx - pre_n, in_idx + min(tail_n, end_idx - b_drop)

    # ── VINYL BRAKE BASE ─────────────────────────────────────────────────────
    if base == "brake":
        src_d = max(128, min(int(0.9 * beat_a * SR), avail_a))
        brake_len = 2 * src_d
        src = wav_a[out_idx - src_d:out_idx]
        t_norm = np.linspace(0.0, 1.0, brake_len, dtype=np.float32)
        pos = (src_d - 1) * (1.0 - (1.0 - t_norm) ** 2)
        idx = np.arange(src_d, dtype=np.float32)
        braked = np.column_stack([
            np.interp(pos, idx, src[:, 0]),
            np.interp(pos, idx, src[:, 1]),
        ]).astype(np.float32)
        braked *= np.linspace(1.0, 0.0, brake_len, dtype=np.float32)[:, None]
        if fx["ping_pong_echo"] or fx["reverb_wash"]:
            tail_n = max(1, min(int(2.0 * beat_a * SR), len(wav_b) - in_idx - 1))
            wt = _render_fx_tail_send(braked, beat_a, tail_n, fx)
            wt[:brake_len] += braked
            gap_n = int(0.08 * SR) if fx["breath_gap"] else 0
            b_drop = brake_len + gap_n
            b_sl = wav_b[in_idx:in_idx + tail_n]
            end_idx = min(len(wt), b_drop + len(b_sl))
            wt[b_drop:end_idx] += b_sl[:end_idx - b_drop]
            return (wt).astype(np.float32), out_idx - src_d, in_idx + max(0, end_idx - b_drop)
        gap_n = int(0.14 * beat_a * SR) if fx["breath_gap"] else int(0.05 * SR)
        gap = np.zeros((gap_n, 2), dtype=np.float32)
        b_in_len = max(1, min(int(0.02 * SR), len(wav_b) - in_idx))
        b_in = wav_b[in_idx:in_idx + b_in_len] * np.linspace(0, 1, b_in_len, dtype=np.float32)[:, None]
        return (np.vstack([braked, gap, b_in])).astype(np.float32), out_idx - src_d, in_idx + b_in_len

    # ── BACKSPIN BASE ────────────────────────────────────────────────────────
    if base == "backspin":
        src_d = max(256, min(int(1.2 * beat_a * SR), avail_a))
        spin_len = max(256, int(0.7 * beat_a * SR))
        src = wav_a[out_idx - src_d:out_idx]
        # Reverse-accelerated zip back (slow->fast backwards) + rising HPF thin-out
        t_norm = np.linspace(0.0, 1.0, spin_len, dtype=np.float32)
        pos = (src_d - 1) * (1.0 - t_norm ** 1.65)
        idx = np.arange(src_d, dtype=np.float32)
        spun = np.column_stack([
            np.interp(pos, idx, src[:, 0]),
            np.interp(pos, idx, src[:, 1]),
        ]).astype(np.float32)
        spun = sweep_filter(spun, "high", 120.0, 3200.0)
        spun *= np.linspace(0.95, 0.0, spin_len, dtype=np.float32)[:, None]
        tail_n = max(1, min(int(2.2 * beat_a * SR), len(wav_b) - in_idx - 1))
        if fx["ping_pong_echo"] or fx["reverb_wash"]:
            wt = _render_fx_tail_send(spun, beat_a, tail_n, fx)
            wt[:spin_len] += spun
            gap_n = int(0.08 * beat_a * SR) if fx["breath_gap"] else 0
            b_drop = spin_len + gap_n
            b_sl = wav_b[in_idx:in_idx + tail_n]
            end_idx = min(len(wt), b_drop + len(b_sl))
            wt[b_drop:end_idx] += b_sl[:end_idx - b_drop]
            return (wt).astype(np.float32), out_idx - src_d, in_idx + max(0, end_idx - b_drop)
        b_in_len = max(1, min(int(0.02 * SR), len(wav_b) - in_idx))
        b_in = wav_b[in_idx:in_idx + b_in_len] * np.linspace(0, 1, b_in_len, dtype=np.float32)[:, None]
        return (np.vstack([spun, b_in])).astype(np.float32), out_idx - src_d, in_idx + b_in_len

    # ── BLEND / LOOP / LOOP_ROLL / STEM_SWAP BASES ───────────────────────────
    if base in ("loop", "loop_roll"):
        loop_beats = int(fx.get("loop_beats", 4))
        unit_len = max(1024, int(loop_beats * beat_a * SR))
        use_inst_a = bool(fx.get("vocal_echo_out")) and has_stems_a
        src_for_loop = inst_a if use_inst_a else wav_a
        # The loop must fit inside the overlap (a roll needs room for its shorter stages).
        unit_len = max(1024, min(unit_len, ov_len // 2 if base == "loop_roll" else ov_len))
        # Loop the unit that ends on OUT, so track A plays all the way to the mark.
        best_s = max(floor_a, out_idx - unit_len)
        unit_len = max(1024, min(unit_len, out_idx - best_s))
        a_pre = best_s
        if base == "loop_roll":
            seg_a = make_loop_roll(src_for_loop, best_s, unit_len, ov_len)
        else:
            seg_a = make_loop(src_for_loop, best_s, unit_len, ov_len)
        voc_tail_a = None
        if use_inst_a and voc_a is not None:
            v_end = min(len(voc_a), best_s + min(ov_len, int(2.0 * beat_a * SR)))
            voc_tail_a = voc_a[best_s:v_end].copy()
        seg_b_src = wav_b[in_idx:in_idx + b_raw_len]
        seg_b = stretch_to_len(seg_b_src, rate_b, ov_len)
        b_post = in_idx + b_raw_len
    elif base == "stem_swap" and has_stems_a:
        a_pre = out_idx - ov_len
        seg_a = inst_a[a_pre:out_idx].copy()
        voc_end = min(len(voc_a), a_pre + min(ov_len, int(2.5 * beat_a * SR)))
        voc_tail_a = voc_a[a_pre:voc_end].copy()
        if has_stems_b:
            # Delay Track B's vocal entry until midpoint bass swap so vocals never clash!
            b_inst_seg = stretch_to_len(inst_b[in_idx:in_idx + b_raw_len], rate_b, ov_len)
            b_voc_seg = stretch_to_len(voc_b[in_idx:in_idx + b_raw_len], rate_b, ov_len)
            t_v = np.linspace(0.0, 1.0, ov_len, dtype=np.float32)[:, None]
            b_v_gate = np.clip((t_v - 0.45) / 0.12, 0.0, 1.0)
            seg_b = b_inst_seg + b_voc_seg * b_v_gate
        else:
            seg_b = stretch_to_len(wav_b[in_idx:in_idx + b_raw_len], rate_b, ov_len)
        b_post = in_idx + b_raw_len
    else:
        # Standard blend (also fallback for stem_swap when stems aren't cached yet)
        a_pre = out_idx - ov_len
        seg_a = wav_a[a_pre:out_idx].copy()
        voc_tail_a = None
        seg_b = stretch_to_len(wav_b[in_idx:in_idx + b_raw_len], rate_b, ov_len)
        b_post = in_idx + b_raw_len

    # Optional FX processing on Track A (and complementary opening on Track B for LPF)
    if fx["hpf_sweep"]:
        seg_a = sweep_filter(seg_a, "high", 50.0, 2600.0 + 1800.0 * mix)
    if fx["lpf_muffle"]:
        seg_a = sweep_filter(seg_a, "low", 18000.0, 260.0 + (1.0 - mix) * 320.0)
        seg_b = sweep_filter(seg_b, "low", 360.0, 18000.0)
    if fx["stutter_gate"]:
        seg_a = apply_stutter_gate(seg_a, beat_a, mix)

    # Land on B's untouched audio so the hand-off after the overlap is continuous.
    hand_n = min(int(0.03 * SR), len(seg_b), b_post)
    if hand_n > 0:
        g = np.linspace(0.0, 1.0, hand_n, dtype=np.float32)[:, None]
        seg_b[-hand_n:] = seg_b[-hand_n:] * (1.0 - g) + wav_b[b_post - hand_n:b_post] * g

    # Equal-power crossfade + crisp midpoint bass swap
    low_a, high_a = eq_split(seg_a, 220.0)
    low_b, high_b = eq_split(seg_b, 220.0)
    t = np.linspace(0.0, 1.0, ov_len, dtype=np.float32)[:, None]
    sw = np.clip((t - 0.48) / 0.05, 0.0, 1.0)
    blend = (
        high_a * np.cos(0.5 * np.pi * t)
        + high_b * np.sin(0.5 * np.pi * t)
        + low_a * (1.0 - sw)
        + low_b * sw
    ).astype(np.float32)

    # Optional dramatic breath-gap silence right before Track B takes over
    if fx["breath_gap"]:
        gap_n = min(int(0.24 * beat_a * SR), ov_len // 6)
        cut_pt = max(0, ov_len // 2 - gap_n)
        fade_in = min(int(0.01 * SR), gap_n // 2)
        if gap_n > 32:
            blend[cut_pt:cut_pt + gap_n] *= 0.06
            if fade_in > 2:
                blend[cut_pt + gap_n:min(ov_len, cut_pt + gap_n + fade_in)] *= np.linspace(
                    0.1, 1.0, min(fade_in, ov_len - cut_pt - gap_n), dtype=np.float32
                )[:, None]

    # Add dry fading vocal stem + optional wet echo/reverb tail on Track A (or A vocals!)
    wet_extra = np.zeros((ov_len, 2), dtype=np.float32)
    if voc_tail_a is not None and len(voc_tail_a) > 64:
        vn = len(voc_tail_a)
        v_fade = np.linspace(1.0, 0.0, vn, dtype=np.float32)[:, None]
        wet_extra[:vn] += voc_tail_a * v_fade
        if fx["ping_pong_echo"] or fx["reverb_wash"]:
            v_fx = _render_fx_tail_send(voc_tail_a, beat_a, ov_len - vn, fx)
            wet_extra += v_fx[:ov_len]
    elif fx["ping_pong_echo"] or fx["reverb_wash"]:
        send_n = min(ov_len, int(2.5 * beat_a * SR))
        a_send = seg_a[-send_n:] if base in ("loop", "loop_roll") else seg_a[:send_n]
        a_fx = _render_fx_tail_send(a_send, beat_a, ov_len - len(a_send), fx)
        wet_extra += a_fx[:ov_len] * 0.72

    return (blend + wet_extra).astype(np.float32), a_pre, b_post


def resolve_meta(entry: dict, metas: dict[str, dict]) -> dict:
    if entry.get("id") and entry["id"] in metas:
        return metas[entry["id"]]
    if entry.get("file"):
        tid = track_id(Path(entry["file"]))
        if tid in metas:
            return metas[tid]
        raise FileNotFoundError(f"Run analyze.py first on: {entry['file']}")
    raise ValueError(f"Track entry missing valid id/file: {entry}")


def auto_order_tracks(entries: list[dict], metas: dict[str, dict]) -> list[dict]:
    if len(entries) <= 2:
        return entries

    def bpm_of(e: dict) -> float:
        return effective_bpm(resolve_meta(e, metas), e.get("bpm_factor", 1.0))

    remaining = list(entries)
    start = min(remaining, key=bpm_of)
    ordered = [start]
    remaining.remove(start)

    while remaining:
        cur = ordered[-1]
        cur_m = resolve_meta(cur, metas)
        cur_bpm = bpm_of(cur)

        def cost(cand: dict) -> float:
            cm = resolve_meta(cand, metas)
            cbpm = bpm_of(cand)
            _, matched = effective_bpm_ratio(cur_bpm, cbpm)
            bpm_pct = abs(matched - cur_bpm) / max(cur_bpm, 1.0) * 100.0
            harmonic = is_harmonic(
                shift_camelot(cur_m["camelot"], int(cur.get("key_shift", 0) or 0)),
                shift_camelot(cm["camelot"], int(cand.get("key_shift", 0) or 0)),
            )
            key_pen = 0.0 if harmonic else 8.0
            same_artist = (
                cur_m.get("artist")
                and cur_m["artist"].lower() == cm.get("artist", "").lower()
            )
            artist_bonus = -4.0 if same_artist else 0.0
            return bpm_pct * 1.4 + key_pen + artist_bonus

        nxt = min(remaining, key=cost)
        ordered.append(nxt)
        remaining.remove(nxt)
    return ordered


def resolve_marks(entry: dict, meta: dict, wav: np.ndarray, voc: np.ndarray | None) -> tuple[float, float]:
    """Snapped (in, out) seconds for one plan entry."""
    factor = float(entry.get("bpm_factor", 1.0))
    win = int(entry.get("window_bars", 2))
    r_in = parse_time(entry.get("rough_in"))
    r_out = parse_time(entry.get("rough_out"))
    if entry.get("exact") and r_in is not None and r_out is not None:
        downs = meta.get("downbeats") or [r_in, r_out]
        near = lambda t: min(downs, key=lambda d: abs(d - t))
        # Highlight marks are already on phrase boundaries: don't move them.
        return tuple(near(t) if abs(near(t) - t) < 0.25 else t for t in (r_in, r_out))
    in_t = snap_downbeat(
        meta, wav, r_in if r_in is not None else float(meta.get("suggested_in", 0.0)),
        win, "in", factor, voc,
    )
    def_out = float(meta.get("suggested_out", min(meta["duration"] - 2.0, in_t + 95.0)))
    out_t = snap_downbeat(meta, wav, r_out if r_out is not None else def_out, win, "out", factor, voc)
    if out_t <= in_t + 6.0:
        out_t = min(meta["duration"] - 0.5, in_t + 30.0)
    return in_t, out_t


def _prepare_gap(plan: dict, gap_idx: int) -> dict:
    metas = load_all_meta()
    tracks = plan["tracks"]
    if gap_idx < 0 or gap_idx >= len(tracks) - 1:
        raise IndexError(f"Invalid gap index: {gap_idx}")

    ea, eb = tracks[gap_idx], tracks[gap_idx + 1]
    ma, mb = resolve_meta(ea, metas), resolve_meta(eb, metas)
    wa, _ = sf.read(ma["wav"], dtype="float32", always_2d=True)
    wb, _ = sf.read(mb["wav"], dtype="float32", always_2d=True)
    va, ia = _load_stems_for(ma)
    vb, ib = _load_stems_for(mb)

    fa = float(ea.get("bpm_factor", 1.0))
    fb = float(eb.get("bpm_factor", 1.0))
    bpm_a, bpm_b = effective_bpm(ma, fa), effective_bpm(mb, fb)
    beats_ov = int(ea.get("beats", 8))
    _, out_t = resolve_marks(ea, ma, wa, va)
    in_t, _ = resolve_marks(eb, mb, wb, vb)
    beat_a = 60.0 / bpm_a
    beat_b = 60.0 / bpm_b
    out_voc = vocal_band_rms(wa, out_t - beat_a, out_t + 0.15 * beat_a, va)
    in_voc = vocal_band_rms(wb, in_t, in_t + 2.0 * beat_b, vb)

    ga = track_gain(Path(ma["wav"]), *resolve_marks(ea, ma, wa, va))
    gb = track_gain(Path(mb["wav"]), *resolve_marks(eb, mb, wb, vb))
    wa, va, ia = (None if x is None else x * ga for x in (wa, va, ia))
    wb, vb, ib = (None if x is None else x * gb for x in (wb, vb, ib))

    wa, va, ia = shift_key(ea, wa, va, ia)
    wb, vb, ib = shift_key(eb, wb, vb, ib)
    cam_a = shift_camelot(ma["camelot"], int(ea.get("key_shift", 0) or 0))
    cam_b = shift_camelot(mb["camelot"], int(eb.get("key_shift", 0) or 0))

    _, matched_b = effective_bpm_ratio(bpm_a, bpm_b)
    diff_pct = round(abs(matched_b - bpm_a) / max(bpm_a, 1.0) * 100.0, 1)
    harm = is_harmonic(cam_a, cam_b)
    has_stems_pair = va is not None and ia is not None
    auto_mode = choose_auto_mode(bpm_a, cam_a, bpm_b, cam_b, has_stems_pair)

    return {
        "ea": ea, "eb": eb, "ma": ma, "mb": mb,
        "wa": wa, "wb": wb, "va": va, "ia": ia, "vb": vb, "ib": ib,
        "bpm_a": bpm_a, "bpm_b": bpm_b, "beats_ov": beats_ov,
        "out_t": out_t, "in_t": in_t,
        "out_voc": round(min(1.0, out_voc * 4.0), 2),
        "in_voc": round(min(1.0, in_voc * 4.0), 2),
        "diff_pct": diff_pct, "harmonic": harm,
        "has_stems": has_stems_pair, "auto_mode": auto_mode,
    }


def render_single_preview(plan: dict, gap_idx: int) -> dict:
    """Render the exact current transition/FX rack setting for one gap."""
    ctx = _prepare_gap(plan, gap_idx)
    ea = ctx["ea"]
    req = ea.get("transition", "auto")
    mode = ctx["auto_mode"] if req == "auto" else req
    fx_ov = ea.get("fx") if req != "auto" and isinstance(ea.get("fx"), dict) else None

    tr, a_pre, b_post = render_transition(
        mode, ctx["wa"], ctx["wb"], ctx["bpm_a"], ctx["bpm_b"],
        ctx["out_t"], ctx["in_t"], beats_ov=ctx["beats_ov"],
        fx_override=fx_ov,
        voc_a=ctx["va"], inst_a=ctx["ia"], voc_b=ctx["vb"], inst_b=ctx["ib"],
            meta_a=ctx["ma"], meta_b=ctx["mb"], harmonic=ctx["harmonic"],
    )
    lead = ctx["wa"][max(0, a_pre - 4 * SR):a_pre]
    tail = ctx["wb"][b_post:min(len(ctx["wb"]), b_post + 4 * SR)]
    clip = safe_peak(np.vstack([lead, tr, tail]))

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"gap_{gap_idx:02d}_custom.wav"
    sf.write(str(PREVIEW_DIR / fname), clip, SR, subtype="PCM_16")
    return {
        "gap_idx": gap_idx,
        "mode": req,
        "resolved_mode": mode,
        "filename": fname,
        "duration_s": round(len(clip) / SR, 2),
        "bpm_a": round(ctx["bpm_a"], 1),
        "bpm_b": round(ctx["bpm_b"], 1),
        "bpm_diff_pct": ctx["diff_pct"],
        "harmonic": ctx["harmonic"],
        "has_stems": ctx["has_stems"],
        "auto_mode": ctx["auto_mode"],
        "snapped_out": round(ctx["out_t"], 2),
        "snapped_in": round(ctx["in_t"], 2),
        "out_vocal": ctx["out_voc"],
        "in_vocal": ctx["in_voc"],
    }


def render_previews_for_gap(plan: dict, gap_idx: int, modes: list[str] | None = None) -> dict:
    ctx = _prepare_gap(plan, gap_idx)
    mode_list = modes or list(AUDITION_PACK)
    # Skip stem-only duplicates if no stems exist
    if not ctx["has_stems"]:
        mode_list = [m if m != "vocal_echo_out" else "echo_out" for m in mode_list]
        mode_list = list(dict.fromkeys(mode_list))

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    def _one(mode: str) -> dict:
        tr, a_pre, b_post = render_transition(
            mode, ctx["wa"], ctx["wb"], ctx["bpm_a"], ctx["bpm_b"],
            ctx["out_t"], ctx["in_t"], beats_ov=ctx["beats_ov"],
            voc_a=ctx["va"], inst_a=ctx["ia"], voc_b=ctx["vb"], inst_b=ctx["ib"],
            meta_a=ctx["ma"], meta_b=ctx["mb"], harmonic=ctx["harmonic"],
        )
        lead = ctx["wa"][max(0, a_pre - 4 * SR):a_pre]
        tail = ctx["wb"][b_post:min(len(ctx["wb"]), b_post + 4 * SR)]
        clip = safe_peak(np.vstack([lead, tr, tail]))
        fname = f"gap_{gap_idx:02d}_{mode}.wav"
        sf.write(str(PREVIEW_DIR / fname), clip, SR, subtype="PCM_16")
        return {"mode": mode, "filename": fname, "duration_s": round(len(clip) / SR, 2)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        previews = list(pool.map(_one, mode_list))

    return {
        "gap_idx": gap_idx,
        "bpm_a": round(ctx["bpm_a"], 1),
        "bpm_b": round(ctx["bpm_b"], 1),
        "camelot_a": ctx["ma"]["camelot"],
        "camelot_b": ctx["mb"]["camelot"],
        "bpm_diff_pct": ctx["diff_pct"],
        "harmonic": ctx["harmonic"],
        "has_stems": ctx["has_stems"],
        "auto_mode": ctx["auto_mode"],
        "snapped_out": round(ctx["out_t"], 2),
        "snapped_in": round(ctx["in_t"], 2),
        "out_vocal": ctx["out_voc"],
        "in_vocal": ctx["in_voc"],
        "previews": previews,
    }


# Tracks are levelled to TRACK_LUFS before mixing (headroom for overlaps);
# the finished mix is then raised to MIX_LUFS with a peak limiter.
TRACK_LUFS = -18.0
MIX_LUFS = -14.0
_LUFS_CACHE: dict[tuple, float] = {}


def measure_lufs(wav_path: Path, start: float = 0.0, end: float | None = None) -> float:
    st = Path(wav_path).stat()
    key = (str(wav_path), st.st_size, st.st_mtime_ns, start, end)
    if key not in _LUFS_CACHE:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}",
             *([] if end is None else ["-t", f"{end - start:.3f}"]), "-i", str(wav_path),
             "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
            check=True, capture_output=True, text=True,
        )
        found = re.findall(r"I:\s+(-?[\d.]+) LUFS", res.stderr)
        _LUFS_CACHE[key] = float(found[-1]) if found else -70.0
    return _LUFS_CACHE[key]


def track_gain(wav_path: Path, in_t: float, out_t: float) -> float:
    """Linear gain that brings the part being played to TRACK_LUFS (silence is left alone)."""
    lufs = measure_lufs(wav_path, round(in_t, 3), round(out_t, 3))
    if lufs <= -60.0:
        return 1.0
    return float(10.0 ** (np.clip(TRACK_LUFS - lufs, -12.0, 9.0) / 20.0))


def encode_output(raw_wav: Path, final_out: Path) -> None:
    ext = final_out.suffix.lower()
    codec = (
        ["-c:a", "aac", "-b:a", "256k"]
        if ext == ".m4a"
        else ["-c:a", "libmp3lame", "-b:a", "320k"]
    )
    lufs = measure_lufs(raw_wav)
    gain_db = 0.0 if lufs <= -60.0 else MIX_LUFS - lufs
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(raw_wav),
            "-af", f"volume={gain_db:.2f}dB,alimiter=limit=0.7:level=disabled",
            "-ar", str(SR), *codec, str(final_out),
        ],
        check=True,
    )


def export_full_mix(plan: dict, output_name: str = "my_krnb_mix.m4a") -> dict:
    metas = load_all_meta()
    tracks = plan["tracks"]
    if len(tracks) < 2:
        raise ValueError("Need at least 2 tracks to export a mix.")

    def load(e: dict) -> tuple:
        """Load one track, snap its marks and level it. Only two are held at a time."""
        m = resolve_meta(e, metas)
        w, _ = sf.read(m["wav"], dtype="float32", always_2d=True)
        voc, inst = _load_stems_for(m)
        factor = float(e.get("bpm_factor", 1.0))
        in_t, out_t = resolve_marks(e, m, w, voc)
        w, voc, inst = shift_key(e, w, voc, inst)
        g = track_gain(Path(m["wav"]), in_t, out_t)
        w, voc, inst = (None if x is None else x * g for x in (w, voc, inst))
        return e, m, w, voc, inst, effective_bpm(m, factor), in_t, out_t

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chunks = []
    cur = load(tracks[0])
    prev_b_start = int(cur[6] * SR)
    cursor_s = 0.0
    title0 = cur[1].get("display_title") or cur[1]["title"]
    tracklist = [f"00:00  {title0}"]

    for next_entry in tracks[1:]:
        nxt = load(next_entry)
        ea, ma, wa, va, ia, bpm_a, _, out_t = cur
        _, mb, wb, vb, ib, bpm_b, in_t, _ = nxt
        req = ea.get("transition", "auto")
        cam_a = shift_camelot(ma["camelot"], int(ea.get("key_shift", 0) or 0))
        cam_b = shift_camelot(mb["camelot"], int(nxt[0].get("key_shift", 0) or 0))
        mode = (
            choose_auto_mode(bpm_a, cam_a, bpm_b, cam_b, va is not None)
            if req == "auto" else req
        )
        fx_ov = ea.get("fx") if req != "auto" and isinstance(ea.get("fx"), dict) else None
        beats_ov = int(ea.get("beats", 8))
        # A short segment may already be used up by the previous overlap: move OUT later.
        out_t = max(out_t, min(ma["duration"] - 0.5, prev_b_start / SR + beats_ov * 60.0 / bpm_a))

        tr, a_pre, b_post = render_transition(
            mode, wa, wb, bpm_a, bpm_b, out_t, in_t,
            beats_ov=beats_ov, min_a_start=prev_b_start,
            fx_override=fx_ov, voc_a=va, inst_a=ia, voc_b=vb, inst_b=ib,
            meta_a=ma, meta_b=mb, harmonic=is_harmonic(cam_a, cam_b),
        )
        if a_pre > prev_b_start:
            body = wa[prev_b_start:a_pre].copy()
            chunks.append(body)
            cursor_s += len(body) / SR
        mm, ss = divmod(int(cursor_s), 60)
        title_b = mb.get("display_title") or mb["title"]
        tracklist.append(f"{mm:02d}:{ss:02d}  {title_b}")
        chunks.append(tr)
        cursor_s += len(tr) / SR
        prev_b_start = b_post
        cur = nxt

    # Always leave enough of the last track to fade out on.
    tail_end = min(len(cur[2]), max(int(cur[7] * SR), prev_b_start + 4 * SR))
    if tail_end > prev_b_start:
        chunks.append(cur[2][prev_b_start:tail_end].copy())
    last = chunks[-1].copy()
    fade_n = min(len(last), 4 * SR)
    last[-fade_n:] *= np.cos(np.linspace(0.0, np.pi / 2, fade_n, dtype=np.float32))[:, None]
    chunks[-1] = last

    full = safe_peak(np.vstack(chunks))
    raw_wav = OUT_DIR / "_full_mix_raw.wav"
    sf.write(str(raw_wav), full, SR, subtype="FLOAT")

    safe_name = Path(output_name).name
    final_out = OUT_DIR / safe_name
    encode_output(raw_wav, final_out)
    raw_wav.unlink(missing_ok=True)

    tl_text = "\n".join(tracklist) + "\n"
    stem = final_out.stem
    tl_name = "tracklist.txt" if stem == "my_krnb_mix" else f"{stem}.tracklist.txt"
    (OUT_DIR / tl_name).write_text(tl_text)

    size_mb = final_out.stat().st_size / (1024 * 1024)
    return {
        "filename": safe_name,
        "duration_min": round(len(full) / SR / 60.0, 2),
        "size_mb": round(size_mb, 2),
        "apple_music_ok": size_mb < 200.0 and (len(full) / SR) < 7200,
        "tracklist": tl_text,
    }


def main():
    ap = argparse.ArgumentParser(description="CLI runner for magicDJ mix_plan.json")
    ap.add_argument("plan", help="Path to mix_plan.json")
    ap.add_argument("--previews", action="store_true", help="Render showcase preview pack per gap")
    ap.add_argument("--all-modes", action="store_true", help="With --previews, render every preset")
    ap.add_argument("--output", default="my_krnb_mix.m4a", help="Filename inside out/")
    args = ap.parse_args()

    if not Path(args.plan).exists():
        ap.error(f"{args.plan} not found. Start the web studio and open it once after analyzing to create it.")
    plan = json.loads(Path(args.plan).read_text())
    known = load_all_meta()
    for e in [t for t in plan["tracks"] if t.get("id") not in known and not t.get("file")]:
        print(f"[warn] skipping unavailable track: {e.get('id')}")
        plan["tracks"].remove(e)
    if args.previews:
        modes = ALL_MODES if args.all_modes else None
        for i in range(len(plan["tracks"]) - 1):
            info = render_previews_for_gap(plan, i, modes=modes)
            print(
                f"Gap {i+1:02d}->{i+2:02d}: auto={info['auto_mode']} | "
                f"diff={info['bpm_diff_pct']}% | harmonic={info['harmonic']} | "
                f"stems={info['has_stems']} | out={info['snapped_out']}s -> in={info['snapped_in']}s"
            )
    res = export_full_mix(plan, args.output)
    print(f"Exported out/{res['filename']} ({res['duration_min']} min, {res['size_mb']} MB)")
    if not res["apple_music_ok"]:
        print("Warning: Exceeds Apple Music Sync Library limit (200 MB / 2 hrs).")
    print("\nTracklist:\n" + res["tracklist"])


if __name__ == "__main__":
    main()
