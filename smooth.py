"""Beat-locked stem transition with a gradual return to the next track's tempo."""
import numpy as np
import pyrubberband as pyrb
from scipy.signal import butter, sosfiltfilt

SR = 44100
GLIDE_BEATS = 16
MAX_TEMPO_GAP = 0.12


def beat_grid(meta: dict, anchor: float, count: int) -> np.ndarray:
    """count+1 beat times starting (count>0) or ending (count<0) at anchor.

    Follows detected beats but ignores double detections and fills holes.
    """
    period = 60.0 / float(meta["bpm"])
    beats = np.asarray(meta.get("beats") or [], dtype=float)
    step = 1 if count >= 0 else -1
    grid = [float(anchor)]
    for _ in range(abs(count)):
        want = grid[-1] + step * period
        if len(beats):
            near = float(beats[np.argmin(np.abs(beats - want))])
            if abs(near - want) <= 0.12 * period:
                want = near
        grid.append(want)
    times = np.array(grid if step > 0 else grid[::-1])
    if len(times) < 3:
        return times
    # One steady tempo through the detected beats: following each one wobbles the speed.
    k = np.arange(len(times))
    period_fit, start = np.polyfit(k, times, 1)
    return start + period_fit * k


def bar_grid(meta: dict) -> np.ndarray:
    """Downbeats spaced like real 4/4 bars."""
    bar = 240.0 / float(meta["bpm"])
    downs = meta.get("downbeats") or meta.get("beats", [])[::4]
    grid: list[float] = []
    for d in downs:
        if grid and d - grid[-1] < 0.75 * bar:
            continue
        while grid and d - grid[-1] > 1.5 * bar:
            grid.append(grid[-1] + bar)
        grid.append(float(d))
    while grid and grid[-1] + bar <= float(meta["duration"]):
        grid.append(grid[-1] + bar)
    return np.array(grid)


def _fade(t: np.ndarray, start: float, end: float) -> np.ndarray:
    x = np.clip((t - start) / (end - start), 0.0, 1.0)
    return (x * x * (3.0 - 2.0 * x)).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2) + 1e-12)) if len(x) else 0.0


def _match_stems(wav, voc, inst, a: int, b: int):
    """Scale stems so their sum is as loud as the original (separation can rescale them)."""
    total = voc[a:b] + inst[a:b]
    power = float(np.sum(total ** 2))
    g = float(np.sum(wav[a:b] * total) / power) if power > 1e-9 else 1.0
    g = float(np.clip(g, 0.7, 1.4))
    return voc[a:b] * g, inst[a:b] * g


def _quiet_spot(voc: np.ndarray, beats: int, lo: float, hi: float, prefer: float) -> float:
    """Position (0..1) in [lo, hi] where the singing pauses, close to prefer."""
    n = len(voc)
    half = max(1, int(n / beats / 2))
    spots = np.arange(lo, hi + 1e-9, 0.5 / beats)
    level = np.array([_rms(voc[max(0, int(p * n) - half):int(p * n) + half]) for p in spots])
    loud = max(float(level.max()), 1e-6)
    return float(spots[np.argmin(level / loud + 0.6 * np.abs(spots - prefer))])


def _best_splice(tail: np.ndarray, wav_b: np.ndarray, b1: int) -> int:
    """Shift (within 10 ms) where B's original audio lines up with the warped tail."""
    edge, reach = len(tail), int(0.01 * SR)
    mono = tail.mean(axis=1)
    best, best_d = -2.0, 0
    for d in range(-reach, reach + 1, 4):
        a, b = b1 - edge + d, b1 + d
        if a < 0 or b > len(wav_b):
            continue
        other = wav_b[a:b].mean(axis=1)
        score = float(np.dot(mono, other) / (np.linalg.norm(mono) * np.linalg.norm(other) + 1e-9))
        if score > best:
            best, best_d = score, d
    return best_d


def smooth_transition(
    wav_a, voc_a, inst_a, wav_b, voc_b, inst_b,
    meta_a: dict, meta_b: dict, out_t: float, in_t: float,
    bpm_a: float, bpm_b: float, harmonic: bool, beats: int = 16, min_a_start: int = 0,
):
    """Return (audio, a_pre_sample, b_post_sample), or None when this mix can't be beat-matched."""
    if abs(bpm_b - bpm_a) / bpm_a > MAX_TEMPO_GAP:
        return None
    ga = beat_grid({**meta_a, "bpm": bpm_a}, out_t, -beats)
    while beats > 4 and ga[0] * SR < min_a_start:
        beats //= 2
        ga = ga[-(beats + 1):]
    a0, a1 = int(ga[0] * SR), min(len(wav_a), int(ga[-1] * SR))
    if a0 < max(0, min_a_start) or a1 - a0 < SR:
        return None
    gb = beat_grid({**meta_b, "bpm": bpm_b}, in_t, beats + GLIDE_BEATS)
    b0, b1 = int(gb[0] * SR), int(gb[-1] * SR)
    if b0 < 0 or b1 > len(wav_b):
        return None

    # Output beat positions: A's grid through the overlap, then ease back to B's own tempo.
    target = [int(round((t - ga[0]) * SR)) for t in ga]
    pa = float(np.mean(np.diff(ga)))
    for k in range(GLIDE_BEATS):
        w = (k + 1) / GLIDE_BEATS
        native = gb[beats + k + 1] - gb[beats + k]
        target.append(target[-1] + int(round(((1 - w) * pa + w * native) * SR)))
    source = [int(round(t * SR)) - b0 for t in gb]

    # One warp for both stems keeps them phase-locked to each other.
    vb_seg, ib_seg = _match_stems(wav_b, voc_b, inst_b, b0, b1)
    stack = np.hstack([ib_seg, vb_seg])
    source[-1] = len(stack)
    warped = pyrb.timemap_stretch(stack, SR, list(zip(source, target))).astype(np.float32)
    total = target[-1]
    if len(warped) < total:
        warped = np.pad(warped, ((0, total - len(warped)), (0, 0)))
    b_inst, b_voc = warped[:total, :2], warped[:total, 2:]

    n = min(target[beats], a1 - a0, total)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    av, ai = _match_stems(wav_a, voc_a, inst_a, a0, a0 + n)
    bi, bv = b_inst[:n], b_voc[:n]

    sos = butter(4, 180.0, btype="low", fs=SR, output="sos")
    low_a = sosfiltfilt(sos, ai, axis=0).astype(np.float32)
    low_b = sosfiltfilt(sos, bi, axis=0).astype(np.float32)
    # Clashing keys: keep the two songs' harmony together for a shorter time.
    s = _fade(t, 0.1, 0.9) if harmonic else _fade(t, 0.3, 0.7)
    swap = _fade(t, 0.5 - 2.0 / beats, 0.5 + 2.0 / beats)
    # Hand the singing over in pauses: A finishes a line, then B comes in.
    a_done = _quiet_spot(av, beats, 0.25, 0.65, 0.5)
    b_start = _quiet_spot(bv, beats, a_done + 0.5 / beats, 0.85, a_done + 2.0 / beats)
    half_beat = 0.5 / beats
    mix = (
        (ai - low_a) * np.cos(0.5 * np.pi * s) + (bi - low_b) * np.sin(0.5 * np.pi * s)
        + low_a * (1.0 - swap) + low_b * swap
        # Vocals take turns: A finishes before B starts.
        + av * (1.0 - _fade(t, a_done - 2 * half_beat, a_done))
        + bv * _fade(t, b_start - half_beat, b_start + half_beat)
    ).astype(np.float32)

    # Ride the level so the overlap neither sags nor jumps between the two songs.
    beat_n = max(1, int(pa * SR))
    before = _rms(wav_a[max(0, a0 - 8 * beat_n):a0]) or _rms(wav_a[a0:a1])
    after = _rms(b_inst[n:] + b_voc[n:])
    centres, gains = [0], [1.0]
    for i in range(0, n - beat_n + 1, beat_n):
        pos = (i + beat_n / 2) / n
        want = before * (1 - pos) + after * pos
        window = mix[max(0, i - beat_n):i + 2 * beat_n]
        centres.append(i + beat_n // 2)
        gains.append(float(np.clip(want / max(_rms(window), 1e-6), 0.85, 1.5)))
    centres.append(n)
    gains.append(1.0)
    mix *= np.interp(np.arange(n), centres, gains).astype(np.float32)[:, None]

    out = np.vstack([mix, b_inst[n:] + b_voc[n:]])
    # Start on A's untouched audio and land on B's, so neither join can click.
    edge = int(0.03 * SR)
    g = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, None]
    out[:edge] = wav_a[a0:a0 + edge] * (1 - g) + out[:edge] * g
    d = _best_splice(out[-edge:], wav_b, b1)
    out[-edge:] = out[-edge:] * (1 - g) + wav_b[b1 - edge + d:b1 + d] * g
    return out.astype(np.float32), a0, b1 + d
