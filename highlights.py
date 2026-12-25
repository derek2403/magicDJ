"""Find each song's highlight (hook) and build a smooth, harmonic running order."""
from itertools import permutations
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from analyze import SR, stem_paths
from smooth import bar_grid

OVERLAP_BEATS = 16


def _norm(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, 5), np.percentile(x, 95)
    return np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def _bar_features(meta: dict):
    bars = bar_grid(meta)
    wav, _ = sf.read(meta["wav"], dtype="float32", always_2d=True)
    sp = stem_paths(meta["id"])
    src = sp["vocals"] if sp["vocals"].exists() else Path(meta["wav"])
    voc, _ = sf.read(str(src), dtype="float32", always_2d=True)
    hop = 2048
    mel = librosa.resample(voc.mean(axis=1), orig_sr=SR, target_sr=22050)
    mix = librosa.resample(wav.mean(axis=1), orig_sr=SR, target_sr=22050)
    # Sung melody and backing chords: a chorus repeats both.
    chroma = np.vstack([
        librosa.feature.chroma_stft(y=mel, sr=22050, hop_length=hop),
        librosa.feature.chroma_stft(y=mix, sr=22050, hop_length=hop),
    ])
    energy, vocal, pitch = [], [], []
    for a, b in zip(bars[:-1], bars[1:]):
        i, j = int(a * SR), max(int(a * SR) + 1, int(b * SR))
        energy.append(np.sqrt(np.mean(wav[i:j] ** 2) + 1e-12))
        vocal.append(np.sqrt(np.mean(voc[i:j] ** 2) + 1e-12))
        f0, f1 = int(a * 22050 / hop), max(int(a * 22050 / hop) + 1, int(b * 22050 / hop))
        v = chroma[:, f0:min(f1, chroma.shape[1])].mean(axis=1) if f0 < chroma.shape[1] else np.zeros(24)
        pitch.append(v / max(np.linalg.norm(v), 1e-9))
    return bars, np.array(energy), np.array(vocal), np.array(pitch)


def find_highlight(meta: dict, target_bars: int = 32) -> dict:
    """Return the in/out seconds of the best phrase-aligned section containing the hook."""
    bars, energy, vocal, pitch = _bar_features(meta)
    n = len(energy)
    if n < 16:
        return {"in": bars[0], "out": bars[-1], "hook": bars[0]}
    en, vo = _norm(energy), _norm(vocal)

    # Repetition: how closely each 4-bar phrase recurs elsewhere in the song.
    sim = pitch @ pitch.T
    rep = np.zeros(n)
    for i in range(n - 3):
        others = [np.mean([sim[i + k, j + k] for k in range(4)]) for j in range(n - 3) if abs(i - j) >= 8]
        if others:
            rep[i] = np.mean(sorted(others)[-2:])
    rep[n - 3:] = rep[n - 4]
    hot = 0.4 * en + 0.4 * _norm(rep) + 0.2 * vo

    # Phrase phase: songs change most on phrase boundaries.
    change = np.r_[0.0, np.abs(np.diff(en)) + np.abs(np.diff(vo))]
    phase = max(range(4), key=lambda p: change[p::4].mean())
    hook = max(range(phase, n - 8, 4), key=lambda i: hot[i:i + 8].mean() + 0.15 * vo[i:i + 8].mean())

    best = None
    for start in range(phase, n - 12, 4):
        for length in (24, 28, 32, 36, 40):
            end = start + length
            if end > n - 2 or not (start <= hook and hook + 8 <= end):
                continue
            score = hot[start:end].mean()
            score -= 0.006 * abs(length - target_bars)
            # The mix-in bars should be clear of singing, and so should the hand-off at the end.
            score -= 0.1 * vo[start:start + 2].mean()
            # Where the singers hand over: third bar going in, third from last going out.
            score -= 0.15 * vo[start + 2]
            score -= 0.15 * vo[end - 3]
            # Skip dead intros; don't open long before the music does.
            score -= 0.25 * max(0.0, 0.45 - en[start:start + 4].mean())
            # Leave the hook near the front so the song gets to the point.
            score -= 0.004 * max(0, hook - start - 8)
            if best is None or score > best[0]:
                best = (score, start, end)
    if best is None:
        start = max(0, min(hook, n - target_bars))
        best = (0.0, start, min(n, start + target_bars))
    _, start, end = best
    return {"in": float(bars[start]), "out": float(bars[end]), "hook": float(bars[hook])}


def build_highlight_plan(entries: list[dict], metas: dict[str, dict], is_harmonic, shift_camelot) -> list[dict]:
    """Highlight every track and order them for matching keys and close tempos."""
    def key_of(e):
        return shift_camelot(metas[e["id"]]["camelot"], int(e.get("key_shift", 0)))

    def cost(order):
        total = 0.0
        for a, b in zip(order, order[1:]):
            bpm_a, bpm_b = metas[a["id"]]["bpm"], metas[b["id"]]["bpm"]
            total += (0.0 if is_harmonic(key_of(a), key_of(b)) else 10.0) + abs(bpm_a - bpm_b) / bpm_a * 100.0
        return total

    if len(entries) <= 8:
        order = list(min(permutations(entries), key=cost))
    else:
        order, rest = [entries[0]], list(entries[1:])
        while rest:
            nxt = min(rest, key=lambda e: cost([order[-1], e]))
            order.append(nxt)
            rest.remove(nxt)

    out = []
    for e in order:
        h = find_highlight(metas[e["id"]])
        entry = {k: e[k] for k in ("id", "bpm_factor", "key_shift") if k in e}
        entry.update(
            rough_in=round(h["in"], 2), rough_out=round(h["out"], 2), exact=True,
            window_bars=2, beats=OVERLAP_BEATS, transition="smooth",
        )
        out.append(entry)
    return out
