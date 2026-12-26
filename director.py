#!/usr/bin/env python3
"""AI Mix Director: Claude API planner + deterministic local fallback + beat_this cut guard."""
import json
import os
from pathlib import Path
from typing import Any

import soundfile as sf
from dotenv import dotenv_values

from analyze import stem_paths
from engine import (
    ALL_MODES,
    BASE_MODES,
    DELAY_DIVS,
    PRESET_FX,
    auto_order_tracks,
    choose_auto_mode,
    effective_bpm,
    effective_bpm_ratio,
    is_harmonic,
    normalize_fx,
    snap_downbeat,
)


ENV_PATH = Path(__file__).resolve().parent / ".env"


def env_setting(name: str, default: str = "") -> str:
    """Read from .env (re-read each time, so no restart is needed), else the environment."""
    value = (dotenv_values(ENV_PATH).get(name) or "").strip()
    return value or os.getenv(name, default).strip()


def has_anthropic_key() -> bool:
    return bool(env_setting("ANTHROPIC_API_KEY"))


def build_director_context(metas: dict[str, dict], track_ids: list[str] | None = None) -> list[dict]:
    ids = track_ids if track_ids else list(metas.keys())
    items = []
    for tid in ids:
        m = metas.get(tid)
        if not m:
            continue
        items.append({
            "id": m["id"],
            "title": m.get("display_title") or m.get("title"),
            "artist": m.get("artist", ""),
            "duration_s": round(float(m["duration"]), 1),
            "bpm": round(float(m["bpm"]), 2),
            "key": m.get("key", ""),
            "camelot": m.get("camelot", ""),
            "has_stems": bool(m.get("has_stems", False)),
            "vocal_source": m.get("vocal_source", "bandpass"),
            "suggested_in": m.get("suggested_in", 0.0),
            "suggested_out": m.get("suggested_out", round(min(float(m["duration"]), 95.0), 1)),
            "sections": [
                {
                    "label": s["label"],
                    "start": s["start"],
                    "end": s["end"],
                    "bars": s["bars"],
                    "energy": s["energy"],
                    "vocal": s["vocal"],
                }
                for s in m.get("sections", [])
            ],
        })
    return items


def _pick_section_span(meta: dict, target_s: float) -> tuple[float, float, str]:
    sections = meta.get("sections") or []
    dur = float(meta["duration"])
    if not sections:
        return 0.0, round(min(dur - 2.0, target_s), 2), "Default opening highlight"

    best_score = -1e9
    best_span = (
        float(meta.get("suggested_in", 0.0)),
        float(meta.get("suggested_out", min(dur - 2.0, target_s))),
        "Suggested highlight",
    )
    n = len(sections)
    for i in range(n):
        for j in range(i, n):
            t0 = float(sections[i]["start"])
            t1 = float(sections[j]["end"])
            span = t1 - t0
            if span < max(30.0, target_s * 0.5) or span > min(dur, target_s * 1.6 + 20.0):
                continue
            labels = [sections[k]["label"] for k in range(i, j + 1)]
            has_ch = 1.0 if "chorus" in labels else 0.0
            len_pen = abs(span - target_s) / max(20.0, target_s * 0.45)
            entry_bonus = 0.35 if sections[i]["label"] in ("intro", "verse", "chorus") else 0.0
            exit_vocal = float(sections[j].get("vocal", 0.5))
            score = has_ch * 1.6 + entry_bonus - 0.85 * len_pen - 0.45 * exit_vocal
            if score > best_score:
                best_score = score
                desc = f"{sections[i]['label']} → {sections[j]['label']} ({round(span)}s, exit vocal {int(exit_vocal * 100)}%)"
                best_span = (t0, t1, desc)
    return best_span


def validate_and_guard_plan(
    raw_tracks: list[dict],
    metas: dict[str, dict],
) -> list[dict]:
    """Validate IDs, clamp bounds, normalize FX config, and snap rough marks to clean downbeats."""
    seen = set()
    guarded: list[dict] = []

    for item in raw_tracks:
        tid = item.get("id")
        if not tid or tid not in metas or tid in seen:
            continue
        seen.add(tid)
        m = metas[tid]
        dur = float(m["duration"])
        try:
            factor = float(item.get("bpm_factor", 1.0))
            if factor not in (0.5, 1.0, 2.0):
                factor = 1.0
        except (TypeError, ValueError):
            factor = 1.0

        try:
            win = int(item.get("window_bars", 2))
            win = min((1, 2, 4), key=lambda x: abs(x - win))
        except (TypeError, ValueError):
            win = 2

        try:
            beats = int(item.get("beats", 8))
            beats = min((4, 8, 16, 32), key=lambda x: abs(x - beats))
        except (TypeError, ValueError):
            beats = 8

        try:
            r_in = float(item.get("rough_in", m.get("suggested_in", 0.0)))
        except (TypeError, ValueError):
            r_in = float(m.get("suggested_in", 0.0))
        try:
            r_out = float(item.get("rough_out", m.get("suggested_out", min(dur - 2.0, 95.0))))
        except (TypeError, ValueError):
            r_out = float(m.get("suggested_out", min(dur - 2.0, 95.0)))

        r_in = max(0.0, min(dur - 12.0, r_in))
        r_out = max(r_in + min(24.0, dur - r_in), min(dur - 0.5, r_out))

        # Snap gently onto real low-vocal beat_this downbeat (using Demucs vocals if available)
        w, _ = sf.read(m["wav"], dtype="float32", always_2d=True)
        sp = stem_paths(tid)
        voc = None
        if sp["vocals"].exists():
            voc, _ = sf.read(str(sp["vocals"]), dtype="float32", always_2d=True)
        sn_in = snap_downbeat(m, w, r_in, window_bars=min(4, win), role="in", bpm_factor=factor, vocals_wav=voc)
        sn_out = snap_downbeat(m, w, r_out, window_bars=min(4, win), role="out", bpm_factor=factor, vocals_wav=voc)
        if sn_out <= sn_in + 12.0:
            sn_in, sn_out = r_in, r_out

        trans = item.get("transition", "auto")
        if trans != "auto" and trans != "custom" and trans not in PRESET_FX:
            trans = "auto"

        fx_raw = item.get("fx") if isinstance(item.get("fx"), dict) else None
        fx_norm = normalize_fx(fx_raw, fallback_preset=trans if trans in PRESET_FX else "bass_swap") if (
            fx_raw or trans in PRESET_FX
        ) else None

        guarded.append({
            "id": tid,
            "rough_in": round(float(sn_in), 2),
            "rough_out": round(float(sn_out), 2),
            "window_bars": win,
            "beats": beats,
            "bpm_factor": factor,
            "transition": trans,
            **({"fx": fx_norm} if fx_norm is not None else {}),
            **({"ai_reason": str(item["ai_reason"]).strip()} if item.get("ai_reason") else {}),
            **({"ai_transition_reason": str(item["ai_transition_reason"]).strip()}
               if item.get("ai_transition_reason") else {}),
        })
    return guarded


def run_local_director(
    metas: dict[str, dict],
    prompt: str = "",
    seg_target_s: float = 90.0,
) -> dict:
    """Fast deterministic AI-style arranger using sections, stems, BPM, Camelot key, and vibe."""
    p = (prompt or "").lower()
    want_energy = any(k in p for k in ("hype", "club", "energetic", "upbeat", "fast", "party"))
    want_chill = any(k in p for k in ("chill", "night", "younap", "smooth", "ambient", "slow", "dream"))
    want_vocal = any(k in p for k in ("vocal", "lyric", "acapella", "voice"))

    base_entries = [{"id": tid, "bpm_factor": 1.0} for tid in metas.keys()]
    ordered = auto_order_tracks(base_entries, metas)

    tracks = []
    for i, e in enumerate(ordered):
        m = metas[e["id"]]
        t0, t1, sec_note = _pick_section_span(m, seg_target_s)
        entry: dict[str, Any] = {
            "id": m["id"],
            "rough_in": t0,
            "rough_out": t1,
            "window_bars": 2,
            "beats": 16 if want_chill else 8,
            "bpm_factor": 1.0,
            "transition": "auto",
            "ai_reason": sec_note,
        }
        if i < len(ordered) - 1:
            nm = metas[ordered[i + 1]["id"]]
            bpm_a = effective_bpm(m, 1.0)
            bpm_b = effective_bpm(nm, 1.0)
            _, matched_b = effective_bpm_ratio(bpm_a, bpm_b)
            diff_pct = abs(matched_b - bpm_a) / max(bpm_a, 1.0) * 100.0
            harm = is_harmonic(m["camelot"], nm["camelot"])
            stems_ok = bool(m.get("has_stems", False))

            if want_vocal and stems_ok:
                mode = "vocal_echo_out" if i % 2 == 0 else "stem_inst_loop"
                reason = f"Stem-based vocal fade ({diff_pct:.1f}% BPM Δ, {'harmonic' if harm else 'key reset'})"
            elif want_energy:
                if harm and diff_pct <= 4.5:
                    mode = "loop_roll_build" if i % 2 == 0 else "stutter_drop"
                    reason = f"High-energy build across harmonic match ({m['camelot']}→{nm['camelot']})"
                else:
                    mode = "backspin" if diff_pct > 5.0 else "loop_drop_cut"
                    reason = f"Crisp energy reset into next drop ({m['camelot']}→{nm['camelot']})"
            elif want_chill:
                if stems_ok and not harm:
                    mode = "vocal_echo_out"
                    reason = f"Smooth vocal echo-out masks key change ({m['camelot']}→{nm['camelot']})"
                elif harm:
                    mode = "loop_echo_wash" if i % 2 == 0 else "lpf_underwater"
                    reason = f"Dreamy harmonic blend ({m['camelot']}→{nm['camelot']}, {diff_pct:.1f}% BPM Δ)"
                else:
                    mode = "reverb_wash"
                    reason = f"Warm reverb wash softens key shift ({m['camelot']}→{nm['camelot']})"
            else:
                mode = choose_auto_mode(bpm_a, m["camelot"], bpm_b, nm["camelot"], stems_ok)
                if mode == "bass_swap" and i % 2 == 1:
                    mode = "loop_echo_wash"
                reason = f"Balanced pick ({diff_pct:.1f}% BPM Δ, {'key match' if harm else 'key reset'})"

            entry["transition"] = mode
            entry["fx"] = normalize_fx(PRESET_FX[mode], fallback_preset=mode)
            entry["ai_transition_reason"] = reason
        tracks.append(entry)

    guarded = validate_and_guard_plan(tracks, metas)
    vibe_label = "High-Energy" if want_energy else ("Late-Night Smooth" if want_chill else "Balanced K-R&B")
    return {
        "engine_used": "local",
        "mix_title": f"{vibe_label} Mix ({len(guarded)} Tracks)",
        "notes": (
            f"Arranged locally using detected phrase sections, BPM progression, Camelot harmony"
            f"{', and Demucs vocal stems' if any(m.get('has_stems') for m in metas.values()) else ''}."
        ),
        "tracks": guarded,
    }


def run_claude_director(
    metas: dict[str, dict],
    prompt: str = "",
    seg_target_s: float = 90.0,
    api_key: str | None = None,
    model: str | None = None,
) -> dict:
    """Use Claude API via structured tool-use to direct track order, section cuts, and FX stack."""
    key = (api_key or env_setting("ANTHROPIC_API_KEY")).strip()
    if not key:
        raise ValueError("Missing ANTHROPIC_API_KEY (set env var or paste key in the modal).")

    import anthropic

    ctx = build_director_context(metas)
    system_prompt = (
        "You are an expert K-R&B / hip-hop mixtape DJ & arranger (in the style of smooth curated "
        "YouTube K-R&B mixes). You receive structured audio analysis extracted locally by "
        "beat_this (BPM/downbeats), librosa (Camelot key, sections, energy), and demucs-mlx "
        "(vocal stem density). You DO NOT hear audio directly, so ALWAYS pick rough_in and rough_out "
        "from real section boundaries provided in each track's `sections` array — preferring clean "
        "entries and low-vocal exits. Match harmonic keys on the Camelot wheel (same number or ±1 "
        "same letter). Vary transitions tastefully across the set (don't repeat the same FX on every "
        "gap); use `vocal_echo_out` / `stem_inst_loop` when `has_stems` is true, and pair loop+FX "
        "(`loop_echo_wash`, `loop_roll_build`, `loop_filter_rise`, `loop_drop_cut`) or washes "
        "(`reverb_wash`, `lpf_underwater`, `ping_pong_echo`, `backspin`) purposefully. Call the "
        "`save_mix_plan` tool once with the full ordered plan."
    )

    user_msg = (
        f"Style / vibe instructions: {prompt or 'Smooth late-night K-R&B mix, ~1.5 min highlights per song, clean vocal-free transitions.'}\n"
        f"Target highlight length per track: ~{int(seg_target_s)} seconds.\n"
        f"Available presets: {', '.join(ALL_MODES)} (or 'custom' with explicit fx).\n"
        f"Analyzed tracks JSON:\n{json.dumps(ctx, ensure_ascii=False, indent=2)}"
    )

    tool_schema = {
        "name": "save_mix_plan",
        "description": "Save the complete ordered DJ mix plan with section cuts and transition FX.",
        "input_schema": {
            "type": "object",
            "properties": {
                "mix_title": {"type": "string"},
                "notes": {"type": "string"},
                "tracks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "rough_in": {"type": "number"},
                            "rough_out": {"type": "number"},
                            "bpm_factor": {"type": "number", "enum": [0.5, 1.0, 2.0]},
                            "window_bars": {"type": "integer", "enum": [1, 2, 4]},
                            "beats": {"type": "integer", "enum": [4, 8, 16, 32]},
                            "transition": {"type": "string", "enum": ["auto", "custom", *ALL_MODES]},
                            "fx": {
                                "type": "object",
                                "properties": {
                                    "base": {"type": "string", "enum": BASE_MODES},
                                    "loop_beats": {"type": "integer", "enum": [1, 2, 4, 8]},
                                    "hpf_sweep": {"type": "boolean"},
                                    "lpf_muffle": {"type": "boolean"},
                                    "ping_pong_echo": {"type": "boolean"},
                                    "reverb_wash": {"type": "boolean"},
                                    "stutter_gate": {"type": "boolean"},
                                    "breath_gap": {"type": "boolean"},
                                    "vocal_echo_out": {"type": "boolean"},
                                    "delay_div": {"type": "string", "enum": list(DELAY_DIVS.keys())},
                                    "fx_mix": {"type": "number"},
                                },
                            },
                            "ai_reason": {"type": "string"},
                            "ai_transition_reason": {"type": "string"},
                        },
                        "required": ["id", "rough_in", "rough_out", "transition", "ai_reason"],
                    },
                },
            },
            "required": ["mix_title", "notes", "tracks"],
        },
    }

    chosen_model = (model or env_setting("ANTHROPIC_MODEL", "claude-haiku-5-5")).strip()
    client = anthropic.Anthropic(api_key=key)
    # Current models reject a forced tool_choice; the system prompt asks for the call.
    # Streaming avoids timeouts on long plans. Larger models can also retry a declined
    # request on a fallback model; Haiku has no server-side fallback.
    fallback = {} if "haiku" in chosen_model else {
        "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default",
    }
    with client.beta.messages.stream(
        model=chosen_model,
        max_tokens=32000,
        system=system_prompt,
        tools=[{**tool_schema, "eager_input_streaming": True}],
        tool_choice={"type": "auto"},
        output_config={"effort": "high"},
        **fallback,
        messages=[{"role": "user", "content": user_msg}],
    ) as stream:
        resp = stream.get_final_message()

    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude declined this request.")
    if resp.stop_reason != "tool_use":
        # A cut-off or text-only reply must not be saved as a plan.
        raise RuntimeError(f"Claude did not return a mix plan (stopped: {resp.stop_reason}).")

    plan_payload = None
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == "save_mix_plan":
            plan_payload = block.input
            break
    tracks_out = plan_payload.get("tracks") if isinstance(plan_payload, dict) else None
    if not isinstance(tracks_out, list) or not tracks_out or not all(isinstance(t, dict) for t in tracks_out):
        raise RuntimeError("Claude did not return a valid mix plan tool payload.")

    guarded = validate_and_guard_plan(plan_payload["tracks"], metas)
    # Include any tracks Claude accidentally omitted at the end using safe defaults
    included_ids = {t["id"] for t in guarded}
    for tid, m in metas.items():
        if tid not in included_ids:
            guarded.append({
                "id": tid,
                "rough_in": m.get("suggested_in", 0.0),
                "rough_out": m.get("suggested_out", min(float(m["duration"]) - 2.0, 95.0)),
                "window_bars": 2,
                "beats": 8,
                "bpm_factor": 1.0,
                "transition": "auto",
                "ai_reason": "Appended (omitted by AI)",
            })

    return {
        "engine_used": f"claude ({chosen_model})",
        "mix_title": plan_payload.get("mix_title", "Claude Directed Mix"),
        "notes": plan_payload.get("notes", ""),
        "tracks": guarded,
    }
