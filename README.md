# magicDJ Studio

Local Rough-Marker → Smart-Cut Mixtape Studio powered by `CPJKU/beat_this` (beats + downbeats on MPS), `demucs-mlx` (Apple Silicon MLX vocals/instrumental stems), `librosa` (Camelot key + section detection), a modular stereo DSP FX rack, optional Claude API Mix Director (Claude Haiku 5.5 by default; set `ANTHROPIC_MODEL=claude-sonnet-5-6` for Sonnet), FastAPI, and `wavesurfer.js` v7.

## Quick Start

```bash
cd magicDJ

# First time only (macOS on Apple Silicon, Python 3.12)
brew install ffmpeg rubberband
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Every time after
source .venv/bin/activate

# 1) Pre-analyze tracks + extract Demucs MLX stems + detect sections
python analyze.py ~/Desktop/music --model final0 --stems

# 2) Launch the browser studio (optional: put ANTHROPIC_API_KEY=... in a .env file; git ignores it)
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` to:
- View the setlist energy arc, Camelot-coded decks, detected phrase sections (`Shift+click` a section to snap the Region box), and Demucs vocal-density heatline
- Audition **Mix / Inst / Vocal** stems directly inside any deck
- Pick from 17 categorized presets (*Clean Blends*, *Loop + FX*, *FX Cuts*, *Stem FX*) or expand the **Modular FX Rack** (`blend`, `loop`, `loop_roll`, `stem_swap`, `brake`, `backspin`, `cut` + stackable HPF sweep, underwater LPF, ping-pong echo, reverb wash, stutter gate, breath gap, vocal echo-out)
- Preview your exact custom FX combo or an 8-preset parallel audition pack
- Run **✦ AI Mix Director** (Local Smart Director for free, or Claude API when `ANTHROPIC_API_KEY` is provided)
- Save named **playlists** (stored in `playlists/`), undo an auto-order or AI mix, and export each playlist to its own `out/<name>.m4a`
- Lower or raise any song by up to 2 semitones so its key matches its neighbours
- **Auto Highlights**: find each song's hook, order by key and tempo, and join them with the beat-locked **Smooth** transition
- Export a loudness-normalized 256 kbps AAC `.m4a` mix + `out/tracklist.txt` under Apple Music's 200 MB Sync Library cap

### Headless CLI

```bash
# mix_plan.json is created when you first open the web studio after analyzing
python engine.py mix_plan.json --previews --output my_krnb_mix.m4a
```
