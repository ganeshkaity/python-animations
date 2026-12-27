# GaneshSpace — Python 3D Code Animations

Python code that types itself into animated 3D sculptures (1080×1920, 30 FPS, 15–20 s) rendered with OpenGL 4.1.
Built on [FORM//FLUX](https://github.com/Sxnjiq/formflux) and expanded with 6 custom episodes, including a strictly binary (`0`/`1`) samurai katana, a Gargantua black hole, an Iron Man Mark III helmet, a vintage rangefinder camera, an Arc Reactor, and a Staunton chess knight.

![Original six sculptures: rose, butterfly, watch, cherry tree, astronaut, bouquet](preview.jpg)

## Project Structure

```text
python-animations/
├── render.py                  # CLI entry point (renders MP4 or PNG stills to out/)
├── requirements.txt           # numpy, scipy, moderngl, Pillow, imageio-ffmpeg
├── preview.jpg                # Preview banner of the original six episodes
├── LICENSE                    # MIT License (Copyright (c) 2026 Sxnjiq)
├── .gitignore                 # Ignores .venv/, __pycache__/, out/, .DS_Store
├── engine/                    # Shared OpenGL rendering engine
│   ├── __init__.py
│   ├── camera.py              # Perspective camera and look-at transforms
│   ├── episode.py             # Base Episode interface and defaults
│   ├── export.py              # H.264 MP4 writer via imageio-ffmpeg
│   ├── geometry.py            # Parametric sheets, tubes, ellipsoids, normals, curvature
│   ├── glyphs.py              # Font atlas, GPU instancing, per-character shading
│   ├── lighting.py            # Key/rim light, shadow maps, ambient occlusion
│   ├── particles.py           # Character flight and curl-wind drift
│   ├── pixels.py              # Optional pixel-art backdrop layers
│   ├── quotes.py              # Source code line extraction for typed characters
│   ├── renderer.py            # Multi-pass frame pipeline and bloom
│   ├── sampling.py            # Surface typesetting and row layout
│   └── timeline.py            # Cue timeline scheduling
├── episodes/                  # 12 sculpture episodes
│   ├── __init__.py
│   ├── rose.py                # Original — blooming rose (15 s)
│   ├── butterfly.py           # Original — animated butterfly (15 s)
│   ├── watch.py               # Original — skeleton watch & gear train (15 s)
│   ├── cherry.py              # Original — cherry blossom tree (20 s)
│   ├── astronaut.py           # Original — astronaut with pixel backdrop (20 s)
│   ├── bouquet.py             # Original — light-ramped rose bouquet (15 s)
│   ├── katana.py              # Custom — binary 0/1 samurai katana (15 s)
│   ├── blackhole.py           # Custom — Gargantua black hole (18 s)
│   ├── ironman.py             # Custom — Mark III helmet assembly (15 s)
│   ├── camera.py              # Custom — Leica-style rangefinder camera (15 s)
│   ├── reactor.py             # Custom — Mark I/II Arc Reactor (15 s)
│   └── knight.py              # Custom — Staunton chess knight (15 s)
├── fonts/
│   ├── DejaVuSansMono-Bold.ttf
│   └── LICENSE_DEJAVU.txt
└── out/                       # Generated output (gitignored): ganeshspace_<episode>.mp4
```

## Requirements

- macOS, Windows, or Linux with a GPU and driver supporting **OpenGL 4.1**.
- **Python 3.12** (recommended via [uv](https://docs.astral.sh/uv/), or standard `pip`).
- [Git](https://git-scm.com/downloads) (or download the ZIP from GitHub).

`ffmpeg` (via `imageio-ffmpeg`) and the DejaVu Sans Mono font are bundled with the project.

## Install

Using **uv** (recommended):

```powershell
git clone https://github.com/ganeshkaity/python-animations.git
cd python-animations
uv venv --python 3.12
uv pip install -r requirements.txt
```

Using **pip** (Python 3.12):

```powershell
git clone https://github.com/ganeshkaity/python-animations.git
cd python-animations
pip install -r requirements.txt
```

## Render

Outputs are saved to `out/ganeshspace_<episode>.mp4` (no window opens; progress prints in the terminal). Videos have no audio.

```powershell
# Using uv
uv run render.py katana
uv run render.py blackhole
uv run render.py ironman
uv run render.py camera
uv run render.py reactor
uv run render.py knight

# Or using Python 3.12 directly
python render.py rose --still 9.5 12    # Quick PNG preview frames
```

## Episodes

| Episode | File | Duration | Description |
|---|---|---|---|
| `rose` | `episodes/rose.py` | 15 s | Blooming rose typed petal by petal |
| `butterfly` | `episodes/butterfly.py` | 15 s | Winged butterfly with hinged motion |
| `watch` | `episodes/watch.py` | 15 s | Exploded skeleton watch with meshing gears |
| `cherry` | `episodes/cherry.py` | 20 s | Cherry blossom tree with falling petals (`OBJECT_001`) |
| `astronaut` | `episodes/astronaut.py` | 20 s | Astronaut with relief cloth & pixel backdrop (`OBJECT_005`) |
| `bouquet` | `episodes/bouquet.py` | 15 s | Light-ramped ASCII rose bouquet (`OBJECT_006`) |
| `katana` | `episodes/katana.py` | 15 s | Samurai katana (`shinogi-zukuri`) made strictly of `0` and `1` |
| `blackhole` | `episodes/blackhole.py` | 18 s | Gargantua black hole with concentric lensing rings & slow intro |
| `ironman` | `episodes/ironman.py` | 15 s | Hard-surface Mark III helmet with U-notched gold faceplate & HUD |
| `camera` | `episodes/camera.py` | 15 s | Vintage rangefinder camera with exploded optics & live 8-blade iris |
| `reactor` | `episodes/reactor.py` | 15 s | Mark I/II Arc Reactor with 10 copper coils & heartbeat core |
| `knight` | `episodes/knight.py` | 15 s | Sculpted Staunton chess knight on a turned obsidian plinth |

## Adding a New Episode

1. Copy an existing episode (e.g. `episodes/butterfly.py` or `episodes/katana.py`).
2. Implement `parts`, `palette`, `cues()`, `pose(t)`, `births()`, `tones()`, and `camera(t)`.
3. Register the class in `EPISODES` inside `render.py`.

Useful episode options:
- `formed = True` & `Part(single=True)`: complete from frame 0, one glyph per sheet (see `episodes/cherry.py`).
- `Part(chars="01")`, `swap = (2.0, 2.0)`, `sparkle = 0.0`: restrict glyphs strictly to fixed characters (see `episodes/katana.py`).
- `tint()` & `finish()`: per-glyph live color shifts, traveling sheen waves, and brightness pulses.
- `settle`: delay when surfaces start occluding geometry behind them.
- `ramp = 1`, `even = True`, `hollow`: light-driven ASCII shading (`.:@`) as used in `episodes/bouquet.py`.
- `relief`, `symbols`, `backdrop()`: shaded cloth behind large glyphs and pixel-art layers (see `episodes/astronaut.py`).

## Credits & License

- Original engine and the first six episodes (`rose`, `butterfly`, `watch`, `cherry`, `astronaut`, `bouquet`) are from [Sxnjiq/formflux](https://github.com/Sxnjiq/formflux), licensed under the **MIT License** — see [LICENSE](LICENSE).
- The font in `fonts/` is DejaVu Sans Mono under [its own free license](fonts/LICENSE_DEJAVU.txt).
