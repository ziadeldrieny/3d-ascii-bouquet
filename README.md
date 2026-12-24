# 3D ASCII Bouquet

A real-time 3D ASCII/code-art bouquet rendered live in a landscape
1280x720 window (Python + NumPy + pygame), inspired by the code-art
videos of @halilcolak.dev and @larpmde.

![Bouquet](screenshot.png)

## Features
- Procedural 3D bouquet: 7 pink flower heads with gold centres, green
  stems, one purple ribbon bow, falling petals
- 15-second seamless loop: particle assembly -> bloom opening ->
  orbit/zoom hero -> dissolve -> repeat, with no visible cut
  (every motion is an integer number of cycles per loop)
- Per-part luminance separation, real normals with key/rim/spec
  lighting, ambient-occlusion seams, directional edge glyphs,
  semantic words in highlights (`petal`, `rose`, `bow`, `stem`)
- Smooth motion: per-head springs, travelling wave stem->tip,
  glyph hysteresis (no shimmer), fixed-timestep 1/120 simulation
  with render interpolation
- Fast: dirty-cell diffing on a persistent surface, soft-z bincount
  G-buffer, ~17 ms/frame at a 205x80 glyph grid; fullscreen (F) renders at native resolution with more cells, not bigger glyphs
- Generated ambient sound loop synced to the 15 s animation
  (soft pad chords + plucks + assemble/dissolve whoosh)
- Scrolling source-code pane beside the artwork
- Petal separation: per-part ID channel with dark depth-crevice seams
  and directional seam glyphs between overlapping petals

## Run
```bash
pip install numpy pygame
python bouquet_gui_v8.py
```
On Windows you can also double-click `run-bouquet-gui-v8.bat`.

Keys: `F` fullscreen, `M` mute, `q` / `Esc` quit.

## Files
- `bouquet_v8.py` - scene, shading, timeline, springs (core)
- `bouquet_gui_v8.py` - landscape window, renderer, code pane, sound
- `bouquet_sound.wav` - generated 15 s ambient loop (regenerated on run)
