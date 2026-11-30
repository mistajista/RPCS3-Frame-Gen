# Frame-gen prototype (step 1)

An offline Python version of a 30→60fps frame interpolator. It's slow (around 85 ms per frame on the CPU for colour only, around 480 ms with depth), but it lets you try ideas quickly before porting them to Vulkan compute shaders.

## Setup (Windows)

1. Install Python 3.11+ from python.org. During install, tick "Add Python to PATH".
2. Open a terminal in this folder and run:
   ```
   pip install numpy opencv-python
   ```

## Try it

```
python framegen.py synth --out test_clip        # make a synthetic 60fps clip
python framegen.py eval test_clip --out results # drop every other frame, rebuild, score
```

The synthetic clip comes with a depth map for every frame (in `test_clip/depth/`), so `eval` scores two versions side by side: colour only, and depth-aware. It also prints a separate score for the area around object edges, where depth helps most.

Open `results/compare_*.png`. The top row shows the real frame, the depth-aware result and the colour-only result. The bottom row shows the error of each (brighter = worse) and the confidence map. For footage without depth, such as game recordings, you get the colour-only result next to a naive blend instead.

Add `--no-depth` to `eval` to ignore depth maps even when they exist.

## With your own footage

Record a 60fps-patched game with OBS, then:

```
python extract_frames.py capture.mkv --out my_clip
python framegen.py eval my_clip --out my_results
```

For a long recording such as a full lap, take one section at a time with `--start` and `--end` (seconds or minutes:seconds):

```
python extract_frames.py lap1.mkv --start 1:10 --end 1:25 --out mud
```

`extract_frames.py` drops repeated frames (which you'll get when the emulator runs below 60fps), detects missed frames and splits the clip at them. No ffmpeg is needed. See [the MotorStorm capture guide](../docs/capturing-motorstorm-pacific-rift.md) for recommended settings.

To interpolate a single pair: `python framegen.py interp a.png b.png --out mid.png`. If you have depth maps for them, add `--depth-a da.png --depth-b db.png`.

## Depth maps

A depth map is a greyscale image the same size as the frame, where darker means closer to the camera. `eval` looks for them in a `depth` folder next to the frames, with the same file names (for example `clip/depth/00012.png` for `clip/00012.png`). 16-bit PNG is best; 8-bit works too. Real game footage has no depth yet: we'll get it from inside RPCS3 at step 4 of the roadmap.

## Knobs

- `--flow-scale 0.5`: resolution used for motion estimation. Lower is faster but less precise.
- `--preset medium`: optical flow quality (`ultrafast`, `fast` or `medium`).

## Known weak spots (next things to improve)

- **Edges of moving objects** (occlusion): much improved with depth-aware warping. Without depth, it's still the main weak spot.
- **HUD**: needs HUD detection or a pre-HUD capture.
- **Speed with depth**: the depth-aware steps are slow in Python. They're simple per-pixel work, so they should be cheap as GPU shaders.
