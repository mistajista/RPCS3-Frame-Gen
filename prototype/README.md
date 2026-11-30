# Frame-gen prototype (step 1)

An offline Python version of a 30→60fps frame interpolator. It's slow (around 70 ms per frame on the CPU), but it lets you try ideas quickly before porting them to Vulkan compute shaders.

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

Open `results/compare_*.png`. The top row shows the real frame, the interpolated frame and a naive blend. The bottom row shows the error map, the motion estimate and the confidence map.

## With your own footage

Record a 60fps-patched game with OBS, then:

```
python extract_frames.py capture.mkv --out my_clip
python framegen.py eval my_clip --out my_results
```

`extract_frames.py` drops repeated frames (which you'll get when the emulator runs below 60fps), detects missed frames and splits the clip at them. No ffmpeg is needed. See [the MotorStorm capture guide](../docs/capturing-motorstorm-pacific-rift.md) for recommended settings.

To interpolate a single pair: `python framegen.py interp a.png b.png --out mid.png`

## Knobs

- `--flow-scale 0.5`: resolution used for motion estimation. Lower is faster but less precise.
- `--preset medium`: optical flow quality (`ultrafast`, `fast` or `medium`).

## Known weak spots (next things to improve)

- **Edges of moving objects** (occlusion): needs depth-aware warping.
- **HUD**: needs HUD detection or a pre-HUD capture.
