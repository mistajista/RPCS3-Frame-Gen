# Capturing test footage: MotorStorm: Pacific Rift

This is our first real test game: fast motion, mud and water particles, a busy HUD. We record it with the **60fps patch** on, so every other frame can serve as the real answer we score against.

Your PC **doesn't need to hold 60fps** for this. If the game runs at 40fps, we still collect its real consecutive frames and throw away the repeats.

## 1. RPCS3 setup

1. **Manage → Game Patches**, search "MotorStorm", and enable the 60fps / unlock-framerate patch. Read the patch's notes in that window and apply any settings it asks for (some 60fps patches need a Vblank or clock-scale change).
2. For capture, keep the **resolution scale at 100%** (native 720p) and turn **FSR off**. That keeps files small and stops sharpening from affecting the results.
3. Turn off RPCS3's **performance overlay**, so it isn't recorded.

### Check how the game behaves when it's slow

Play a race and watch:
- **It runs in slow motion when below 60fps.** This is ideal: every frame is the same amount of game time apart.
- **It stays at normal speed but looks choppy.** The game is skipping game time. That's still usable, but frames are spaced unevenly, so results will be noisier. Please tell me if this is what you see.

## 2. OBS setup

- **Settings → Output** (Simple mode): set Recording Quality to **"Lossless Quality, Tremendously Large File Size"** and Recording Format to **mkv**. Compression would add its own artifacts and pollute the scores.
- **Settings → Video**: Common FPS Values **60**. Set the Base and Output resolution to the RPCS3 window size.
- Source: **Game Capture** (or Window Capture) of the RPCS3 game window.

Lossless files are huge (several GB per minute), so keep clips short.

## 3. What to record

Make 15–30 second clips, one file each:

| File | What | Why |
|---|---|---|
| `mspr_straight.mkv` | Flat-out on a straight | Large, steady motion |
| `mspr_corners.mkv` | Hard cornering, camera swinging | Fast rotation, background coming into view |
| `mspr_mud.mkv` | Driving through mud and dust | Particles (the hardest case) |
| `mspr_water.mkv` | Splashing through water | Particles and transparency |
| `mspr_crash.mkv` | A crash with debris | Sudden, chaotic motion |
| `mspr_start.mkv` | Race start with the countdown | HUD changing over a moving scene |

## 4. Turn recordings into test frames and score them

From the `prototype` folder:

```
python extract_frames.py C:\path\to\mspr_mud.mkv --out mspr_mud_clip
python framegen.py eval mspr_mud_clip --out mspr_mud_results
```

`extract_frames.py` removes repeated frames, splits the clip wherever a frame went missing, and reports the game's actual frame rate. For large windows, add `--scale 0.5` to make experiments faster.

## 5. Share the results

Either connect the project folder in the Claude desktop app (the **+** menu, then **Add folder**) so Claude can read the clips directly, or share the printed scores and a few `compare_*.png` images.
