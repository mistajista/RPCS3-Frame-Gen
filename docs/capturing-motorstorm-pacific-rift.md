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

- **Settings → Output**: compression would add its own artifacts and pollute the scores, so record losslessly. Recent OBS versions (31 and later) no longer have the Simple-mode "Lossless Quality" option and quietly fall back to normal H.264. Instead, switch Output Mode to **Advanced**, open the **Recording** tab, set Type to **Custom Output (FFmpeg)**, Container Format **matroska**, Video Encoder **utvideo**, Audio Encoder **pcm_s16le**. Expect about 5 GB per minute at 720p.
- **Settings → Video**: Common FPS Values **60**, Base and Output resolution **1280x720**.
- Source: **Game Capture** of the RPCS3 game window, resized to fill the 1280x720 canvas (right-click, Transform, Fit to screen, and Scale Filtering **Area**). On a high-resolution or high-DPI screen the windowed game isn't a clean 16:9 size, so **play fullscreen** (Alt+Enter) and use Game Capture's "Capture any fullscreen application" mode.
- Optional: set hotkeys for Start/Stop Recording (Settings → Hotkeys) so you never have to leave the game.

### Avoid boosting on the main test lap

With the 60fps patch, boosting adds a camera shake that the game doesn't normally have. Shake jumps randomly between frames, so no interpolator can predict it. Record one lap **without boosting** as the clean baseline, and keep a boost lap as a stress test.

## 3. What to record

**Record one or two full laps in a single file**, for example `mspr_lap1.mkv`. That's easier than lining up separate clips, and one lap usually covers everything we want to test anyway.

While you play (or when you watch it back), **jot down rough times** for the interesting moments. Times as your video player shows them are fine, to the nearest few seconds:

| Moment | Why it's useful | Example note |
|---|---|---|
| Flat-out on a straight | Large, steady motion | `0:20–0:30 straight` |
| Hard cornering, camera swinging | Fast rotation, background coming into view | `0:45–0:55 hairpin` |
| Driving through mud and dust | Particles (the hardest case) | `1:10–1:25 mud` |
| Splashing through water | Particles and transparency | `2:05–2:15 water` |
| A crash with debris | Sudden, chaotic motion | `2:40 crash` |
| Race start with the countdown | HUD changing over a moving scene | `0:00–0:10 start` |

If something doesn't come up naturally (say, no crash), don't worry. We can record it later.

**Disk space:** lossless recording is big. Expect roughly **1–3 GB per minute** of video, so a two-lap recording of 4–6 minutes can take 5–20 GB. Check you have the space before you start. You can delete the recording once we've pulled out the sections we need.

## 4. Turn recordings into test frames and score them

From the `prototype` folder, pull out one section at a time using your notes:

```
python extract_frames.py C:\path\to\mspr_lap1.mkv --start 1:10 --end 1:25 --out mspr_mud
python framegen.py eval mspr_mud --out mspr_mud_results
```

Repeat with a different `--start`, `--end` and `--out` for each section (`mspr_water`, `mspr_corners` and so on), so each one gets its own scores.

Why sections rather than the whole lap? The extracted frames are full-quality PNG images, which take far more space than the video (several GB per minute of gameplay), and scoring takes a fraction of a second per frame. A 10–20 second section is plenty for a test.

`extract_frames.py` removes repeated frames, splits the section wherever a frame went missing, and reports the game's actual frame rate. For large windows, add `--scale 0.5` to make experiments faster.

## 5. Share the results

Either connect the project folder in the Claude desktop app (the **+** menu, then **Add folder**) so Claude can read the clips directly, or share the printed scores (and which section they came from) plus a few `compare_*.png` images.
