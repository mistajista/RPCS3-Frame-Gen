# Near-ground motion experiments (work in progress, 2026-12-01)

Goal: fix the wrong motion on fast near-ground gravel in MotorStorm: Pacific Rift
(volcano track, lap 1). Scripts here are throwaway experiments; they read the
extracted sections from `D:/FrameGen/frames/<section>` (see the capture guide).
Run them from this folder, e.g. `python plane.py`.

## What's wrong
`diag.py`, comparing DIS (A->B, a 30fps step) with "true-ish" motion built from
two 60fps half-steps (A->mid->B), on `mspr_dust`:

| Image rows | Real motion | DIS measures | Error |
|---|---|---|---|
| 50-60% | 13.8 px | 12.8 px | 0.7 px |
| 60-70% | 27.4 px | 16.6 px | 7.3 px |
| 70-80% | 28.9 px | 10.3 px | 18.8 px |

DIS badly **underestimates** big motion on the near ground. Likely cause: the
near ground stretches a lot between frames (perspective), and DIS matches
square patches that can only slide, not stretch.

## Ceilings (why PSNR barely moves)
- `oracle.py`: warping with motion measured from the real middle frame
  (cheating) gives 25.8 dB (dust) / 27.2 dB (corners) vs ~22 / 21 now.
- `oracle2.py`: feeding the true-ish A<->B motion into the *current* pipeline
  only gives 22.6 / 21.4 dB, so better A<->B motion alone is worth at most
  ~+0.6 dB PSNR here. The rest is uneven camera bounce (`nonlin.py`: the real
  middle frame sits 1-2 px, up to ~8 px, off halfway) and how unforgiving
  high-contrast gravel is to any small misplacement.

## Tried (PSNR all / bottom third, mean of 4 lap-1 sections; baseline 20.86 / 18.62)
| Idea | Result | Script |
|---|---|---|
| Full-res flow | 20.95 / 18.72 | exp/v1 |
| Tuned DIS (finer scale, bigger patches, more iterations) | 20.72 / 18.49 | v1 |
| DIS coarsest scale 3 / 2 | 20.86 / 20.81 | est.py |
| Brute-force block search at 1/4 res (GPU-friendly) | 20.52; + DIS refine 20.82 (flow error got worse: 12.2 -> 15.9 px) | est.py |
| Homography candidate picked per pixel by colour cost | 20.69-20.72 | ground.py |
| Forward splatting to midpoint, motion size as depth stand-in | 21.48 on dust+corners (baseline 21.45) | splat.py |
| **Ground-plane pre-warp**: fit homography to mid-ground motion, warp B by it, DIS the leftover, compose; pick per pixel among DIS / plane / zero motion | flow error 12.2 -> **5.9 px**; PSNR 20.69 / 18.31; lap 2 drops (bridge 26.85 -> 26.04, cars 34.17 -> 31.40) | plane.py |

`plane_prewarp_crop.png` (from `vis.py`): the plane pre-warp makes the gravel
visibly sharper and closer to the real frame than the current method, but the
static HUD ("Pos", "Lap") and the car's hood get torn, and on lap 2 the plane
model is applied where it doesn't belong (the per-pixel pick by colour cost is
not reliable on repetitive texture).

## Next steps
1. Keep the plane pre-warp but only where it belongs: restrict to a ground
   mask (below the horizon, above the hood) and protect static pixels
   (HUD/hood) with a temporal "unchanged across several frames" mask rather
   than per-pair colour cost.
2. Judge it with something besides PSNR, since PSNR prefers blur on gravel:
   e.g. sharpness/ghosting score, or the shake-tolerant score per row band.
3. Then score all 8 sections (lap 1 volcano + lap 2 jungle) with `framegen.py
   eval`, including the shake-tolerant column, and open a PR.
