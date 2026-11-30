# RPCS3 Frame Gen

A low-latency, low-CPU frame generation project for emulators that run games at a native **30fps**, starting with [RPCS3](https://rpcs3.net) (PS3).

**Status:** early research. There's an offline Python prototype; nothing runs in real time yet.

## Goals

- **Few artifacts at a 30fps base.** Existing tools are tuned for 60fps+ input and break down at 30.
- **Low latency.** Interpolation adds about half a frame (around 16.7ms at 30fps) plus processing time. We aim to keep the total near 20ms, with an optional extrapolation mode later.
- **Near-zero CPU cost.** Everything runs as Vulkan compute on the GPU, with no readbacks, because RPCS3 already saturates the CPU.
- **Portable core.** The algorithm lives in one library, so other Vulkan emulators can use it later.

## Why work inside the emulator

External tools only see the finished image. Inside RPCS3 we can get:

1. **The depth buffer.** It resolves what's in front where motion is ambiguous, which fixes halos around moving objects.
2. **The pre-HUD image** (per game). We can interpolate the 3D scene only and draw the latest HUD on top.
3. **Exact frame timing and scene cuts.** These give perfect pacing, and let us skip interpolation across camera cuts.

## Roadmap

1. **Offline prototype**, in [`prototype/`](prototype/). Python and OpenCV, scored against real frames. *v0 (colour only) and v1 (depth-aware) done.*
2. **GPU port.** GLSL compute shaders in a standalone Vulkan app that reads image files.
3. **Vulkan layer.** Intercept `vkQueuePresentKHR`, so it works with any Vulkan emulator. Colour only.
4. **RPCS3 integration.** A fork that hooks the Vulkan present path, adding depth, frame timing and HUD capture.
5. **Tuning.** Pacing, latency measurement, and an optional extrapolation mode.

## Pipeline

**Colour only (v0).** Downscale → bidirectional optical flow → forward/backward consistency check → warp both frames to the midpoint → confidence-weighted blend, falling back to a plain cross-fade where neither frame is trusted. This is what a Vulkan layer will be able to do, since it only sees the finished image.

**Depth-aware (v1).** Used when a depth map is available, which it will be inside RPCS3:

1. **Depth as a second opinion on motion.** Motion is also estimated on the depth maps, where objects stand out clearly even when their colours blend into the background. Each pixel keeps whichever estimate matches both colour and depth better.
2. **Borrow motion from the same surface.** Where motion is unreliable (object edges, or background that's about to be covered), pixels take the motion of nearby reliable pixels at a similar depth.
3. **Tell occlusion apart from bad matches.** If a pixel lands on something closer in the other frame, it's being covered up, not mismatched, so it stays trusted.
4. **Push pixels forward with a depth test.** Every pixel of each real frame is moved to where it will be at the midpoint. Where two land on the same spot, the closer one wins, as in a GPU depth test. Spots nothing lands on are newly uncovered, so they're taken from the other frame only.

## First target game

**MotorStorm: Pacific Rift.** It has fast motion, heavy particles (mud, dust, water), a busy HUD, and a 60fps patch we can use for reference frames. See [docs/capturing-motorstorm-pacific-rift.md](docs/capturing-motorstorm-pacific-rift.md).

## Testing method

Use 60fps footage (60fps-patched games, research datasets, or the built-in synthetic clip). Drop every other frame, regenerate the dropped frames, and compare them with the real ones using PSNR and SSIM.

| Method (synthetic clip) | PSNR | SSIM | PSNR around object edges |
|---|---|---|---|
| Repeat frame (no frame gen) | 13.7 dB | 0.20 | |
| Naive 50/50 blend | 15.0 dB | 0.22 | |
| Prototype v0, colour only | 25.8 dB | 0.93 | 17.5 dB |
| **Prototype v1, with depth** | **29.6 dB** | **0.96** | **24.2 dB** |

PSNR is measured in decibels, and every +3 dB roughly halves the remaining error. "Around object edges" scores only the area within 24 pixels of an object outline, where occlusion errors happen.

![prototype v1 comparison](docs/images/prototype_v1_depth.png)

*Top: the real frame, v1 with depth, v0 colour only. Bottom: v1's error, v0's error (brighter = worse), and v1's confidence.*

The colour-only version misread the disc's motion completely (its texture looks like the background), so it ghosted the whole disc and left a bright ring of error around it. With depth, the disc lands in the right place and only a thin outline of error remains. The cost is time: about 480 ms per frame on the CPU versus 85 ms, but every added step is a simple per-pixel operation that maps well to GPU compute shaders.

The biggest remaining error is around the HUD box. HUD handling is next.

## Note

This is an independent project and isn't affiliated with or endorsed by the RPCS3 team.

## License

MIT. See [LICENSE](LICENSE). Code that ends up inside an RPCS3 fork falls under RPCS3's GPL-2.0 licence, because that is what the fork inherits.
