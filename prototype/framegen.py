#!/usr/bin/env python3
"""
framegen.py - offline prototype of a 30fps -> 60fps frame interpolator.

This is step 1 of the plan: a slow, readable reference implementation in
Python/OpenCV. Every stage maps to a compute shader we will write later.

Pipeline (for two real frames A and B, producing the frame halfway between):
  1. Downscale + grayscale          (cheap motion estimation)
  2. Bidirectional optical flow     A->B and B->A, coarse-to-fine (DIS)
  3. Consistency check              forward and backward flow should cancel;
                                    where they don't, that's occlusion or a
                                    bad match -> low confidence
  4. Flow to the midpoint           approximate "where did this mid pixel
                                    come from" in A and in B
  5. Warp A and B to the midpoint   backward warping (cv2.remap)
  6. Confidence-weighted blend      trust whichever source is reliable;
                                    where neither is, fall back to a plain
                                    blend rather than a smeared guess

Commands:
  synth   make a synthetic 60fps test clip (panning camera, moving
          occluder, static HUD) so you can test with no game footage
  interp  interpolate between two images
  eval    take a 60fps frame folder, drop every other frame, rebuild the
          dropped frames, and score them against the real ones

Requires: python 3.9+, numpy, opencv-python  (pip install numpy opencv-python)
"""

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Core interpolator
# --------------------------------------------------------------------------

class Interpolator:
    def __init__(self, flow_scale=0.5, preset="medium", consistency_px=1.5,
                 debug=False):
        """
        flow_scale      resolution of motion estimation relative to the
                        image (0.5 = half res). Lower is faster.
        preset          DIS optical flow quality: ultrafast / fast / medium
        consistency_px  how far (in full-res pixels) forward+backward flow
                        may disagree before we call it unreliable
        """
        self.flow_scale = flow_scale
        self.consistency_px = consistency_px
        self.debug = debug
        presets = {
            "ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
            "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
            "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
        }
        self.dis = cv2.DISOpticalFlow_create(presets[preset])
        self.last_debug = {}

    # -- stage 1 + 2 --------------------------------------------------------
    def _flow(self, a_gray, b_gray):
        """Optical flow a->b at reduced res, returned at full res, in px."""
        h, w = a_gray.shape
        if self.flow_scale != 1.0:
            sw, sh = int(w * self.flow_scale), int(h * self.flow_scale)
            a_s = cv2.resize(a_gray, (sw, sh), interpolation=cv2.INTER_AREA)
            b_s = cv2.resize(b_gray, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            a_s, b_s = a_gray, b_gray
        f = self.dis.calc(a_s, b_s, None)
        if self.flow_scale != 1.0:
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
            f /= self.flow_scale
        return f

    @staticmethod
    def _warp(img, grid_x, grid_y, flow):
        """Backward warp: out(x) = img(x + flow(x))."""
        mx = (grid_x + flow[..., 0]).astype(np.float32)
        my = (grid_y + flow[..., 1]).astype(np.float32)
        return cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    # -- stage 3 -----------------------------------------------------------
    def _consistency(self, f_ab, f_ba, gx, gy):
        """1.0 where a->b->a returns to the start, falling to 0 otherwise."""
        back = self._warp(f_ba, gx, gy, f_ab)        # f_ba sampled at x+f_ab
        err = np.linalg.norm(f_ab + back, axis=2)     # should be ~0
        # scale tolerance with motion size: big motions are less precise
        mag = np.linalg.norm(f_ab, axis=2)
        tol = self.consistency_px + 0.05 * mag
        return np.clip(1.0 - (err / tol - 1.0), 0.0, 1.0).astype(np.float32)

    # -- full pipeline -----------------------------------------------------
    def interpolate(self, a, b, t=0.5):
        """Return the frame at time t (0=a, 1=b). a, b: HxWx3 uint8 BGR."""
        h, w = a.shape[:2]
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32),
                             np.arange(h, dtype=np.float32))
        ag = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        bg = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)

        f_ab = self._flow(ag, bg)
        f_ba = self._flow(bg, ag)

        c_a = self._consistency(f_ab, f_ba, gx, gy)
        c_b = self._consistency(f_ba, f_ab, gx, gy)

        # stage 4: flow from the time-t frame back to a and to b
        # (linear-motion approximation from Jiang et al., "Super SloMo")
        f_ta = -(1 - t) * t * f_ab + t * t * f_ba
        f_tb = (1 - t) * (1 - t) * f_ab - t * (1 - t) * f_ba

        # stage 5: warp both real frames to time t
        a_w = self._warp(a, gx, gy, f_ta).astype(np.float32)
        b_w = self._warp(b, gx, gy, f_tb).astype(np.float32)
        conf_a = self._warp(c_a, gx, gy, f_ta)
        conf_b = self._warp(c_b, gx, gy, f_tb)

        # stage 6: confidence-weighted blend, temporal-distance weighted
        wa = (1 - t) * conf_a + 1e-3
        wb = t * conf_b + 1e-3
        warped = (a_w * wa[..., None] + b_w * wb[..., None]) / \
                 (wa + wb)[..., None]

        # fallback where neither side is trustworthy: plain cross-fade
        # (soft is better than smeared)
        trust = np.clip(np.maximum(conf_a, conf_b), 0, 1)
        trust = cv2.GaussianBlur(trust, (0, 0), 2.0)[..., None]
        plain = (1 - t) * a.astype(np.float32) + t * b.astype(np.float32)
        out = trust * warped + (1 - trust) * plain

        if self.debug:
            self.last_debug = {
                "flow_ab": f_ab, "conf_a": conf_a, "conf_b": conf_b,
                "trust": trust[..., 0],
            }
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Metrics and visualisation
# --------------------------------------------------------------------------

def psnr(x, y):
    mse = np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(x, y):
    """Standard single-scale SSIM on luma (Wang et al. 2004)."""
    x = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float64)
    y = cv2.cvtColor(y, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda im: cv2.GaussianBlur(im, (11, 11), 1.5)
    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / \
        ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(m.mean())


def flow_to_color(flow):
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag * 8, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def error_map(x, y):
    e = np.abs(x.astype(np.int16) - y.astype(np.int16)).max(axis=2)
    e = np.clip(e * 4, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(e, cv2.COLORMAP_INFERNO)


# --------------------------------------------------------------------------
# Synthetic test clip
# --------------------------------------------------------------------------

def make_texture(h, w, seed):
    rng = np.random.default_rng(seed)
    tex = np.zeros((h, w, 3), np.float32)
    for octave in range(5):          # multi-scale noise = lots of detail
        s = 2 ** (octave + 2)
        n = rng.random((h // s + 2, w // s + 2, 3)).astype(np.float32)
        tex += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) / (octave + 1)
    tex = cv2.normalize(tex, None, 0, 200, cv2.NORM_MINMAX)
    for i in range(0, w, 64):        # strong edges, like level geometry
        cv2.line(tex, (i, 0), (i, h), (230, 230, 230), 2)
    for j in range(0, h, 64):
        cv2.line(tex, (0, j), (w, j), (40, 40, 40), 2)
    return tex.astype(np.uint8)


def cmd_synth(args):
    os.makedirs(args.out, exist_ok=True)
    w, h, n = args.width, args.height, args.frames
    pan = args.pan                     # px per 60fps frame
    bg = make_texture(h + 200, w + pan * n + 200, 1)
    fg = make_texture(180, 180, 2)
    yy, xx = np.mgrid[0:180, 0:180]
    disk = ((xx - 90) ** 2 + (yy - 90) ** 2) < 85 ** 2
    for i in range(n):
        # camera pans right with a gentle vertical bob
        ox = int(pan * i)
        oy = int(100 + 30 * np.sin(i / 12))
        frame = bg[oy:oy + h, ox:ox + w].copy()
        # foreground disk moves left, faster than the background
        cx = int(w * 0.85 - 2.2 * pan * i) % (w + 180) - 180
        cy = int(h * 0.45 + 60 * np.sin(i / 8))
        x0, y0 = max(cx, 0), max(cy, 0)
        x1, y1 = min(cx + 180, w), min(cy + 180, h)
        if x1 > x0 and y1 > y0:
            sub = disk[y0 - cy:y1 - cy, x0 - cx:x1 - cx]
            frame[y0:y1, x0:x1][sub] = fg[y0 - cy:y1 - cy, x0 - cx:x1 - cx][sub]
        # static HUD (the classic frame-gen problem area)
        cv2.rectangle(frame, (20, h - 70), (330, h - 20), (20, 20, 20), -1)
        cv2.putText(frame, f"HP 100   AMMO {30 - i // 10:02d}",
                    (34, h - 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(args.out, f"{i:05d}.png"), frame)
    print(f"wrote {n} frames to {args.out}  ({pan}px/frame at 60fps = "
          f"{2 * pan}px per 30fps step)")


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"could not read {path}")
    return img


def cmd_interp(args):
    a, b = load(args.a), load(args.b)
    ip = Interpolator(args.flow_scale, args.preset)
    t0 = time.perf_counter()
    out = ip.interpolate(a, b, args.t)
    print(f"done in {(time.perf_counter() - t0) * 1000:.0f} ms (CPU prototype)")
    cv2.imwrite(args.out, out)


def cmd_eval(args):
    # a folder of PNGs, or a folder of segment folders (from extract_frames.py)
    seg_dirs = sorted(d for d in glob.glob(os.path.join(args.frames, "*"))
                      if os.path.isdir(d)) or [args.frames]
    triplets = []        # (frame A, real middle frame, frame B, name)
    for sd in seg_dirs:
        files = sorted(glob.glob(os.path.join(sd, "*.png")))
        tag = os.path.basename(sd) if len(seg_dirs) > 1 else ""
        for i in range(0, len(files) - 2, 2):
            name = f"{tag}_{i + 1:05d}" if tag else f"{i + 1:05d}"
            triplets.append((files[i], files[i + 1], files[i + 2], name))
    if not triplets:
        sys.exit("need at least 3 consecutive PNG frames")
    os.makedirs(args.out, exist_ok=True)
    ip = Interpolator(args.flow_scale, args.preset, debug=True)

    rows = []
    times = []
    for k, (fa, fgt, fb, name) in enumerate(triplets):
        a, gt, b = load(fa), load(fgt), load(fb)
        t0 = time.perf_counter()
        ours = ip.interpolate(a, b)
        times.append(time.perf_counter() - t0)
        blend = ((a.astype(np.uint16) + b) // 2).astype(np.uint8)
        rows.append((psnr(a, gt), ssim(a, gt),          # no frame gen
                     psnr(blend, gt), ssim(blend, gt),  # naive blend
                     psnr(ours, gt), ssim(ours, gt)))   # ours
        if k % args.save_every == 0:
            d = ip.last_debug
            top = np.hstack([label(gt, "real (ground truth)"),
                             label(ours, "interpolated"),
                             label(blend, "naive 50/50 blend")])
            bot = np.hstack([label(error_map(ours, gt), "our error x4"),
                             label(flow_to_color(d["flow_ab"]), "motion A->B"),
                             label(cv2.cvtColor((d["trust"] * 255).astype(
                                 np.uint8), cv2.COLOR_GRAY2BGR),
                                 "confidence (white = trusted)")])
            sheet = np.vstack([top, bot])
            if sheet.shape[1] > 2400:
                s = 2400 / sheet.shape[1]
                sheet = cv2.resize(sheet, None, fx=s, fy=s,
                                   interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(args.out, f"compare_{name}.png"), sheet)

    r = np.array(rows)
    print(f"\nscored {len(rows)} generated frames against real frames\n")
    print(f"{'method':<22}{'PSNR (dB)':>10}{'SSIM':>8}")
    for name, j in (("repeat frame (no FG)", 0), ("naive 50/50 blend", 2),
                    ("this interpolator", 4)):
        print(f"{name:<22}{r[:, j].mean():>10.2f}{r[:, j + 1].mean():>8.4f}")
    worst = np.argsort(r[:, 4])[:3]
    print("\nworst frames: " + ", ".join(
        f"{triplets[j][3]} ({r[j, 4]:.1f} dB)" for j in worst))
    print(f"avg time: {np.mean(times) * 1000:.0f} ms/frame on CPU "
          f"(the GPU version will be ~100x faster)")
    print(f"comparison sheets in {args.out}/")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="make a synthetic 60fps test clip")
    s.add_argument("--out", default="test_clip")
    s.add_argument("--frames", type=int, default=60)
    s.add_argument("--width", type=int, default=960)
    s.add_argument("--height", type=int, default=540)
    s.add_argument("--pan", type=int, default=12, help="px per 60fps frame")

    for name in ("interp", "eval"):
        q = sub.add_parser(name)
        q.add_argument("--flow-scale", type=float, default=0.5)
        q.add_argument("--preset", default="medium",
                       choices=["ultrafast", "fast", "medium"])
        if name == "interp":
            q.add_argument("a")
            q.add_argument("b")
            q.add_argument("--t", type=float, default=0.5)
            q.add_argument("--out", default="interpolated.png")
        else:
            q.add_argument("frames", help="folder of 60fps PNG frames")
            q.add_argument("--out", default="results")
            q.add_argument("--save-every", type=int, default=5)

    args = p.parse_args()
    {"synth": cmd_synth, "interp": cmd_interp, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
