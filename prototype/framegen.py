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

Optional depth-aware mode (when a depth map is available for A and B):
  4b. Instead of guessing the midpoint motion, push every pixel of A (and
      of B) forward to where it will be at time t ("forward splatting").
      Where two pixels land on the same spot, the CLOSER one wins, like a
      GPU depth test. Spots that nothing lands on are areas that A cannot
      see at time t (they were hidden behind something), so we take them
      from B only, and vice versa. This is what removes the bright ring
      around moving objects.

Commands:
  synth   make a synthetic 60fps test clip (panning camera, moving
          occluder, static HUD) so you can test with no game footage.
          Also writes a depth map per frame into <clip>/depth/
  interp  interpolate between two images
  eval    take a 60fps frame folder, drop every other frame, rebuild the
          dropped frames, and score them against the real ones. If the
          clip has depth maps, scores both colour-only and depth-aware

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

    # -- stage 4b: depth-aware forward splatting ---------------------------
    @staticmethod
    def _splat(flow, depth, conf, t, gx, gy):
        """Push each source pixel to x + t*flow. Closest pixel wins.

        Returns, on the time-t grid: the flow of the winning source pixel,
        its depth, its confidence, and a mask of spots something landed on.
        """
        h, w = depth.shape
        tx = np.rint(gx + t * flow[..., 0]).astype(np.int64).ravel()
        ty = np.rint(gy + t * flow[..., 1]).astype(np.int64).ravel()
        inside = (tx >= 0) & (tx < w) & (ty >= 0) & (ty < h)
        src = np.flatnonzero(inside)
        dst = ty[src] * w + tx[src]
        # sort by destination, then by depth: the first entry for each
        # destination is the closest pixel (this is the "depth test")
        order = np.lexsort((depth.ravel()[src], dst))
        dst_sorted = dst[order]
        first = np.ones(len(order), bool)
        first[1:] = dst_sorted[1:] != dst_sorted[:-1]
        win_src, win_dst = src[order[first]], dst_sorted[first]

        f_out = np.zeros((h * w, 2), np.float32)
        z_out = np.full(h * w, np.inf, np.float32)
        c_out = np.zeros(h * w, np.float32)
        f_out[win_dst] = flow.reshape(-1, 2)[win_src]
        z_out[win_dst] = depth.ravel()[win_src]
        c_out[win_dst] = conf.ravel()[win_src]
        hit = np.zeros(h * w, bool)
        hit[win_dst] = True
        return (f_out.reshape(h, w, 2), z_out.reshape(h, w),
                c_out.reshape(h, w), hit.reshape(h, w))

    @staticmethod
    def _fill_holes(flow, z, hit, max_iter=64):
        """Fill spots nothing landed on, growing in from the FARTHEST
        neighbour. Holes are almost always background that was just
        uncovered, so background motion is the right guess there."""
        h, w = z.shape
        flow, z, known = flow.copy(), z.copy(), hit.copy()
        holes = np.flatnonzero(~known)
        offs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1),
                (1, -1), (1, 0), (1, 1)]
        zf, ff, kf = z.ravel(), flow.reshape(-1, 2), known.ravel()
        for _ in range(max_iter):
            if holes.size == 0:
                break
            hy, hx = np.divmod(holes, w)
            best_z = np.full(holes.size, -np.inf, np.float32)
            best_i = np.full(holes.size, -1, np.int64)
            for dy, dx in offs:
                ny, nx = hy + dy, hx + dx
                ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
                ni = np.where(ok, ny * w + nx, 0)
                ok &= kf[ni]
                better = ok & (zf[ni] > best_z)
                best_z[better] = zf[ni][better]
                best_i[better] = ni[better]
            got = best_i >= 0
            zf[holes[got]] = best_z[got]
            ff[holes[got]] = ff[best_i[got]]
            kf[holes[got]] = True
            holes = holes[~got]
        return flow, z

    def _towards_t(self, src, depth, flow, conf, t, gx, gy):
        """Warp one real frame to time t using depth-aware splatting.

        Returns the warped image and a per-pixel weight (0 = this frame
        can't see this spot at time t, 1 = fully trusted)."""
        f_s, z_s, c_s, hit = self._splat(flow, depth, conf, t, gx, gy)
        # single-pixel cracks appear where motion stretches the image;
        # those are not real holes, so close them before deciding
        # visibility
        visible = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_CLOSE,
                                   np.ones((3, 3), np.uint8))
        f_s, z_s = self._fill_holes(f_s, z_s, hit)
        c_s = cv2.dilate(c_s, np.ones((3, 3), np.uint8))
        back = -t * f_s                      # time-t pixel -> source pixel
        warped = self._warp(src, gx, gy, back).astype(np.float32)
        # depth check: did we sample the surface we expected? If the depth
        # we fetch differs a lot from the depth that won the splat, we
        # sampled across an object edge (blurry flow) -> distrust it
        z_fetch = self._warp(depth, gx, gy, back)
        z_err = np.abs(z_fetch - z_s) / (np.abs(z_s) + 1e-3)
        z_ok = np.clip(1.0 - (z_err - 0.05) / 0.10, 0.0, 1.0)
        weight = visible.astype(np.float32) * c_s * z_ok
        return warped, weight

    def _depth_guided_flow(self, ag, bg, da, db, f_col, gx, gy):
        """Improve colour-only motion using depth as a second opinion.

        Objects usually stand out far more clearly in the depth map than in
        colour (a car against a muddy hill can look alike, but its depth is
        totally different). So we also estimate motion on the depth maps,
        then for each pixel keep whichever of the two motion estimates
        lines up both colour AND depth better."""
        lo = min(float(da.min()), float(db.min()))
        hi = max(float(da.max()), float(db.max()))
        k = 255.0 / max(hi - lo, 1e-6)
        da8 = np.clip((da - lo) * k, 0, 255).astype(np.uint8)
        db8 = np.clip((db - lo) * k, 0, 255).astype(np.uint8)
        f_dep = self._flow(da8, db8)

        def cost(f):
            # how badly does B, moved back along f, match A? (colour + depth)
            c = np.abs(ag.astype(np.float32) -
                       self._warp(bg, gx, gy, f).astype(np.float32))
            d = np.abs(da8.astype(np.float32) -
                       self._warp(db8, gx, gy, f).astype(np.float32))
            # colour is noisy so we average it over a small window; depth
            # is clean, so we keep it sharp to respect object outlines
            return cv2.blur(c, (9, 9)) + 4.0 * cv2.blur(d, (3, 3))

        use_dep = cost(f_dep) < cost(f_col)
        # tidy the choice so it follows objects, not noise
        use_dep = cv2.medianBlur(use_dep.astype(np.uint8) * 255, 5) > 127
        return np.where(use_dep[..., None], f_dep, f_col).astype(np.float32)

    @staticmethod
    def _fill_from_same_depth(flow, depth, conf, bins=12, sigma=12.0):
        """Replace motion at unreliable pixels with the motion of nearby
        reliable pixels at a similar depth.

        Motion estimators smear an object's motion onto the background
        around it. Pixels that are about to be hidden can't be checked
        against the other frame at all. Both get fixed by borrowing motion
        from neighbours on the same surface, which depth tells us."""
        z = np.log(np.maximum(depth, 1e-4))
        lo, hi = float(z.min()), float(z.max())
        idx = np.clip(((z - lo) / max(hi - lo, 1e-6) * bins).astype(int),
                      0, bins - 1)
        rel = (conf > 0.5).astype(np.float32)
        out = flow.copy()
        bad = conf <= 0.5
        for k in range(bins):
            in_bin = idx == k
            todo = in_bin & bad
            if not todo.any():
                continue
            # neighbouring bins count too, so a sloped surface stays joined
            near = (np.abs(idx - k) <= 1).astype(np.float32) * rel
            wsum = cv2.GaussianBlur(near, (0, 0), sigma)
            fx = cv2.GaussianBlur(flow[..., 0] * near, (0, 0), sigma)
            fy = cv2.GaussianBlur(flow[..., 1] * near, (0, 0), sigma)
            ok = todo & (wsum > 1e-3)
            out[ok, 0] = fx[ok] / wsum[ok]
            out[ok, 1] = fy[ok] / wsum[ok]
        return out

    def _covered(self, d_src, d_dst, flow, gx, gy):
        """1 where the pixel is hidden by something closer in the other
        frame, 0 where it isn't."""
        z_there = self._warp(d_dst, gx, gy, flow)
        gap = (d_src - z_there) / (d_src + 1e-3)
        return np.clip((gap - 0.05) / 0.10, 0.0, 1.0).astype(np.float32)

    def _interpolate_depth(self, a, b, da, db, f_ab, f_ba, c_a, c_b, t,
                           gx, gy):
        a_w, w_a = self._towards_t(a, da, f_ab, c_a, t, gx, gy)
        b_w, w_b = self._towards_t(b, db, f_ba, c_b, 1 - t, gx, gy)
        # soften the seams between "from A" and "from B" regions
        w_a = cv2.GaussianBlur(w_a, (0, 0), 1.0)
        w_b = cv2.GaussianBlur(w_b, (0, 0), 1.0)
        wa = (1 - t) * w_a + 1e-3
        wb = t * w_b + 1e-3
        warped = (a_w * wa[..., None] + b_w * wb[..., None]) / \
                 (wa + wb)[..., None]
        trust = np.clip(np.maximum(w_a, w_b), 0, 1)
        trust = cv2.GaussianBlur(trust, (0, 0), 2.0)[..., None]
        plain = (1 - t) * a.astype(np.float32) + t * b.astype(np.float32)
        return trust * warped + (1 - trust) * plain, trust[..., 0]

    # -- full pipeline -----------------------------------------------------
    def interpolate(self, a, b, t=0.5, depth_a=None, depth_b=None):
        """Return the frame at time t (0=a, 1=b). a, b: HxWx3 uint8 BGR.

        depth_a, depth_b: optional HxW float depth maps for a and b
        (smaller = closer to the camera). Without them we use the
        colour-only path."""
        h, w = a.shape[:2]
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32),
                             np.arange(h, dtype=np.float32))
        ag = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        bg = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)

        f_ab = self._flow(ag, bg)
        f_ba = self._flow(bg, ag)

        if depth_a is not None and depth_b is not None:
            da = depth_a.astype(np.float32)
            db = depth_b.astype(np.float32)
            f_ab = self._depth_guided_flow(ag, bg, da, db, f_ab, gx, gy)
            f_ba = self._depth_guided_flow(bg, ag, db, da, f_ba, gx, gy)
            c_a = self._consistency(f_ab, f_ba, gx, gy)
            c_b = self._consistency(f_ba, f_ab, gx, gy)
            f_ab = self._fill_from_same_depth(f_ab, da, c_a)
            f_ba = self._fill_from_same_depth(f_ba, db, c_b)
            c_a = self._consistency(f_ab, f_ba, gx, gy)
            c_b = self._consistency(f_ba, f_ab, gx, gy)
            # Forward and backward motion also disagree for pixels that get
            # covered up (e.g. background the car is about to drive over).
            # That isn't a bad match, and depth can tell the two apart:
            # if the spot we move to is clearly CLOSER in the other frame,
            # something moved in front of us. The depth test in the
            # splatting step handles those pixels, so keep trusting them.
            c_a = np.maximum(c_a, self._covered(da, db, f_ab, gx, gy))
            c_b = np.maximum(c_b, self._covered(db, da, f_ba, gx, gy))
            out, trust = self._interpolate_depth(
                a, b, da, db, f_ab, f_ba, c_a, c_b, t, gx, gy)
            if self.debug:
                self.last_debug = {"flow_ab": f_ab, "trust": trust}
            return np.clip(out + 0.5, 0, 255).astype(np.uint8)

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


def shake_tolerant_psnr(x, ref, max_shift=6.0, margin=6):
    """PSNR after first lining up the whole frame with the real one.

    On rough ground the game camera bounces, so it does not move evenly
    between two frames: the real middle frame can sit a pixel or two away
    from the exact halfway point. No interpolator can know that from the
    two outer frames, and the viewer can't see it either, yet plain PSNR
    punishes it heavily on detailed scenes. So we find the small
    whole-frame offset that lines x up with ref (using the top half,
    which is scenery rather than the car and HUD), apply it, and score
    what's left: the errors you'd actually notice."""
    xg = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rg = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = xg.shape
    (dx, dy), _ = cv2.phaseCorrelate(xg[:h // 2], rg[:h // 2])
    dx, dy = np.clip([dx, dy], -max_shift, max_shift)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    xs = cv2.warpAffine(x, m, (w, h), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    return psnr(xs[margin:-margin, margin:-margin],
                ref[margin:-margin, margin:-margin])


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


DEPTH_DIR = "depth"     # depth maps live in <clip>/depth/<same name>.png


def save_depth(path, depth):
    """Save depth (0 = at the camera, 1 = far away) as a 16-bit PNG."""
    cv2.imwrite(path, np.clip(depth * 65535 + 0.5, 0, 65535).astype(np.uint16))


def load_depth(path):
    """Load a depth map saved by save_depth, or None if it doesn't exist."""
    if not os.path.exists(path):
        return None
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if d is None:
        return None
    if d.ndim == 3:
        d = d[..., 0]
    scale = 65535.0 if d.dtype == np.uint16 else 255.0
    return d.astype(np.float32) / scale


def cmd_synth(args):
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, DEPTH_DIR), exist_ok=True)
    w, h, n = args.width, args.height, args.frames
    pan = args.pan                     # px per 60fps frame
    bg = make_texture(h + 200, w + pan * n + 200, 1)
    # background depth: far away, gently sloping (like terrain)
    bh, bw = bg.shape[:2]
    by, bx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    bg_depth = 0.75 + 0.15 * (by / bh) + 0.05 * np.sin(bx / 150)
    fg = make_texture(180, 180, 2)
    yy, xx = np.mgrid[0:180, 0:180]
    disk = ((xx - 90) ** 2 + (yy - 90) ** 2) < 85 ** 2
    # the disc is much closer to the camera, slightly domed
    fg_depth = (0.25 + 0.05 * ((xx - 90) ** 2 + (yy - 90) ** 2) / 85 ** 2
                ).astype(np.float32)
    for i in range(n):
        # camera pans right with a gentle vertical bob
        ox = int(pan * i)
        oy = int(100 + 30 * np.sin(i / 12))
        frame = bg[oy:oy + h, ox:ox + w].copy()
        depth = bg_depth[oy:oy + h, ox:ox + w].copy()
        # foreground disk moves left, faster than the background
        cx = int(w * 0.85 - 2.2 * pan * i) % (w + 180) - 180
        cy = int(h * 0.45 + 60 * np.sin(i / 8))
        x0, y0 = max(cx, 0), max(cy, 0)
        x1, y1 = min(cx + 180, w), min(cy + 180, h)
        if x1 > x0 and y1 > y0:
            sub = disk[y0 - cy:y1 - cy, x0 - cx:x1 - cx]
            frame[y0:y1, x0:x1][sub] = fg[y0 - cy:y1 - cy, x0 - cx:x1 - cx][sub]
            depth[y0:y1, x0:x1][sub] = fg_depth[y0 - cy:y1 - cy,
                                                x0 - cx:x1 - cx][sub]
        # (the HUD is drawn without depth, as in most games, so it is not
        # in the depth map)
        # static HUD (the classic frame-gen problem area)
        cv2.rectangle(frame, (20, h - 70), (330, h - 20), (20, 20, 20), -1)
        cv2.putText(frame, f"HP 100   AMMO {30 - i // 10:02d}",
                    (34, h - 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(args.out, f"{i:05d}.png"), frame)
        save_depth(os.path.join(args.out, DEPTH_DIR, f"{i:05d}.png"), depth)
    print(f"wrote {n} frames (+ depth maps) to {args.out}  ({pan}px/frame "
          f"at 60fps = {2 * pan}px per 30fps step)")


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
    da = db = None
    if args.depth_a or args.depth_b:
        if not (args.depth_a and args.depth_b):
            sys.exit("give both --depth-a and --depth-b, or neither")
        da, db = load_depth(args.depth_a), load_depth(args.depth_b)
        if da is None or db is None:
            sys.exit("could not read the depth maps")
    ip = Interpolator(args.flow_scale, args.preset)
    t0 = time.perf_counter()
    out = ip.interpolate(a, b, args.t, depth_a=da, depth_b=db)
    print(f"done in {(time.perf_counter() - t0) * 1000:.0f} ms (CPU prototype)")
    cv2.imwrite(args.out, out)


def edge_mask(depth, radius=24):
    """Pixels near a depth edge (an object outline). This is where
    occlusion errors live, so we score it separately."""
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    edges = (np.hypot(gx, gy) > 0.2).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(edges, k).astype(bool)


def psnr_masked(x, y, mask):
    if not mask.any():
        return np.nan
    d = x.astype(np.float64)[mask] - y.astype(np.float64)[mask]
    mse = np.mean(d ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def cmd_eval(args):
    # a folder of PNGs, or a folder of segment folders (from extract_frames.py)
    seg_dirs = sorted(d for d in glob.glob(os.path.join(args.frames, "*"))
                      if os.path.isdir(d)
                      and os.path.basename(d) != DEPTH_DIR) or [args.frames]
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

    def depth_for(path):
        if args.no_depth:
            return None
        d, f = os.path.split(path)
        return load_depth(os.path.join(d, DEPTH_DIR, f))

    rows = []            # per frame: PSNR/SSIM for each method, edge PSNR
    times_c, times_d = [], []
    have_depth = False
    nan = float("nan")
    for k, (fa, fgt, fb, name) in enumerate(triplets):
        a, gt, b = load(fa), load(fgt), load(fb)
        da, dgt, db = depth_for(fa), depth_for(fgt), depth_for(fb)
        blend = ((a.astype(np.uint16) + b) // 2).astype(np.uint8)

        t0 = time.perf_counter()
        col = ip.interpolate(a, b)
        times_c.append(time.perf_counter() - t0)
        dbg_c = ip.last_debug
        row = [psnr(a, gt), ssim(a, gt), psnr(blend, gt), ssim(blend, gt),
               psnr(col, gt), ssim(col, gt), nan, nan, nan, nan,
               shake_tolerant_psnr(a, gt), shake_tolerant_psnr(blend, gt),
               shake_tolerant_psnr(col, gt), nan]
        dep, dbg_d = None, None
        if da is not None and db is not None:
            have_depth = True
            t0 = time.perf_counter()
            dep = ip.interpolate(a, b, depth_a=da, depth_b=db)
            times_d.append(time.perf_counter() - t0)
            dbg_d = ip.last_debug
            row[6:8] = [psnr(dep, gt), ssim(dep, gt)]
            row[13] = shake_tolerant_psnr(dep, gt)
            if dgt is not None:
                m = edge_mask(dgt)
                row[8:10] = [psnr_masked(col, gt, m), psnr_masked(dep, gt, m)]
        rows.append(row)

        if k % args.save_every == 0:
            best, dbg = (dep, dbg_d) if dep is not None else (col, dbg_c)
            conf = cv2.cvtColor((dbg["trust"] * 255).astype(np.uint8),
                                cv2.COLOR_GRAY2BGR)
            if dep is not None:
                top = np.hstack([label(gt, "real (ground truth)"),
                                 label(dep, "interpolated, with depth"),
                                 label(col, "interpolated, colour only")])
                bot = np.hstack([label(error_map(dep, gt),
                                       "error x4, with depth"),
                                 label(error_map(col, gt),
                                       "error x4, colour only"),
                                 label(conf, "confidence (white = trusted)")])
            else:
                top = np.hstack([label(gt, "real (ground truth)"),
                                 label(col, "interpolated"),
                                 label(blend, "naive 50/50 blend")])
                bot = np.hstack([label(error_map(col, gt), "our error x4"),
                                 label(flow_to_color(dbg["flow_ab"]),
                                       "motion A->B"),
                                 label(conf, "confidence (white = trusted)")])
            sheet = np.vstack([top, bot])
            if sheet.shape[1] > 2400:
                s = 2400 / sheet.shape[1]
                sheet = cv2.resize(sheet, None, fx=s, fy=s,
                                   interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(args.out, f"compare_{name}.png"), sheet)

    r = np.array(rows, dtype=np.float64)
    print(f"\nscored {len(rows)} generated frames against real frames\n")
    print(f"{'method':<28}{'PSNR (dB)':>10}{'SSIM':>8}{'shake-tol. PSNR':>17}")
    methods = [("repeat frame (no FG)", 0, 10), ("naive 50/50 blend", 2, 11),
               ("interpolator, colour only", 4, 12)]
    if have_depth:
        methods.append(("interpolator, with depth", 6, 13))
    for name, j, k in methods:
        print(f"{name:<28}{np.nanmean(r[:, j]):>10.2f}"
              f"{np.nanmean(r[:, j + 1]):>8.4f}{np.nanmean(r[:, k]):>17.2f}")
    print("(shake-tolerant PSNR first lines up the whole frame, so uneven "
          "camera bounce between frames isn't counted as an error)")
    if have_depth and not np.all(np.isnan(r[:, 8])):
        print("\naround object edges only (where occlusion happens):")
        print(f"  colour only  {np.nanmean(r[:, 8]):.2f} dB")
        print(f"  with depth   {np.nanmean(r[:, 9]):.2f} dB")
    col = 6 if have_depth else 4
    worst = np.argsort(np.nan_to_num(r[:, col], nan=99))[:3]
    print("\nworst frames: " + ", ".join(
        f"{triplets[j][3]} ({r[j, col]:.1f} dB)" for j in worst))
    print(f"avg time: {np.mean(times_c) * 1000:.0f} ms/frame colour only" +
          (f", {np.mean(times_d) * 1000:.0f} ms/frame with depth"
           if times_d else "") +
          " on CPU (the GPU version will be ~100x faster)")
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
            q.add_argument("--depth-a", help="depth map for a (optional)")
            q.add_argument("--depth-b", help="depth map for b (optional)")
        else:
            q.add_argument("frames", help="folder of 60fps PNG frames")
            q.add_argument("--out", default="results")
            q.add_argument("--save-every", type=int, default=5)
            q.add_argument("--no-depth", action="store_true",
                           help="ignore depth maps even if the clip has them")

    args = p.parse_args()
    {"synth": cmd_synth, "interp": cmd_interp, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
