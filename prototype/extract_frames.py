#!/usr/bin/env python3
"""
extract_frames.py - turn a gameplay recording into clean test frames.

When the emulator can't hold 60fps, an OBS recording at 60fps contains
REPEATED frames (OBS captured the same game frame twice). It may also
occasionally MISS a game frame. This script:

  1. reads the video (OpenCV's built-in decoder, no ffmpeg needed)
  2. drops repeated frames (pixel difference to the previous kept frame
     below a threshold - compression means repeats aren't bit-identical)
  3. flags suspected gaps (a missed frame shows up as roughly double the
     usual motion, measured with optical flow) and splits the clip there,
     so every output folder is
     a run of truly consecutive game frames
  4. writes seg_000/, seg_001/, ... each full of numbered PNGs

framegen.py eval accepts the parent folder and scores every segment.

Usage:
  python extract_frames.py capture.mkv --out mspr_clip
  python extract_frames.py capture.mkv --out mspr_clip --start 30 --seconds 20
  python extract_frames.py capture.mkv --out mspr_clip --scale 0.5
"""

import argparse
import os
import sys

import cv2
import numpy as np


_DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)


def small(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180),
                      interpolation=cv2.INTER_AREA)


def compare(sa, sb):
    """Return (pixel difference, typical motion in px) between two frames.

    Pixel difference finds repeats; motion finds gaps. (On detailed scenes
    pixel difference saturates, so a missed frame barely changes it, while
    the motion doubles.)
    """
    d = float(np.abs(sa.astype(np.int16) - sb.astype(np.int16)).mean())
    flow = _DIS.calc(sa, sb, None)
    m = float(np.median(np.linalg.norm(flow, axis=2)))
    return d, m


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=float, default=0, help="start time (s)")
    p.add_argument("--seconds", type=float, default=0,
                   help="how much to read (0 = all)")
    p.add_argument("--scale", type=float, default=1.0,
                   help="resize frames, e.g. 0.5 for faster experiments")
    p.add_argument("--dup-threshold", type=float, default=1.5,
                   help="mean abs difference below which a frame is a repeat")
    p.add_argument("--gap-factor", type=float, default=1.8,
                   help="motion this many times the recent median = gap")
    p.add_argument("--min-motion", type=float, default=1.0,
                   help="only look for gaps when typical motion exceeds this "
                        "(px at 320x180); slow scenes are too noisy to judge")
    p.add_argument("--min-segment", type=int, default=5,
                   help="discard runs shorter than this many frames")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    if args.start:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    limit = int(args.seconds * fps) if args.seconds else None

    os.makedirs(args.out, exist_ok=True)
    segments, current = [], []
    prev = None
    recent = []                 # recent motion values, for gap detection
    prev_small = None
    read = dups = gaps = 0

    def close_segment():
        nonlocal current
        if len(current) >= args.min_segment:
            segments.append(current)
        current = []

    while True:
        ok, frame = cap.read()
        if not ok or (limit is not None and read >= limit):
            break
        read += 1
        if args.scale != 1.0:
            frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale,
                               interpolation=cv2.INTER_AREA)
        sm = small(frame)
        if prev is None:
            current.append(frame)
            prev, prev_small = frame, sm
            continue
        d, m = compare(prev_small, sm)
        if d < args.dup_threshold:
            dups += 1
            continue
        if len(recent) >= 5:
            typical = float(np.median(recent[-15:]))
            if typical > args.min_motion and m > args.gap_factor * typical:
                gaps += 1
                close_segment()
                recent.clear()
        recent.append(m)
        current.append(frame)
        prev, prev_small = frame, sm
    close_segment()

    total = 0
    for s, frames in enumerate(segments):
        d = os.path.join(args.out, f"seg_{s:03d}")
        os.makedirs(d, exist_ok=True)
        for i, f in enumerate(frames):
            cv2.imwrite(os.path.join(d, f"{i:05d}.png"), f)
        total += len(frames)

    print(f"read {read} video frames at {fps:.0f}fps")
    print(f"dropped {dups} repeats, found {gaps} suspected gaps")
    print(f"wrote {total} unique game frames in {len(segments)} segment(s) "
          f"to {args.out}/")
    if read:
        print(f"effective game frame rate ~{fps * (read - dups) / read:.0f}fps "
              f"(the rest were repeats)")


if __name__ == "__main__":
    main()
