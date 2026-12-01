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
  python extract_frames.py lap1.mkv --out mspr_mud --start 1:10 --end 1:25
  python extract_frames.py capture.mkv --out mspr_clip --start 30 --seconds 20
  python extract_frames.py capture.mkv --out mspr_clip --scale 0.5

Times can be seconds (70) or minutes:seconds (1:10), as shown in your video
player. With a full lap recorded, use --start/--end to pull out one section
(the mud, the water, a crash...) so each can be scored on its own.
"""

import argparse
import os
import shutil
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


def timestamp(text):
    """'95', '1:35' or '0:01:35' -> seconds."""
    try:
        secs = 0.0
        for part in text.split(":"):
            secs = secs * 60 + float(part)
        return secs
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"not a time: {text!r} (use seconds like 95, or 1:35)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=timestamp, default=0,
                   help="start time, e.g. 70 or 1:10")
    p.add_argument("--end", type=timestamp, default=0,
                   help="end time, e.g. 1:25 (default: end of video)")
    p.add_argument("--seconds", type=float, default=0,
                   help="how much to read (0 = all); --end is usually easier")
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
    if args.end and args.end <= args.start:
        sys.exit("--end must be after --start")
    span = (args.end - args.start) if args.end else args.seconds
    limit = int(round(span * fps)) if span else None

    os.makedirs(args.out, exist_ok=True)
    # Frames are written to disk as we go, so a full lap doesn't have to
    # fit in memory. A run that turns out too short is deleted again.
    n_segments = 0
    seg_dir, seg_len = None, 0
    total = 0
    prev_small = None
    recent = []                 # recent motion values, for gap detection
    read = dups = gaps = 0

    def keep(frame):
        nonlocal seg_dir, seg_len
        if seg_dir is None:
            seg_dir = os.path.join(args.out, f"seg_{n_segments:03d}")
            if os.path.isdir(seg_dir):
                shutil.rmtree(seg_dir)
            os.makedirs(seg_dir)
        cv2.imwrite(os.path.join(seg_dir, f"{seg_len:05d}.png"), frame)
        seg_len += 1

    def close_segment():
        nonlocal seg_dir, seg_len, n_segments, total
        if seg_dir is not None:
            if seg_len >= args.min_segment:
                n_segments += 1
                total += seg_len
            else:
                shutil.rmtree(seg_dir)
        seg_dir, seg_len = None, 0

    while True:
        if limit is not None and read >= limit:
            break
        ok, frame = cap.read()
        if not ok:
            break
        read += 1
        if args.scale != 1.0:
            frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale,
                               interpolation=cv2.INTER_AREA)
        sm = small(frame)
        if prev_small is None:
            keep(frame)
            prev_small = sm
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
        keep(frame)
        prev_small = sm
    close_segment()

    print(f"read {read} video frames at {fps:.0f}fps")
    print(f"dropped {dups} repeats, found {gaps} suspected gaps")
    print(f"wrote {total} unique game frames in {n_segments} segment(s) "
          f"to {args.out}/")
    if read:
        print(f"effective game frame rate ~{fps * (read - dups) / read:.0f}fps "
              f"(the rest were repeats)")


if __name__ == "__main__":
    main()
