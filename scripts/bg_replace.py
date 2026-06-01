#!/usr/bin/env python3
"""
Background Replacement Script
==============================
Replaces the static CoppeliaSim room background in every sim image with
frames from a real-robot video, while keeping the gripper/arm foreground
intact.  The result is a dataset that looks like the gripper is operating
in a real environment — much closer to real deployment conditions.

No ROS or CoppeliaSim required.  Run this as a plain Python script.

How it works
────────────
1.  Estimate background — compute the per-pixel median over ALL sim images.
    Because the gripper moves between frames, the median converges to the
    static room/floor background with the gripper "erased".

2.  Build a foreground mask per frame — pixels that differ from the median
    background by more than `fg_threshold` are considered foreground
    (gripper / arm).  The mask is cleaned with morphological ops and an
    optional Gaussian blur for a soft edge.

3.  Composite — replace background pixels with the corresponding frame from
    the real video.  Video is looped / repeated as needed.

4.  Save — output images go to `<output_dir>/images/` and the original
    labels.csv is copied unchanged (aperture labels are still valid).

Usage
──────
    python3 bg_replace.py \
        --sim-dir data/sim \
        --video /path/to/real_robot.mp4 \
        --output data/sim_bg \
        [--threshold 25] \
        [--blend-feather 3] \
        [--scale 1.0] \
        [--start-frame 0]

Arguments
─────────
  --sim-dir       Path to the original sim dataset folder
                  (must contain images/ and labels.csv)
  --video         Path to the real-robot video file (.mp4 / .avi / …)
  --output        Destination folder for the new dataset
  --threshold     Pixel difference threshold for fg/bg separation  [default 25]
  --blend-feather Radius of Gaussian blur applied to mask edges     [default 3]
  --scale         Resize output images (e.g. 0.5 = half size)      [default 1.0]
  --start-frame   First video frame index to use                    [default 0]
  --debug-mask    If set, also saves the raw foreground mask images  [flag]
"""

import argparse
import os
import shutil
import sys

import cv2
import numpy as np
from tqdm import tqdm   # pip install tqdm  (optional but nice)


# Helpers

def _load_image_list(sim_dir: str) -> list[str]:
    """Return sorted list of absolute image paths from <sim_dir>/images/."""
    img_dir = os.path.join(sim_dir, 'images')
    if not os.path.isdir(img_dir):
        sys.exit(f'[ERROR] images/ folder not found inside: {sim_dir}')
    fnames = sorted(
        f for f in os.listdir(img_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    )
    if not fnames:
        sys.exit(f'[ERROR] No images found in {img_dir}')
    return [os.path.join(img_dir, f) for f in fnames]


def _compute_median_background(image_paths: list[str],
                                max_samples: int = 300) -> np.ndarray:
    """
    Compute per-pixel median across a sample of frames.
    Uses at most `max_samples` images (evenly spaced) to keep memory bounded.
    Returns uint8 BGR array.
    """
    print(f'Computing background median from up to {max_samples} frames …')
    step = max(1, len(image_paths) // max_samples)
    sampled = image_paths[::step]

    first = cv2.imread(sampled[0])
    if first is None:
        sys.exit(f'[ERROR] Cannot read image: {sampled[0]}')
    h, w = first.shape[:2]

    # Accumulate as float32 stack to avoid RAM explosion
    stack = np.zeros((len(sampled), h, w, 3), dtype=np.uint8)
    for i, path in enumerate(tqdm(sampled, desc='Loading sample frames')):
        img = cv2.imread(path)
        if img is None:
            print(f'  [WARN] Skipping unreadable frame: {path}')
            stack[i] = stack[max(0, i - 1)]   # repeat previous
            continue
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        stack[i] = img

    median_bg = np.median(stack, axis=0).astype(np.uint8)
    print(f'Background estimation done.  Image size: {w}×{h}')
    return median_bg


def _build_foreground_mask(frame: np.ndarray,
                            background: np.ndarray,
                            threshold: int,
                            feather: int) -> np.ndarray:

    diff  = cv2.absdiff(frame, background).astype(np.float32)
    score = diff.sum(axis=2)   # per-pixel L1 distance

    binary = (score > threshold).astype(np.uint8) * 255

    # Fill holes (e.g. shiny reflective surface patches that match bg)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_DILATE, kernel, iterations=1)

    # Soft edge
    if feather > 0:
        k = feather * 2 + 1 # must be odd
        binary_f = binary.astype(np.float32) / 255.0
        mask = cv2.GaussianBlur(binary_f, (k * 4 + 1, k * 4 + 1), feather)
        mask = np.clip(mask, 0.0, 1.0)
    else:
        mask = binary.astype(np.float32) / 255.0

    return mask  # shape (H, W), float32


def _composite(foreground_frame: np.ndarray,
               background_frame: np.ndarray,
               mask: np.ndarray) -> np.ndarray:
    """
    Alpha-blend foreground_frame over background_frame using mask.
    mask: float32 (H, W) in [0, 1],  1 = keep foreground pixel.
    """
    # Resize bg to match fg if needed
    h, w = foreground_frame.shape[:2]
    if background_frame.shape[:2] != (h, w):
        background_frame = cv2.resize(background_frame, (w, h))

    m = mask[:, :, np.newaxis] # (H, W, 1)
    fg = foreground_frame.astype(np.float32)
    bg = background_frame.astype(np.float32)
    blended = fg * m + bg * (1.0 - m)
    return blended.astype(np.uint8)


class VideoSource:
    """Wraps a video file; loops automatically when exhausted."""

    def __init__(self, path: str, start_frame: int = 0):
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            sys.exit(f'[ERROR] Cannot open video: {path}')
        self._total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._path  = path
        if start_frame > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        print(f'Video: {path}  ({self._total} frames)')

    def read(self) -> np.ndarray:
        ret, frame = self._cap.read()
        if not ret:
            # Loop: rewind
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._cap.read()
        return frame

    def release(self):
        self._cap.release()


# Main

def main():
    parser = argparse.ArgumentParser(
        description='Replace CoppeliaSim background with real robot video.')
    parser.add_argument('--sim-dir', required=True,
                        help='Path to data/sim (contains images/ and labels.csv)')
    parser.add_argument('--video', required=True,
                        help='Path to real-robot video file')
    parser.add_argument('--output', required=True,
                        help='Output dataset directory')
    parser.add_argument('--threshold', type=int, default=25,
                        help='Foreground pixel-difference threshold (default 25)')
    parser.add_argument('--blend-feather', type=int, default=3,
                        help='Gaussian blur radius for mask edges (default 3)')
    parser.add_argument('--scale', type=float, default=1.0,
                        help='Output image scale factor (default 1.0)')
    parser.add_argument('--start-frame', type=int, default=0,
                        help='First video frame to use (default 0)')
    parser.add_argument('--debug-mask', action='store_true',
                        help='Also save foreground mask images for inspection')
    args = parser.parse_args()

    # Validate inputs
    labels_src = os.path.join(args.sim_dir, 'labels.csv')
    if not os.path.isfile(labels_src):
        sys.exit(f'[ERROR] labels.csv not found in {args.sim_dir}')

    image_paths = _load_image_list(args.sim_dir)
    n = len(image_paths)
    print(f'Found {n} sim images.')

    # Prepare output directories
    out_img_dir  = os.path.join(args.output, 'images')
    out_mask_dir = os.path.join(args.output, 'masks')
    os.makedirs(out_img_dir, exist_ok=True)
    if args.debug_mask:
        os.makedirs(out_mask_dir, exist_ok=True)

    # Copy labels unchanged (labels are aperture values — still valid)
    shutil.copy2(labels_src, os.path.join(args.output, 'labels.csv'))
    print(f'Copied labels.csv → {args.output}')

    # Estimate background
    median_bg = _compute_median_background(image_paths)

    # Open video source
    video = VideoSource(args.video, start_frame=args.start_frame)

    # Process each image
    print(f'\nProcessing {n} images …')
    scale = args.scale

    for path in tqdm(image_paths, desc='Compositing'):
        fname = os.path.basename(path)

        # Load sim frame
        sim_frame = cv2.imread(path)
        if sim_frame is None:
            print(f'[WARN] Cannot read {fname}, skipping')
            video.read() # advance video anyway to stay in sync
            continue

        # Resize if needed
        if scale != 1.0:
            h, w = sim_frame.shape[:2]
            sim_frame = cv2.resize(sim_frame, (int(w * scale), int(h * scale)))

        # Resize median bg to match (in case scale changed)
        h, w = sim_frame.shape[:2]
        bg_resized = cv2.resize(median_bg, (w, h))

        # Build foreground mask
        mask = _build_foreground_mask(
            sim_frame, bg_resized,
            threshold=args.threshold,
            feather=args.blend_feather)

        # Get next video frame
        video_frame = video.read()

        # Composite
        result = _composite(sim_frame, video_frame, mask)

        # Save
        out_path = os.path.join(out_img_dir, fname)
        cv2.imwrite(out_path, result, [cv2.IMWRITE_JPEG_QUALITY, 95])

        if args.debug_mask:
            mask_vis = (mask * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(out_mask_dir, fname), mask_vis)

    video.release()

    print(f'\n{n} images saved to: {out_img_dir}')
    print(f'Labels:  {args.output}/labels.csv')
    if args.debug_mask:
        print(f'Masks:   {out_mask_dir}')


if __name__ == '__main__':
    try:
        from tqdm import tqdm
    except ImportError:
        class tqdm: 
            def __init__(self, iterable=None, **_kw):
                self._it = iterable
            def __iter__(self):
                return iter(self._it)

    main()
