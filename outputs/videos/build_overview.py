#!/usr/bin/env python3
"""Stitch whole-terrain overview clips into one long video with minimal text.

Each clip is recorded with ``play.py --fixed_cam`` (fixed elevated third-person
camera framing the whole terrain patch). The only text on screen is the terrain
name, bottom-left. No intro, no outro, no checkpoint/policy text.

    python3 outputs/videos/build_overview.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import cv2
import imageio_ffmpeg

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
ORDER = [
    "rough", "boxes", "obstacles", "consecutive", "pallets",
    "stair_down", "stair_up", "stones", "beam", "climb_down", "climb_up", "gap",
]


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def probe(path: str) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(round(cap.get(cv2.CAP_PROP_FPS) or 50))
    cap.release()
    return w, h, n / fps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=os.path.join(ROOT, "outputs", "videos", "clips_overview"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "videos", "ame2_multiterrain_overview.mp4"))
    args = ap.parse_args()

    clips = [(t, os.path.join(args.clips, f"{t}.mp4")) for t in ORDER
             if os.path.exists(os.path.join(args.clips, f"{t}.mp4"))]
    if not clips:
        raise SystemExit(f"no clips in {args.clips}")

    w, h, _ = probe(clips[0][1])
    fps = 50
    tmp = tempfile.mkdtemp(prefix="ame2_overview_")
    norm = []
    for i, (t, src) in enumerate(clips):
        label = os.path.join(tmp, f"l{i}.txt")
        with open(label, "w", encoding="utf-8") as f:
            f.write(t)
        dst = os.path.join(tmp, f"n{i}.mp4")
        vf = ",".join([
            f"drawtext=fontfile={FONT}:textfile={label}:fontcolor=white:fontsize=30:"
            f"box=1:boxcolor=black@0.35:boxborderw=12:x=36:y=h-64",
            f"fps={fps}", "format=yuv420p",
        ])
        run([FFMPEG, "-y", "-i", src, "-vf", vf, "-an", "-c:v", "libx264",
             "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(fps), dst])
        norm.append(dst)
        print(f"[overview] {t}")

    total = sum(probe(p)[2] for p in norm)
    stream = "".join(f"[{i}:v]" for i in range(len(norm)))
    chain = (
        f"{stream}concat=n={len(norm)}:v=1:a=0[vc];"
        f"[vc]fade=t=in:st=0:d=0.6,fade=t=out:st={max(total - 0.7, 0)}:d=0.7[v]"
    )
    cmd = [FFMPEG, "-y"]
    for p in norm:
        cmd += ["-i", p]
    cmd += ["-filter_complex", chain, "-map", "[v]", "-an", "-c:v", "libx264",
            "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(fps), args.out]
    run(cmd)
    print(f"[overview] wrote {args.out}  ({total}s, {len(norm)} terrains, {w}x{h})")


if __name__ == "__main__":
    main()
