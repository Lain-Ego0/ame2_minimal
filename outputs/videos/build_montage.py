#!/usr/bin/env python3
"""Stitch the per-terrain play clips into one long multi-terrain video.

Reads ``outputs/videos/clips/status.tsv`` (written by ``record_terrains.sh``),
labels every clip with its terrain/difficulty/outcome, and joins the successful
ones with cross-fades between an intro and an outro card.

    python3 outputs/videos/build_montage.py [--all] [--out FILE]

``--all`` also includes clips where the robot fell / missed the goal (labelled
with a red cross) instead of dropping them.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import tempfile

import cv2
import imageio_ffmpeg

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLIPS_DEFAULT = os.path.join(ROOT, "outputs", "videos", "clips")
CLIPS = CLIPS_DEFAULT
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

W, H, FPS = 1280, 720, 50
FADE = 0.5
ORDER = [
    "rough", "boxes", "obstacles", "consecutive", "pallets",
    "stair_down", "stair_up", "stones", "beam", "climb_down", "climb_up", "gap",
]
CN = {
    "rough": "崎岖地面", "boxes": "箱体", "obstacles": "障碍物",
    "consecutive": "连续台阶", "pallets": "托盘台阶", "stair_down": "下楼梯",
    "stair_up": "上楼梯", "stones": "石柱", "beam": "独木桥",
    "climb_down": "下坡", "climb_up": "上坡", "gap": "沟壑",
}


def probe(path: str) -> float:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    cap.release()
    return n / fps


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def drawtext(textfile: str, *, size: int, x: str, y: str, color: str = "white",
             box: bool = False, alpha: float = 0.55) -> str:
    parts = [
        f"fontfile={FONT}", f"textfile={textfile}", f"fontcolor={color}",
        f"fontsize={size}", f"x={x}", f"y={y}",
    ]
    if box:
        parts += ["box=1", f"boxcolor=black@{alpha}", "boxborderw=16"]
    return "drawtext=" + ":".join(parts)


def textfile(tmp: str, name: str, text: str) -> str:
    path = os.path.join(tmp, name + ".txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=CLIPS_DEFAULT, help="directory with <terrain>.mp4 + status.tsv")
    ap.add_argument("--all", action="store_true", help="include failed clips")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "videos", "ame2_student_multiterrain.mp4"))
    args = ap.parse_args()

    global CLIPS
    CLIPS = args.clips
    rows = {}
    if os.path.exists(os.path.join(CLIPS, "status.tsv")):
        with open(os.path.join(CLIPS, "status.tsv"), encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                rows[r["terrain"]] = r

    selected, skipped = [], []
    for t in ORDER:
        path = os.path.join(CLIPS, f"{t}.mp4")
        if not os.path.exists(path):
            continue
        ok = "success=True" in rows.get(t, {}).get("result", "")
        if ok or args.all:
            selected.append(t)
        else:
            skipped.append(t)

    if not selected:
        raise SystemExit("no clips selected; run record_terrains.sh first")

    tmp = tempfile.mkdtemp(prefix="ame2_montage_")
    norm = []
    for i, t in enumerate(selected):
        ok = "success=True" in rows.get(t, {}).get("result", "")
        diff = rows.get(t, {}).get("difficulty", "0.6")
        src = os.path.join(CLIPS, f"{t}.mp4")
        label = textfile(tmp, f"l{i}", f"{i + 1:02d}/{len(selected):02d}  地形: {t} ({CN.get(t, '')})   难度 {diff}   到达目标 {'✓' if ok else '✗'}")
        dst = os.path.join(tmp, f"norm_{i}.mp4")
        vf = ",".join([
            drawtext(label, size=30, x="36", y="28", box=True),
            f"fps={FPS}", "format=yuv420p",
        ])
        run([FFMPEG, "-y", "-i", src, "-vf", vf, "-an", "-c:v", "libx264",
             "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(FPS), dst])
        norm.append(dst)
        print(f"[montage] labelled {t}: {os.path.basename(src)}")

    n_ok = len(selected)
    intro_d, outro_d = 4.0, 5.0
    intro = os.path.join(tmp, "intro.mp4")
    title = textfile(tmp, "title", "AME-2 G1 学生策略 · 多地形测试")
    sub = textfile(tmp, "sub", "Mid360 激光神经图 + 教师蒸馏 + RL   |   model_999 (16k env, 1000 iter)")
    foot = textfile(tmp, "foot", "1280x720 · 50 fps · headless Isaac Lab replay")
    run([FFMPEG, "-y", "-f", "lavfi", "-i", f"color=c=0x0d1117:s={W}x{H}:r={FPS}:d={intro_d}",
         "-vf", ",".join([
             drawtext(title, size=54, x="(w-text_w)/2", y="270"),
             drawtext(sub, size=28, x="(w-text_w)/2", y="370"),
             drawtext(foot, size=22, x="(w-text_w)/2", y="640", color="0x9fb0c0"),
             "format=yuv420p"]),
         "-an", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-r", str(FPS), intro])

    outro = os.path.join(tmp, "outro.mp4")
    o1 = textfile(tmp, "o1", "多地形回放完成")
    o2 = textfile(tmp, "o2", f"{n_ok} / {n_ok + len(skipped)} 个地形到达目标")
    o3 = textfile(tmp, "o3", "checkpoint: modelzoo/g1_gaze_student_16000env_1000it/model_999.pt")
    o4 = textfile(tmp, "o4", ("未到达: " + ", ".join(skipped)) if skipped else "")
    run([FFMPEG, "-y", "-f", "lavfi", "-i", f"color=c=0x0d1117:s={W}x{H}:r={FPS}:d={outro_d}",
         "-vf", ",".join([
             drawtext(o1, size=54, x="(w-text_w)/2", y="250"),
             drawtext(o2, size=40, x="(w-text_w)/2", y="350"),
             drawtext(o3, size=20, x="(w-text_w)/2", y="620", color="0x9fb0c0"),
             *([drawtext(o4, size=24, x="(w-text_w)/2", y="420", color="0xff8070")] if skipped else []),
             "format=yuv420p"]),
         "-an", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-r", str(FPS), outro])

    inputs = [intro] + norm + [outro]
    durs = [probe(p) for p in inputs]
    total = sum(durs)
    # Hard cuts, not cross-fades: each clip carries its own label, and a cross-fade
    # would blend the outgoing and incoming labels into unreadable ghost text.
    stream = "".join(f"[{i}:v]" for i in range(len(inputs)))
    chain = [
        f"{stream}concat=n={len(inputs)}:v=1:a=0[vc]",
        f"[vc]fade=t=in:st=0:d=0.6,fade=t=out:st={max(total - 0.6, 0):.3f}:d=0.6[vfinal]",
    ]

    cmd = [FFMPEG, "-y"]
    for p in inputs:
        cmd += ["-i", p]
    cmd += ["-filter_complex", ";".join(chain), "-map", "[vfinal]", "-an",
            "-c:v", "libx264", "-crf", "19", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-r", str(FPS), args.out]
    run(cmd)

    print(f"[montage] wrote {args.out}  ({total:.1f}s, {n_ok} terrains)")
    if skipped:
        print(f"[montage] skipped failed clips: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
