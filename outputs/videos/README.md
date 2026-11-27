# AME-2 G1 play videos

Policy: **model-zoo G1 student** — `modelzoo/g1_gaze_student_16000env_1000it/model_999.pt`
(Mid360 lidar neural map + 20-step proprio history, distilled from the 64k-env teacher, then RL).
Published success: 0.70 EMA / 0.77 averaged over the 12 terrains at mean level 6.3/9.

## 1. Whole-terrain overview (fixed camera, minimal text)

[`ame2_multiterrain_overview.mp4`](ame2_multiterrain_overview.mp4) — **95.8 s**, 1920x1080, 50 fps.

- 12 clips, one per terrain, 8 s each, hard cuts, no intro/outro.
- Fixed elevated third-person camera per clip (`play.py --fixed_cam`): the whole
  12x12 m terrain patch and the robot stay in frame; only the terrain name (one word)
  is shown, bottom-left.
- All 12 clips reached the goal without falling; difficulty 0.6, 1 env.

```bash
GPU=cuda:1 DIFF=0.6 FIXED_CAM=1 CLIPS_DIR=outputs/videos/clips_overview ./outputs/videos/record_terrains.sh
./.venv/bin/python outputs/videos/build_overview.py
```

## 2. Chase-camera multi-terrain test (earlier)

[`ame2_student_multiterrain.mp4`](ame2_student_multiterrain.mp4) — **105 s**, 1280x720, 50 fps, no audio.

- Intro card + 12 clips + outro card, hard cuts (labels stay readable), per-clip label
  (`nn/12  地形: <terrain> (<中文>)  难度 0.6  到达目标 ✓`).
- One clip per training terrain, 8 s each: `rough, boxes, obstacles, consecutive,
  pallets, stair_down, stair_up, stones, beam, climb_down, climb_up, gap`.
- Every clip: `Ame2-G1-Gaze-Student-Play`, 1 env, difficulty 0.6, headless, clean render
  (`--no_markers`), third-person chase camera, **12/12 reached the goal without falling**.
- Recorded on one RTX 4090 (`cuda:1`), ~40 s per terrain.

Reproduce:

```bash
cd /home/zero/Documents/ame2_minimal
GPU=cuda:1 DIFF=0.6 ./outputs/videos/record_terrains.sh   # -> outputs/videos/clips/
./.venv/bin/python outputs/videos/build_montage.py         # -> ame2_student_multiterrain.mp4
```

`record_terrains.sh` is resumable (skips existing clips, writes `clips/status.tsv`);
`build_montage.py --all` also includes failed clips with a red cross, `--clips DIR` selects
another clip folder.

## 3. Single-terrain clips (earlier)

| File | Policy | Result |
|---|---|---|
| [`ame2_student_boxes.mp4`](ame2_student_boxes.mp4) | model-zoo student, `boxes` 0.5, 8 s | reached goal, no fall |
| [`ame2_local_teacher_boxes.mp4`](ame2_local_teacher_boxes.mp4) | our 5000-iter teacher (`model_4999.pt`, 0.467 avg over 12 terrains), same setting | reached goal, no fall |

## Notes

- `play.py` was patched (24 lines) so `--video` unsubscribes Isaac Lab's fixed
  viewport tracker and drives a third-person chase camera behind env 0. Without it the
  default 2.7 m side camera lets neighbouring play envs crowd the frame.
- The 2026-11-27 run first hit a broken NVIDIA module for kernel 7.0.0-44 (unattended
  upgrade had no matching headers); installing `linux-headers-7.0.0-44-generic` and
  re-running `dpkg --configure -a` restored the driver.
