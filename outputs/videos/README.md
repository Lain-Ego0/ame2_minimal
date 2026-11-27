# AME-2 G1 play videos (2026-11-26)

Both clips: `Ame2-G1-* -Play`, 1 env, 400 control steps @ 50 Hz, 1280x720,
`--headless --no_markers --terrain boxes --difficulty 0.5` on a single RTX 4090
(`--device cuda:1`). The robot reached the commanded goal without falling in
both runs (`[PLAY_RESULT] reached=True early_done=False success=True`).

| File | Policy | Checkpoint | Success |
|---|---|---|---|
| `ame2_student_boxes.mp4` | model-zoo **student** (Mid360 lidar neural map + 20-step prop history, distilled from the 64k-env teacher then RL) | `modelzoo/g1_gaze_student_16000env_1000it/model_999.pt` | 0.70 EMA / 0.77 avg over 12 terrains (README, level 6.3/9) |
| `ame2_local_teacher_boxes.mp4` | our reproduction **teacher** (privileged height scan) | `ame2/logs/rsl_rl/ame2_gaze/2026-11-26_12-46-35_repro_4096env/model_4999.pt` (iter 4999) | 0.467 avg over 12 terrains (final eval, level 6.23/9) |

Reproduce (from `ame2/`):

```bash
# best verified policy: model-zoo student
../run_native.sh play --task Ame2-G1-Gaze-Student-Play \
  --checkpoint ../modelzoo/g1_gaze_student_16000env_1000it/model_999.pt \
  --num_envs 1 --headless --device cuda:1 --video --video_length 400 \
  --no_markers --terrain boxes --difficulty 0.5

# our 5000-iteration teacher
../run_native.sh play --task Ame2-G1-Gaze-Play \
  --checkpoint logs/rsl_rl/ame2_gaze/2026-11-26_12-46-35_repro_4096env/model_4999.pt \
  --num_envs 1 --headless --device cuda:1 --video --video_length 400 \
  --no_markers --terrain boxes --difficulty 0.5
```

`play.py` was patched (24 lines) so `--video` unsubscribes Isaac Lab's fixed
viewport tracker and drives a third-person chase camera behind env 0; without it
the default 2.7 m side camera lets neighbouring play envs crowd the frame.
