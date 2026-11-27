# Native (pip) setup — no Docker

This host has no Docker, so the project is installed natively instead of via
`container/build.sh`. Everything lives in `./.venv` (Python 3.11) and is editable
for `ame2/` and `rsl_rl/`, so code edits need no reinstall.

Verified on 2026-11-26: Ubuntu 24.04.5, driver 580.178.04, 2 × RTX 4090 (24 GB),
AMD Ryzen 9 9950X, 60 GB RAM.

| Component | Version |
|---|---|
| Isaac Sim (`isaacsim[all,extscache]`) | 5.1.0.0 |
| Isaac Lab (`isaaclab`) | 2.3.2 |
| torch | 2.7.0+cu126 (must match Isaac Sim 5.1) |
| numpy | 1.26.0 (`<2`) |
| tensordict | 0.10.0 (last one that works with torch 2.7) |
| `rsl_rl/` (this repo) | 5.0.0, editable |
| `ame2/` (this repo) | 0.1.0, editable |

## 1. Create the venv

```bash
cd /home/zero/Documents/ame2_minimal
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python "setuptools<81" wheel   # flatdict builds against pkg_resources
```

## 2. Install Isaac Sim 5.1 + Isaac Lab 2.3.2

`flatdict==4.0.1` (an Isaac Lab dependency) still imports `pkg_resources` in its
`setup.py`, so it must build without isolation against the venv's `setuptools<81`.

```bash
export UV_HTTP_TIMEOUT=600
uv pip install --python .venv/bin/python \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match \
  --no-build-isolation-package flatdict \
  "isaaclab[isaacsim]==2.3.2"
```

This pulls ~17 GB (Isaac Sim extensions, CUDA 12.6 wheels, torch 2.7). Takes ~10 min
on a fast link.

## 3. Install rsl_rl + ame2 (editable, like the Dockerfile does)

Isaac Lab's `rsl-rl-lib==3.0.1` pin must not be used: this repo ships its own fork
(`rsl_rl/pyproject.toml`, version 5.0.0). Install it with `--no-deps` so pip cannot
drag in a matching-but-wrong release:

```bash
# rsl_rl runtime deps (torch is already installed by isaacsim)
uv pip install --python .venv/bin/python onnxscript psutil GitPython
# tensordict 0.11+ requires torch >= 2.8 -> incompatible with Isaac Sim 5.1; pin 0.10.0
uv pip install --python .venv/bin/python --no-deps "tensordict==0.10.0"
# editables: build with isolation (the repo pyprojects use PEP 639 license strings,
# which needs setuptools >= 77, but the env itself must keep packaging<24 for isaaclab)
uv pip install --python .venv/bin/python --no-deps -e rsl_rl -e ame2
```

Verify:
```bash
.venv/bin/python -c "import torch, tensordict, importlib.metadata as m; \
  print(m.version('isaaclab'), m.version('isaacsim'), torch.__version__, tensordict.__version__, torch.cuda.is_available())"
```

### Known traps hit during setup

* Installing `tensordict` **without** the pin silently upgrades torch to `2.15.0`
  (CUDA 13 wheels), which breaks Isaac Sim. Fix: pin `tensordict==0.10.0 --no-deps`
  and keep `torch==2.7.0`. If torch was already replaced, restore with
  `uv pip install --python .venv/bin/python "torch==2.7.0" "torchvision==0.22.0" "triton==3.3.0"`.
* Replacing torch also wipes `nvidia-cudnn-cu12` / `nvidia-nccl-cu12` content
  (Isaac Sim then fails with `libcudnn.so.9: cannot open shared object file`).
  Repair: `uv pip install --python .venv/bin/python --no-deps --reinstall-package nvidia-cudnn-cu12 \
  --reinstall-package nvidia-nccl-cu12 "nvidia-cudnn-cu12==9.5.1.17" "nvidia-nccl-cu12==2.26.2"`.
* `setuptools>=81` no longer ships `pkg_resources`; keep `setuptools<81` in the venv.
* Do **not** set `CUDA_VISIBLE_DEVICES` (Kit warns CUDA can end up in a "bad state").
  Select the GPU with `--device cuda:N` instead.
* Kit shuts down with `_exit()`, so block-buffered stdout is lost when it is a pipe or
  file — `scripts/list_envs.py` prints nothing and training logs arrive in bursts.
  `run_native.sh` therefore exports `PYTHONUNBUFFERED=1`.
* Keep `numpy<2` (Isaac Lab pins it); don't let later installs upgrade it.

## 4. Run

```bash
./run_native.sh list                                  # lists the 6 Ame2-* tasks
./run_native.sh train --task Ame2-G1-Gaze --num_envs 4096 --headless --device cuda:0
./run_native.sh play  --task Ame2-G1-Gaze-Play --num_envs 16 --headless --device cuda:0 \
        --checkpoint ../modelzoo/g1_gaze_64000env_10h/model_2400.pt
```

`run_native.sh` exports the mandatory Kit env (`ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES
PRIVACY_CONSENT=Y`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) and runs from
`ame2/` so logs land in `ame2/logs/rsl_rl/<experiment>/<timestamp>/` (checkpoints,
`params/{env,agent}.yaml`, tensorboard events).

Tensorboard: `./.venv/bin/tensorboard --logdir ame2/logs/rsl_rl --port 6006`.

Only one Kit process per host is reliable: while a training run is alive, a second
`play`/`list` instance may stall during boot ("another kit process is running" /
"key-value database disabled"). Stop training first, or expect the extra instance to
be slow.

## Resource envelope (single RTX 4090, 24 GB)

| `--num_envs` | result |
|---|---|
| 128 | ~1.6 s/iter (launch overhead dominated) |
| 4096 | 6.2–6.5 s/iter, ~15.5 k env steps/s, ~20.0 GB VRAM, learning works (reward −21 → −10 in 100 iters) |
| 8192 | CUDA OOM (~18.9 GB at the crash point) — use 4096 per GPU or multi-GPU `torchrun` |

5000 iterations ≈ 8.6 h at 4096 envs. Memory is dominated by the Kit renderer +
raycasters, so multi-GPU (`Dockerfile`-style `torch.distributed.run`) is the way to
scale; on this host GPU 1 is already busy with another project, so single-GPU on
`cuda:0` was used.

## Student training (distillation + RL)

The student task needs the frozen **teacher JIT**. Export one from a teacher
checkpoint (writes `ame2_exported_<iter>.jit` next to the checkpoint; the script
keeps playing afterwards, so stop it once the export line is printed):

```bash
cd ame2
../.venv/bin/python scripts/rsl_rl/play.py --task Ame2-G1-Gaze-Play \
  --checkpoint logs/rsl_rl/ame2_gaze/<run>/model_4999.pt \
  --num_envs 4 --headless --device cuda:0 --export --no_markers
```

`torch.jit.load(...).forward.schema` must read
`forward(self, Tensor prop, Tensor teacher_mapping) -> ((Tensor, Tensor, Tensor))`.

Then train the student (hydra overrides after the normal CLI flags):

```bash
./run_native.sh train --task Ame2-G1-Gaze-Student --num_envs 2048 --max_iterations 20000 \
  --headless --device cuda:1 --run_name student_2048 \
  "agent.device=cuda:1" \
  "agent.algorithm.teacher_path=/abs/path/ame2_exported_4999.jit" \
  env.scene.neural_map.inference_chunk=512
```

### Two gotchas specific to the student

* **`--device` is not enough.** `train.py` only sets `env_cfg.sim.device` from
  `--device`; the runner/model device comes from `agent.device` in the agent cfg
  (default `cuda:0`). On any GPU other than 0 you must pass **both**
  `--device cuda:N` and `agent.device=cuda:N`, otherwise torch allocates on GPU 0
  and OOMs there.
* **Memory.** The Mid360 raycaster (20k rays/env) + neural-map sensor + mapping
  JIT are much heavier than the teacher env: 4096 envs OOMs on a 24 GB card even
  with `inference_chunk=512` (~13 GB resident before the mapping forward), 3072
  sits at ~23.7 GB (too tight if anything else shares the GPU), **2048 is the
  comfortable single-4090 setting** (~17 GB). `env.scene.neural_map.inference_chunk`
  only bounds transient conv memory (default 2048) and does not change the math.

Measured student throughput on one 4090: 3072 envs → 13.3 s/iter (~5.6k env steps/s),
2048 envs → ~9 s/iter. 20000 iterations is therefore a multi-day run
(`save_interval=2000`, so checkpoints land every ~5–7 h; `rl_switch_point=4001`
is where pure distillation switches to distillation + RL).
