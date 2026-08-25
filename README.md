# PenroseHelm

PenroseHelm is a small, independent PyTorch project for color-constrained
optimal-transport flow matching on live PenroseSpur tile batches. It contains
one class/time-conditioned Direct Transformer and one OTFM path.

The model learns velocity on `(x, y, scaled angle)`. For every training batch,
PenroseHelm draws structured Spur noise, matches it to data with an exact
same-color LSA permutation, draws `u ~ Uniform(0,1)`, and uses either
`t = u` or `t = sin(pi*u/2)`. Only `t` is given to the network.

## PenroseSpur dependency

Keep `PenroseHelm` and `PenroseSpur` as sibling directories:

```text
Diffusion/
  PenroseHelm/
  PenroseSpur/
```

Alternatively, set `PENROSE_SPUR_PATH` to a PenroseSpur checkout. PenroseHelm
does not import PenroseDiffusion or another slim project.

## Configuration

All settings live in `config.yaml`. Defaults use hex symmetry, 96 tiles, the
first 10 cool MPEG7 classes, a 128-by-8 Transformer, and the sine schedule.
By default each epoch draws 1,920 samples per configured class (19,200 for the
10-class subset). Set `train.samples_per_epoch` to override the derived total.

Section overrides may be repeated:

```bash
~/.aivenv/bin/python train.py \
  -p symmetry=5 -p num_tiles=96 -p num_ret_tiles=96 \
  -m d_model=128 -m num_layers=8 \
  -f time_schedule=linear \
  -t batch_size=32 -t learning_rate=0.001 \
  -r num_steps=100
```

Direct convenience flags include `--symmetry`, `--num-tiles`,
`--num-cool-classes`, `--translation`, `--batch-size`, `--learning-rate`,
`--schedule`, `--reverse-steps`, `--output`, `--wandb-project`, and
`--wandb-name`. Unknown sections or keys are rejected.

When translation is omitted, it is `2.0` for hex and `sqrt(num_tiles)` for
Penrose.

## Training

From this directory:

```bash
PENROSE_SPUR_PATH=../PenroseSpur ~/.aivenv/bin/python train.py
```

Local output is:

```text
outputs/helm_<MMDD>_<HHMM>_<width>x<layers>_t<tiles>_<schedule>_cc<classes>/
  checkpoints/
  svg/
```

Each completed epoch gets one generated-only SVG and one atomic checkpoint.
Only the newest checkpoint and the checkpoint with best average training MSE
are retained. WandB logs scalar loss, learning rate, gradient norm, and
PenroseSpur lattice loss; it never uploads SVG or HTML artifacts.

The standard cloud/WandB identity is
`helm-<hex|pen><tiles>-<width>x<layers>-<schedule>_cc<classes>`, for example
`helm-hex96-128x8-sin_cc10`. The WandB project is `penrose-helm`. The launcher is
`../at-cloud-scripts/scripts/launch_penrose_helm_default.sh`; it runs the smoke
test before training and writes durable logs and outputs below
`/cloud/checkpoints/cash/runs/<MMDD>-penrose-helm/`.

Inspect the resolved settings and package without provisioning:

```bash
cd ../at-cloud-scripts
DRY_RUN=1 scripts/launch_penrose_helm_default.sh
```

Running the same command without `DRY_RUN=1` provisions the configured cloud
instance. Launcher settings can be overridden through environment variables
such as `GPU_NAME`, `PROVISIONING`, `NUM_EPOCHS`, and `SCHEDULE`.

## Resume

Resume preserves the original identifier, output directory, scheduler,
optimizer, WandB run, and all random states. Extending the epoch count is safe:

```bash
PENROSE_SPUR_PATH=../PenroseSpur ~/.aivenv/bin/python train.py \
  --resume outputs/helm_0823_2316_128x8_t96_sin_cc10/checkpoints/helm_0823_2316_128x8_t96_sin_cc10_e100.pt \
  -t num_epochs=201
```

Architecture, flow schedule, batch construction, and optimizer settings are
immutable when resuming.

## Sampling

Euler sampling uses `N+1` unit-grid points from zero through one. They are
mapped through the configured linear or sine schedule, and every update uses
the actual warped interval `dt`.

```bash
PENROSE_SPUR_PATH=../PenroseSpur ~/.aivenv/bin/python sampler.py \
  CHECKPOINT.pt --num-steps 100 -n 4 -c apple -r 7 -o samples
```

The class may be a name or numeric MPEG7 label and must belong to the configured
cool-class subset.

## Smoke test

```bash
PENROSE_SPUR_PATH=../PenroseSpur ~/.aivenv/bin/python test_smoke.py
```

The smoke test exercises both schedules, a finite optimizer step, exact
same-color LSA, Euler sampling, SVG output, checkpoint retention, and
fresh-process resume.

## Deliberate boundaries

PenroseHelm omits vertex-inness channels and BCE, pre-generated datasets,
`.npz` loading, data caching, async OT prefetch, alternate matchers, alternate
losses, model/diffuser registries, discrete diffusion timesteps, XLA/JAX/TPU
code, and WandB artifacts.
