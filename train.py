"""Train the single PenroseHelm optimal-transport flow model."""

from __future__ import annotations

import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import LambdaLR

from checkpoint import capture_rng, restore_rng, retain_newest_and_best, save_epoch
from config import (
    Config,
    batches_per_epoch,
    load_config,
    make_identifier,
    make_run_name,
    validate_resume_config,
)
from denoiser import DirectTransformer
from diffuser import OTFlowMatcher
from sampler import (
    build_spur,
    choose_device,
    lattice_loss,
    make_generator,
    prepare_flow_batch,
    reverse_sample,
    save_sample_svg,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Config,
    phase_start_epoch: int = 0,
) -> LambdaLR:
    epochs = config.train.num_epochs - phase_start_epoch
    if epochs <= 0:
        raise ValueError("optimization phase must contain at least one epoch")
    warmup = min(10, math.floor(0.05 * epochs))
    floor = config.train.min_lr_factor

    def factor(position: int) -> float:
        if warmup and position <= warmup:
            return 0.01 + 0.99 * position / warmup
        if position <= epochs:
            progress = (position - warmup) / max(1, epochs - warmup)
            return floor + (1.0 - floor) * 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )
        return floor

    return LambdaLR(optimizer, lr_lambda=factor)


class WandbLogger:
    def __init__(
        self,
        config: Config,
        run_name: str,
        run_id: str | None,
        resume_existing: bool,
        parameter_counts: dict[str, int],
    ):
        self.run = None
        if not config.wandb.enable:
            return
        if not os.environ.get("WANDB_API_KEY"):
            print("WandB disabled: WANDB_API_KEY is not set")
            return
        try:
            import wandb
        except ModuleNotFoundError:
            print("WandB disabled: package is not installed")
            return
        kwargs: dict[str, Any] = {
            "project": config.wandb.project,
            "name": run_name,
            "config": {**config.to_dict(), "parameter_counts": parameter_counts},
        }
        rewind_step = os.environ.get("WANDB_RESUME_FROM_STEP")
        if rewind_step and run_id:
            step = int(rewind_step)
            if step < 0:
                raise ValueError("WANDB_RESUME_FROM_STEP must be nonnegative")
            kwargs["resume_from"] = f"{run_id}?_step={step}"
        elif run_id:
            kwargs.update(
                id=run_id,
                resume="must" if resume_existing else "never",
            )
        self.run = wandb.init(**kwargs)

    @property
    def run_id(self) -> str | None:
        return self.run.id if self.run is not None else None

    def log(self, metrics: dict[str, float], epoch: int) -> None:
        if self.run is not None:
            self.run.log(metrics, step=epoch)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()


def _move_optimizer_state(
    optimizer: torch.optim.Optimizer, device: torch.device
) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def train(config: Config, init_weights_path: Path | None = None) -> Path | None:
    seed_everything(config.train.seed)
    device = choose_device(config.train.device)
    resume_path = Path(config.output.resume) if config.output.resume else None
    resume = (
        torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_path
        else None
    )
    initialization = (
        torch.load(init_weights_path, map_location="cpu", weights_only=False)
        if init_weights_path
        else None
    )
    if resume:
        validate_resume_config(config, resume["config"])
    if initialization:
        validate_resume_config(config, initialization["config"])

    spur = build_spur(config, device)
    model = DirectTransformer(config.model, len(spur.class_names)).to(device)
    diffuser = OTFlowMatcher(config.flow.time_schedule)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )
    training_generator = make_generator(device, config.train.seed)
    sampling_generator = make_generator(device, config.reverse.seed)

    if resume:
        phase_start_epoch = int(resume.get("optimization_phase_start_epoch", 0))
        scheduler = build_scheduler(optimizer, config, phase_start_epoch)
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        _move_optimizer_state(optimizer, device)
        restore_rng(resume["rng"], training_generator, sampling_generator)
        start_epoch = int(resume["epoch"]) + 1
        global_step = int(resume["global_step"])
        identifier = str(resume["identifier"])
        output_directory = Path(resume["output_directory"])
        run_name = config.wandb.run_name or str(resume["wandb_run_name"])
        wandb_run_id = config.wandb.run_id or resume.get("wandb_run_id")
        best_epoch = int(resume["best_epoch"])
        best_loss = float(resume["best_primary_metric"])
        initialization_metadata = resume.get("initialization")
    elif initialization:
        model.load_state_dict(initialization["model"], strict=True)
        start_epoch = int(initialization["epoch"]) + 1
        global_step = int(initialization["global_step"])
        phase_start_epoch = start_epoch
        scheduler = build_scheduler(optimizer, config, phase_start_epoch)
        identifier = make_identifier(config)
        output_directory = Path(config.output.directory) / identifier
        run_name = (
            config.wandb.run_name
            or initialization.get("wandb_run_name")
            or make_run_name(config)
        )
        wandb_run_id = (
            config.wandb.run_id
            or initialization.get("wandb_run_id")
            or run_name
        )
        best_epoch = -1
        best_loss = math.inf
        initialization_metadata = {
            "mode": "weights_only",
            "source_checkpoint": str(init_weights_path),
            "source_identifier": str(initialization.get("identifier", "")),
            "source_epoch": int(initialization["epoch"]),
            "source_global_step": int(initialization["global_step"]),
            "source_geometry": "euclidean_angle",
            "training_geometry": "circular_shortest_angle",
        }
    else:
        start_epoch = 0
        global_step = 0
        phase_start_epoch = 0
        scheduler = build_scheduler(optimizer, config, phase_start_epoch)
        identifier = make_identifier(config)
        output_directory = Path(config.output.directory) / identifier
        default_run_name = make_run_name(config)
        run_name = config.wandb.run_name or default_run_name
        wandb_run_id = config.wandb.run_id or run_name
        best_epoch = -1
        best_loss = math.inf
        initialization_metadata = None

    checkpoint_directory = output_directory / "checkpoints"
    svg_directory = output_directory / "svg"
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    logger = WandbLogger(
        config,
        run_name,
        wandb_run_id,
        resume_existing=(
            resume is not None
            and wandb_run_id == resume.get("wandb_run_id")
        )
        or (
            initialization is not None
            and wandb_run_id == initialization.get("wandb_run_id")
        ),
        parameter_counts={
            "total": total_parameters,
            "trainable": trainable_parameters,
        },
    )
    steps = batches_per_epoch(config)
    actual_samples = steps * config.train.batch_size
    print(f"Device: {device}")
    print(f"Identifier: {identifier}")
    print(f"WandB identity: {run_name}")
    print(f"Output: {output_directory}")
    print(f"Parameters: {trainable_parameters:,} trainable")
    print(f"Samples per epoch: {actual_samples} ({steps} batches)")

    last_checkpoint: Path | None = resume_path
    try:
        for epoch in range(start_epoch, config.train.num_epochs):
            epoch_started = time.perf_counter()
            model.train()
            loss_sum = 0.0
            gradient_norm_sum = 0.0
            for _ in range(steps):
                prepared = prepare_flow_batch(
                    spur,
                    diffuser,
                    config.train.batch_size,
                    training_generator,
                    config.flow.matched,
                    config.flow.lsa_workers,
                )
                prediction = model(
                    prepared.state,
                    prepared.colors,
                    prepared.time,
                    prepared.labels,
                )
                loss = F.mse_loss(prediction, prepared.target_velocity)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = clip_grad_norm_(
                    model.parameters(), config.train.grad_clip
                )
                optimizer.step()
                global_step += 1
                loss_sum += loss.detach().item()
                gradient_norm_sum += gradient_norm.detach().item()

            scheduler.step()
            metrics = {
                "average_training_loss": loss_sum / steps,
                "gradient_norm": gradient_norm_sum / steps,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            if metrics["average_training_loss"] < best_loss:
                best_loss = metrics["average_training_loss"]
                best_epoch = epoch

            generated, sample_colors, _ = reverse_sample(
                model,
                spur,
                diffuser,
                count=1,
                num_steps=config.reverse.num_steps,
                generator=sampling_generator,
            )
            metrics["lattice_loss"] = lattice_loss(
                config.spur.symmetry,
                float(spur.side),
                generated,
                sample_colors,
            ).item()
            checkpoint_id = f"{identifier}_e{epoch:03d}"
            save_sample_svg(
                svg_directory / f"{checkpoint_id}.svg",
                generated[0],
                sample_colors[0],
                config.spur.symmetry,
                float(spur.side),
            )

            payload = {
                "epoch": epoch,
                "global_step": global_step,
                "average_training_loss": metrics["average_training_loss"],
                "metrics": metrics,
                "best_epoch": best_epoch,
                "best_primary_metric": best_loss,
                "model": model.state_dict(),
                "diffuser": {"time_schedule": diffuser.time_schedule},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "optimization_phase_start_epoch": phase_start_epoch,
                "initialization": initialization_metadata,
                "config": config.to_dict(),
                "symmetry": config.spur.symmetry,
                "side": float(spur.side),
                "num_tiles": config.spur.num_tiles,
                "num_ret_tiles": config.spur.num_ret_tiles,
                "num_classes": len(spur.class_names),
                "class_lookup": list(spur.class_names),
                "identifier": identifier,
                "output_directory": str(output_directory),
                "wandb_run_name": run_name,
                "wandb_run_id": logger.run_id or wandb_run_id,
                "rng": capture_rng(training_generator, sampling_generator),
            }
            last_checkpoint = save_epoch(
                payload, checkpoint_directory, identifier, epoch
            )
            retain_newest_and_best(
                checkpoint_directory, identifier, epoch, best_epoch
            )
            metrics["epoch_seconds"] = time.perf_counter() - epoch_started
            logger.log(metrics, epoch)
            print(
                f"Epoch {epoch:03d} "
                f"loss={metrics['average_training_loss']:.6f} "
                f"lattice={metrics['lattice_loss']:.6f} "
                f"grad={metrics['gradient_norm']:.6f} "
                f"lr={metrics['learning_rate']:.6g} "
                f"seconds={metrics['epoch_seconds']:.1f}"
            )
    finally:
        logger.finish()
    return last_checkpoint


def main() -> None:
    config, args = load_config()
    train(config, init_weights_path=args.init_weights)


if __name__ == "__main__":
    main()
