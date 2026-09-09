"""PenroseSpur integration, OTFM batches, reverse sampling, and SVG output."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import torch

from config import Config, config_from_dict, effective_translation
from denoiser import DirectTransformer
from diffuser import OTFlowMatcher


PROJECT_DIR = Path(__file__).resolve().parent
SPUR_DIR = Path(
    os.environ.get("PENROSE_SPUR_PATH", PROJECT_DIR.parent / "PenroseSpur")
).resolve()
if not (SPUR_DIR / "sampler.py").exists():
    raise ImportError(f"PenroseSpur not found at {SPUR_DIR}; set PENROSE_SPUR_PATH")
sys.path.insert(0, str(SPUR_DIR))
from show import save_tiles_svg  # noqa: E402


def _load_spur_file(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        f"penrose_spur_{name}", SPUR_DIR / f"{name}.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load PenroseSpur module {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_spur_sampler = _load_spur_file("sampler")
_spur_match = _load_spur_file("match")
_spur_flow_geometry = _load_spur_file("flow_geometry")
_spur_lattice_loss = _load_spur_file("lattice_loss")
_spur_convert = _load_spur_file("convert")
_spur_svg = _load_spur_file("svg")
SpurSampler = _spur_sampler.SpurSampler
ANGLE_SCALE = _spur_sampler.ANGLE_SCALE
lattice_loss = _spur_lattice_loss.lattice_loss


@dataclass
class FlowBatch:
    state: torch.Tensor
    target_velocity: torch.Tensor
    colors: torch.Tensor
    labels: torch.Tensor
    time: torch.Tensor


def choose_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def build_spur(config: Config, device: torch.device) -> Any:
    return SpurSampler(
        symmetry=config.spur.symmetry,
        num_tiles=config.spur.num_tiles,
        num_ret_tiles=config.spur.num_ret_tiles,
        num_cool_classes=config.spur.num_cool_classes,
        translation_canvas=effective_translation(config.spur),
        seed=config.spur.seed,
        device=device,
        rotation_canvas=config.spur.rotation_canvas,
        rotation_mask=config.spur.rotation_mask,
    )


def prepare_flow_batch(
    spur: Any,
    diffuser: OTFlowMatcher,
    batch_size: int,
    generator: torch.Generator,
    matched: bool,
    lsa_workers: int,
) -> FlowBatch:
    batch = spur.sample_batch(batch_size, generator=generator)
    data = batch["xya"].float()
    colors = batch["colors"].long()
    labels = batch["labels"].long()
    noise = spur.sample_noise(batch_size, generator=generator).to(data.dtype)
    endpoint_noise = (
        _spur_match.match(
            data,
            noise,
            method="lsa",
            colors=colors,
            lsa_workers=lsa_workers,
        )
        if matched
        else noise
    )
    time = diffuser.sample_training_times(batch_size, data.device, generator)
    state, target_velocity = diffuser.interpolate(data, endpoint_noise, time)
    return FlowBatch(state, target_velocity, colors, labels, time)


def _condition_batch(
    spur: Any,
    count: int,
    generator: torch.Generator,
    labels: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if labels is None:
        batch = spur.sample_batch(count, generator=generator)
    else:
        labels = labels.to(device=spur.device, dtype=torch.long)
        if labels.shape != (count,):
            raise ValueError(f"Expected labels shape ({count},)")
        mask_indices = []
        for label in labels:
            candidates = torch.nonzero(spur.labels == label, as_tuple=False).flatten()
            if candidates.numel() == 0:
                raise ValueError(f"Class label {int(label)} is not available in Spur")
            selected = torch.randint(
                candidates.numel(),
                (1,),
                device=spur.device,
                generator=generator,
            )
            mask_indices.append(candidates[selected])
        batch = spur.sample_batch(
            count,
            mask_idx=torch.cat(mask_indices),
            generator=generator,
        )
    return batch["colors"].long(), batch["labels"].long()


@torch.no_grad()
def reverse_sample(
    model: DirectTransformer,
    spur: Any,
    diffuser: OTFlowMatcher,
    count: int,
    num_steps: int,
    generator: torch.Generator,
    labels: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if count <= 0:
        raise ValueError("sample count must be positive")
    colors, class_labels = _condition_batch(spur, count, generator, labels)
    state = spur.sample_noise(count, generator=generator).float()
    times = diffuser.sampling_times(num_steps, state.device, state.dtype)
    model.eval()
    for start, stop in zip(times[:-1], times[1:]):
        time = start.expand(count)
        velocity = model(state, colors, time, class_labels)
        state = _spur_flow_geometry.flow_step(state, velocity, stop - start)
    return state, colors, class_labels


def _polygons(
    geometry: torch.Tensor,
    colors: torch.Tensor,
    symmetry: int,
    side: float,
) -> np.ndarray:
    values = geometry.detach().cpu().numpy()
    angles = np.remainder(values[:, 2] / ANGLE_SCALE + np.pi, 2.0 * np.pi) - np.pi
    return _spur_convert.vertices(
        symmetry,
        values[:, :2],
        angles,
        colors.detach().cpu().numpy(),
        side,
    )


def save_sample_svg(
    path: Path,
    geometry: torch.Tensor,
    colors: torch.Tensor,
    symmetry: int,
    side: float,
) -> Path:
    return save_tiles_svg(
        path,
        geometry,
        colors,
        symmetry=symmetry,
        side=side,
        angle_scale=ANGLE_SCALE,
        show_arcs=symmetry == 5,
    )


def _safe_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-")
    return safe or "unknown"


def resolve_class_label(spur: Any, value: str) -> int:
    try:
        label = int(value)
    except ValueError:
        lowered = value.casefold()
        matches = [
            index
            for index, name in enumerate(spur.class_names)
            if name.casefold() == lowered
        ]
        if not matches:
            raise ValueError(f"Unknown class name: {value}") from None
        label = matches[0]
    if not 0 <= label < len(spur.class_names):
        raise ValueError(f"Class label must be in [0,{len(spur.class_names) - 1}]")
    if not bool((spur.labels == label).any()):
        raise ValueError(f"Class {spur.class_names[label]!r} is not in the cool subset")
    return label


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample PenroseHelm OTFM")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("-n", "--count", type=int)
    parser.add_argument("-r", "--seed", type=int)
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("-c", "--class-name")
    parser.add_argument("-d", "--device", default="auto")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = config_from_dict(checkpoint["config"])
    device = choose_device(args.device)
    spur = build_spur(config, device)
    model = DirectTransformer(config.model, len(spur.class_names)).to(device)
    model.load_state_dict(checkpoint["model"])
    diffuser = OTFlowMatcher(config.flow.time_schedule)
    count = config.reverse.n if args.count is None else args.count
    seed = config.reverse.seed if args.seed is None else args.seed
    num_steps = (
        config.reverse.num_steps if args.num_steps is None else args.num_steps
    )
    generator = make_generator(device, seed)
    labels = None
    if args.class_name is not None:
        label = resolve_class_label(spur, args.class_name)
        labels = torch.full((count,), label, device=device, dtype=torch.long)
    geometry, colors, class_labels = reverse_sample(
        model, spur, diffuser, count, num_steps, generator, labels
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        class_name = spur.class_names[int(class_labels[index])]
        save_sample_svg(
            args.output
            / f"sample_{index:04d}_{_safe_name(class_name)}_s{seed + index}.svg",
            geometry[index],
            colors[index],
            config.spur.symmetry,
            spur.side,
        )
    print(f"Saved {count} SVG samples to {args.output}")


if __name__ == "__main__":
    main()
