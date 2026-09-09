"""End-to-end local smoke checks for PenroseHelm."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import torch
import torch.nn.functional as F
import yaml


PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from checkpoint import retain_newest_and_best  # noqa: E402
from config import (  # noqa: E402
    batches_per_epoch,
    config_from_dict,
    effective_samples_per_epoch,
    load_config,
    make_identifier,
    make_run_name,
)
from denoiser import DirectTransformer  # noqa: E402
from diffuser import OTFlowMatcher  # noqa: E402
from sampler import (  # noqa: E402
    _spur_match,
    build_spur,
    lattice_loss,
    make_generator,
    prepare_flow_batch,
    reverse_sample,
    save_sample_svg,
)


def smoke_values(output: Path, epochs: int = 1, schedule: str = "sin") -> dict:
    with (PROJECT_DIR / "config.yaml").open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    values = copy.deepcopy(values)
    values["spur"].update(
        symmetry=6,
        num_tiles=12,
        num_ret_tiles=12,
        num_cool_classes=10,
        translation_canvas=2.0,
        seed=7,
    )
    values["model"].update(
        d_model=16,
        num_heads=4,
        num_layers=1,
        num_global_tokens=2,
        class_embed_dim=4,
        time_embed_dim=4,
        dropout=0.0,
    )
    values["flow"].update(time_schedule=schedule, matched=True, lsa_workers=1)
    values["train"].update(
        batch_size=2,
        samples_per_epoch=2,
        num_epochs=epochs,
        device="cpu",
        seed=11,
    )
    values["reverse"].update(n=1, seed=13, num_steps=2)
    values["wandb"]["enable"] = False
    values["output"]["directory"] = str(output)
    return values


def check_config_and_model(root: Path) -> None:
    config = config_from_dict(smoke_values(root))
    assert config.spur.num_cool_classes == 10
    assert effective_samples_per_epoch(config) == 2
    assert batches_per_epoch(config) == 1
    fixed_time = datetime(2026, 8, 23, 23, 16, tzinfo=timezone.utc)
    assert make_identifier(config, fixed_time) == "helm_0823_2316_16x1_t12_sin_cc10"
    assert make_run_name(config) == "helm-hex12-16x1-sin_cc10"

    overridden, _ = load_config(
        [
            "-t",
            "batch_size=32",
            "-m",
            "d_model=64",
            "-f",
            "time_schedule=linear",
            "-p",
            "num_cool_classes=10",
            "--n",
            "3",
            "--reverse-steps",
            "4",
        ]
    )
    assert overridden.train.batch_size == 32
    assert overridden.train.samples_per_class == 1920
    assert effective_samples_per_epoch(overridden) == 19_200
    assert overridden.model.d_model == 64
    assert overridden.flow.time_schedule == "linear"
    assert overridden.reverse.n == 3
    assert overridden.reverse.num_steps == 4
    try:
        load_config(["model.unknown=1"])
    except ValueError as error:
        assert "Unknown configuration key" in str(error)
    else:
        raise AssertionError("Unknown configuration override was accepted")

    model = DirectTransformer(config.model, num_classes=70)
    geometry = torch.randn(2, 12, 3)
    colors = torch.randint(0, 2, (2, 12))
    time = torch.rand(2)
    labels = torch.randint(0, 70, (2,))
    prediction = model(geometry, colors, time, labels)
    assert prediction.shape == geometry.shape
    loss = F.mse_loss(prediction, geometry)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def check_time_schedules() -> None:
    device = torch.device("cpu")
    for schedule in ("linear", "sin"):
        diffuser = OTFlowMatcher(schedule)
        generator = make_generator(device, 19)
        comparison = make_generator(device, 19)
        unit = torch.rand(128, generator=comparison)
        time = diffuser.sample_training_times(128, device, generator)
        expected = unit if schedule == "linear" else torch.sin(unit * math.pi / 2)
        assert torch.allclose(time, expected)
        grid = diffuser.sampling_times(100, device, torch.float32)
        assert grid.shape == (101,)
        assert grid[0] == 0 and torch.allclose(grid[-1], torch.tensor(1.0))
        assert torch.all(grid[1:] > grid[:-1])
    source = torch.tensor([[[0.0, 0.0, 1.70]]])
    target = torch.tensor([[[0.0, 0.0, -1.70]]])
    state, velocity = OTFlowMatcher("linear").interpolate(
        target, source, torch.tensor([0.5])
    )
    assert abs(state[..., 2].item()) > 1.69
    assert 0.0 < velocity[..., 2].item() < 0.1


def check_otfm_and_svg(root: Path) -> None:
    config = config_from_dict(smoke_values(root))
    device = torch.device("cpu")
    spur = build_spur(config, device)
    assert spur.num_cool_classes == 10
    generator = make_generator(device, 17)
    diffuser = OTFlowMatcher(config.flow.time_schedule)
    prepared = prepare_flow_batch(
        spur,
        diffuser,
        config.train.batch_size,
        generator,
        config.flow.matched,
        config.flow.lsa_workers,
    )
    model = DirectTransformer(config.model, len(spur.class_names))
    prediction = model(
        prepared.state, prepared.colors, prepared.time, prepared.labels
    )
    loss = F.mse_loss(prediction, prepared.target_velocity)
    assert torch.isfinite(loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    data = torch.randn(2, 12, 3)
    noise = torch.randn_like(data)
    colors = torch.tensor([[0] * 7 + [1] * 5, [0, 1] * 6])
    result = _spur_match.match(
        data,
        noise,
        method="lsa",
        colors=colors,
        lsa_workers=1,
        return_details=True,
    )
    assert result.permutation is not None
    assert torch.equal(colors.gather(1, result.permutation), colors)

    unmatched_generator = make_generator(device, 23)
    expected_generator = make_generator(device, 23)
    expected_batch = spur.sample_batch(
        config.train.batch_size, generator=expected_generator
    )
    expected_noise = spur.sample_noise(
        config.train.batch_size, generator=expected_generator
    ).to(expected_batch["xya"].dtype)
    unmatched = prepare_flow_batch(
        spur,
        diffuser,
        config.train.batch_size,
        unmatched_generator,
        False,
        config.flow.lsa_workers,
    )
    expected_time = diffuser.sample_training_times(
        config.train.batch_size, device, expected_generator
    )
    expected_state, expected_velocity = diffuser.interpolate(
        expected_batch["xya"].float(), expected_noise, expected_time
    )
    assert torch.equal(unmatched.state, expected_state)
    assert torch.equal(unmatched.target_velocity, expected_velocity)

    generated, sample_colors, _ = reverse_sample(
        model, spur, diffuser, 1, 2, generator
    )
    assert generated.shape == (1, config.spur.num_ret_tiles, 3)
    assert torch.isfinite(generated).all()
    metric = lattice_loss(
        config.spur.symmetry, float(spur.side), generated, sample_colors
    )
    assert metric.ndim == 0 and torch.isfinite(metric)
    path = save_sample_svg(
        root / "generated.svg",
        generated[0],
        sample_colors[0],
        config.spur.symmetry,
        float(spur.side),
    )
    tree = ET.parse(path)
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    assert len(tree.findall(".//svg:polygon", namespace)) == config.spur.num_ret_tiles
    assert not tree.findall(".//svg:line", namespace)


def check_retention(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    identifier = "helm_test"
    for epoch in range(4):
        (root / f"{identifier}_e{epoch:03d}.pt").touch()
    retain_newest_and_best(root, identifier, newest_epoch=3, best_epoch=1)
    assert {path.name for path in root.glob("*.pt")} == {
        f"{identifier}_e001.pt",
        f"{identifier}_e003.pt",
    }


def run_command(arguments: list[str], environment: dict[str, str]) -> None:
    result = subprocess.run(
        [sys.executable, "-u", "train.py", *arguments],
        cwd=PROJECT_DIR,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if result.returncode:
        raise AssertionError(
            f"Fresh-process command failed ({result.returncode}):\n{result.stdout}"
        )


def write_config(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")


def newest_checkpoint(output: Path) -> tuple[Path, dict]:
    paths = list(output.glob("*/checkpoints/*_e*.pt"))
    assert paths
    loaded = [
        (path, torch.load(path, map_location="cpu", weights_only=False))
        for path in paths
    ]
    return max(loaded, key=lambda item: item[1]["epoch"])


def check_fresh_process_resume(root: Path) -> None:
    environment = os.environ.copy()
    environment["PENROSE_SPUR_PATH"] = str(PROJECT_DIR.parent / "PenroseSpur")
    output = root / "outputs"
    config_path = root / "first.yaml"
    write_config(config_path, smoke_values(output, epochs=1))
    run_command(["--config", str(config_path)], environment)
    first_path, first = newest_checkpoint(output)
    assert first["epoch"] == 0
    assert first["global_step"] == 1
    assert first["diffuser"] == {"time_schedule": "sin"}
    assert first["identifier"].startswith("helm_")
    assert first["wandb_run_name"] == "helm-hex12-16x1-sin_cc10"
    assert first["num_classes"] == 70
    assert set(first["rng"]) == {
        "python",
        "numpy",
        "torch_cpu",
        "torch_cuda",
        "training_generator",
        "sampling_generator",
    }
    svg_directory = Path(first["output_directory"]) / "svg"
    assert (svg_directory / f"{first['identifier']}_e000.svg").exists()

    migration_output = root / "migration-outputs"
    migration_config = root / "migration.yaml"
    write_config(
        migration_config,
        smoke_values(migration_output, epochs=2),
    )
    run_command(
        [
            "--init-weights",
            str(first_path),
            "--config",
            str(migration_config),
        ],
        environment,
    )
    _, migrated = newest_checkpoint(migration_output)
    assert migrated["epoch"] == 1
    assert migrated["global_step"] == 2
    assert migrated["optimization_phase_start_epoch"] == 1
    assert migrated["best_epoch"] == 1
    assert migrated["output_directory"] != first["output_directory"]
    assert migrated["wandb_run_id"] == first["wandb_run_id"]
    assert migrated["initialization"] == {
        "mode": "weights_only",
        "source_checkpoint": str(first_path),
        "source_identifier": first["identifier"],
        "source_epoch": 0,
        "source_global_step": 1,
        "source_geometry": "euclidean_angle",
        "training_geometry": "circular_shortest_angle",
    }

    run_command(
        [
            "--resume",
            str(first_path),
            "-t",
            "num_epochs=2",
            "-w",
            "run_name=helm-relaunch",
            "-w",
            "run_id=helm-relaunch",
        ],
        environment,
    )
    newest_path, resumed = newest_checkpoint(output)
    assert resumed["epoch"] == 1
    assert resumed["global_step"] == 2
    assert resumed["identifier"] == first["identifier"]
    assert resumed["output_directory"] == first["output_directory"]
    assert resumed["wandb_run_name"] == "helm-relaunch"
    assert resumed["wandb_run_id"] == "helm-relaunch"
    assert (svg_directory / f"{first['identifier']}_e001.svg").exists()
    assert 1 <= len(list(newest_path.parent.glob("*.pt"))) <= 2


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="penrose-helm-smoke-") as temporary:
        root = Path(temporary)
        check_config_and_model(root / "config")
        check_time_schedules()
        check_otfm_and_svg(root / "otfm")
        check_retention(root / "retention")
        check_fresh_process_resume(root / "resume")
    print("PenroseHelm smoke test passed")


if __name__ == "__main__":
    main()
