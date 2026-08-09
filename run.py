#!/usr/bin/env python3
"""Run the original fixed-condition pairwise di-patch model."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time

import numpy as np

from di_patch.analysis import analyse_trajectory
from di_patch.model import Parameters, run_simulation
from di_patch.visualize import (
    save_gif,
    save_history,
    save_orientation_zoom,
    save_snapshot,
)


REFERENCE = Parameters()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Legacy pairwise Brownian dynamics used for the original "
            "open-network reference result."
        )
    )
    parser.add_argument("--particles", type=int, default=REFERENCE.particle_count)
    parser.add_argument("--phi", type=float, default=REFERENCE.area_fraction)
    parser.add_argument("--steps", type=int, default=REFERENCE.total_steps)
    parser.add_argument("--frames", type=int, default=REFERENCE.stored_frames)
    parser.add_argument("--seed", type=int, default=REFERENCE.seed)
    parser.add_argument("--epsilon-tpm", type=float, default=REFERENCE.epsilon_tpm)
    parser.add_argument(
        "--activity-density", type=float,
        default=REFERENCE.activity_density,
    )
    parser.add_argument(
        "--osmotic-strength", type=float,
        default=REFERENCE.osmotic_strength,
    )
    parser.add_argument(
        "--blocked-transmission", type=float,
        default=REFERENCE.blocked_transmission,
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/reference")
    )
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--gif-frames", type=int, default=101)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--save-trajectory", action="store_true")
    parser.add_argument(
        "--quick", action="store_true",
        help="64-particle, 1,200-step software smoke test.",
    )
    return parser.parse_args()


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_records(records: list[dict[str, float]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    arguments = parse_arguments()
    parameters = Parameters(
        particle_count=arguments.particles,
        area_fraction=arguments.phi,
        total_steps=arguments.steps,
        stored_frames=arguments.frames,
        seed=arguments.seed,
        epsilon_tpm=arguments.epsilon_tpm,
        activity_density=arguments.activity_density,
        osmotic_strength=arguments.osmotic_strength,
        blocked_transmission=arguments.blocked_transmission,
    )
    if arguments.quick:
        parameters = replace(
            parameters,
            particle_count=64,
            area_fraction=0.50,
            total_steps=1_200,
            stored_frames=13,
            premix_steps=100,
            interaction_ramp_steps=250,
            neighbour_rebuild_interval=20,
            field_update_interval=4,
            maximum_pairs_per_particle=80,
        )

    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    print("Running legacy pairwise di-patch Brownian dynamics")
    print(
        f"  N={parameters.particle_count}, phi={parameters.area_fraction}, "
        f"steps={parameters.total_steps}, seed={parameters.seed}"
    )

    start = time.perf_counter()
    frames, diagnostics, base_source, angular_power, pair_count = (
        run_simulation(parameters)
    )
    runtime = time.perf_counter() - start
    if pair_count < 0:
        raise RuntimeError("Neighbour-pair buffer overflow")

    records, dynamic = analyse_trajectory(frames, parameters)
    summary = json_safe({
        "model_scope": (
            "Original reduced-unit pairwise model: screened pole-pole "
            "repulsion, angular occlusion, inward osmotic drift and "
            "equatorial TPM attraction."
        ),
        "parameters": {
            **asdict(parameters),
            "box_length": parameters.box_length,
            "sample_every": parameters.sample_every,
            "base_source": base_source,
            "angular_power": angular_power,
            "final_neighbour_pair_count": int(pair_count),
        },
        "runtime_seconds": runtime,
        "diagnostic_columns": [
            "step", "interaction_scale", "mean_active_speed",
            "neighbour_pair_count",
        ],
        "initial_metrics": records[0],
        "final_metrics": records[-1],
        "dynamic_metrics": dynamic,
    })
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    write_records(records, output / "frame_metrics.csv")
    save_snapshot(
        frames[0], parameters, output / "initial_snapshot.png",
        "Initial orientation-disordered state", highlight_hexagons=False,
    )
    save_snapshot(
        frames[-1], parameters, output / "final_snapshot.png",
        "Final fixed-condition cooperative network",
    )
    save_orientation_zoom(
        frames[-1], parameters, output / "orientation_zoom.png"
    )
    save_history(records, output / "history.png")
    if arguments.save_trajectory:
        np.savez_compressed(
            output / "trajectory.npz",
            frames=frames,
            diagnostics=diagnostics,
        )
    if arguments.gif:
        print("Rendering GIF...")
        save_gif(
            frames, parameters, output / "evolution.gif",
            maximum_frames=arguments.gif_frames, fps=arguments.fps,
        )

    print("Final metrics")
    for key, value in records[-1].items():
        if key not in {"frame", "step"}:
            print(f"  {key}: {value}")
    print("Late-time stability")
    for key, value in dynamic.items():
        print(f"  {key}: {value}")
    print(f"Runtime: {runtime:.2f} s")
    print(f"Outputs: {output.resolve()}")


if __name__ == "__main__":
    main()
