"""Visualization matching the original reference run."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon
import numpy as np

from .analysis import frame_metrics, unwrap_cycle
from .model import Parameters, minimum_image


def draw_particle(
    axis: plt.Axes,
    x: float,
    y: float,
    theta: float,
    parameters: Parameters,
    local_open_order: bool,
    show_poles: bool = False,
) -> None:
    face = "#DDEBF7" if local_open_order else "#FAFAFA"
    edge = "#24506A" if local_open_order else "#4C4C4C"
    width = 0.65 if local_open_order else 0.30
    axis.add_patch(Circle(
        (x, y), 0.5 * parameters.sigma,
        facecolor=face, edgecolor=edge, linewidth=width, zorder=2,
    ))
    if not show_poles:
        return

    direction_x = math.cos(theta)
    direction_y = math.sin(theta)
    axis.plot(
        [x - 0.31 * direction_x, x + 0.31 * direction_x],
        [y - 0.31 * direction_y, y + 0.31 * direction_y],
        color="#C15B36", linewidth=0.55, zorder=3,
    )
    for sign in (-1.0, 1.0):
        centre = (
            x + sign * parameters.pole_offset * direction_x,
            y + sign * parameters.pole_offset * direction_y,
        )
        axis.add_patch(Circle(
            centre, 0.15 * parameters.sigma,
            facecolor="#E9A17B", edgecolor="#9D3D20",
            linewidth=0.35, zorder=3,
        ))


def draw_frame(
    axis: plt.Axes,
    frame: np.ndarray,
    parameters: Parameters,
    title: str,
    highlight_hexagons: bool = True,
    show_poles: bool = False,
) -> None:
    metrics, adjacency, open_order, hexagons = frame_metrics(
        frame, parameters
    )
    positions = frame[:, :2]

    for i in range(len(frame) - 1):
        for j in range(i + 1, len(frame)):
            if not adjacency[i, j]:
                continue
            dx = float(minimum_image(
                positions[j, 0] - positions[i, 0], parameters.box_length
            ))
            dy = float(minimum_image(
                positions[j, 1] - positions[i, 1], parameters.box_length
            ))
            end = positions[i] + np.array([dx, dy])
            if np.all((end >= 0.0) & (end <= parameters.box_length)):
                axis.plot(
                    [positions[i, 0], end[0]],
                    [positions[i, 1], end[1]],
                    color="#87939A", linewidth=0.35,
                    linestyle="-" if open_order[i] and open_order[j] else "--",
                    zorder=0,
                )

    if highlight_hexagons:
        for cycle in hexagons.values():
            points = unwrap_cycle(cycle, positions, parameters.box_length)
            if np.all((points >= 0.0) & (points <= parameters.box_length)):
                axis.add_patch(Polygon(
                    points, closed=True, facecolor="#F3C677",
                    edgecolor="#B26A00", alpha=0.25,
                    linewidth=0.85, zorder=-1,
                ))

    for index, (x, y, theta) in enumerate(frame):
        draw_particle(
            axis, float(x), float(y), float(theta), parameters,
            bool(open_order[index]), show_poles=show_poles,
        )

    axis.set_xlim(0.0, parameters.box_length)
    axis.set_ylim(0.0, parameters.box_length)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(
        title + "\n"
        + f"local open order={metrics['local_open_order_fraction']:.3f}, "
        + "largest domain="
        + f"{metrics['largest_open_order_domain_fraction']:.3f}, "
        + f"hexagons={metrics['strict_hexagon_count']}"
    )


def save_snapshot(
    frame: np.ndarray,
    parameters: Parameters,
    path: Path,
    title: str,
    highlight_hexagons: bool = True,
) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 8.5))
    draw_frame(
        axis, frame, parameters, title,
        highlight_hexagons=highlight_hexagons,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=190)
    plt.close(figure)


def save_orientation_zoom(
    frame: np.ndarray, parameters: Parameters, path: Path
) -> None:
    metrics, adjacency, open_order, hexagons = frame_metrics(
        frame, parameters
    )
    positions = frame[:, :2]
    if np.any(open_order):
        centre = positions[int(np.flatnonzero(open_order)[0])]
    else:
        centre = np.array([0.5 * parameters.box_length] * 2)
    window = min(7.0, 0.55 * parameters.box_length)
    unwrapped = np.zeros_like(positions)
    for index in range(len(positions)):
        unwrapped[index, 0] = centre[0] + minimum_image(
            positions[index, 0] - centre[0], parameters.box_length
        )
        unwrapped[index, 1] = centre[1] + minimum_image(
            positions[index, 1] - centre[1], parameters.box_length
        )
    visible = (
        (np.abs(unwrapped[:, 0] - centre[0])
         <= 0.5 * window + parameters.sigma)
        & (np.abs(unwrapped[:, 1] - centre[1])
           <= 0.5 * window + parameters.sigma)
    )

    figure, axis = plt.subplots(figsize=(7.2, 7.2))
    for i in range(len(frame) - 1):
        if not visible[i]:
            continue
        for j in range(i + 1, len(frame)):
            if adjacency[i, j] and visible[j]:
                axis.plot(
                    [unwrapped[i, 0], unwrapped[j, 0]],
                    [unwrapped[i, 1], unwrapped[j, 1]],
                    color="#87939A", linewidth=0.55, zorder=0,
                )
    for cycle in hexagons.values():
        if all(visible[node] for node in cycle):
            axis.add_patch(Polygon(
                unwrapped[np.asarray(cycle)], closed=True,
                facecolor="#F3C677", edgecolor="#B26A00",
                alpha=0.25, linewidth=0.90, zorder=0,
            ))
    for index in np.flatnonzero(visible):
        draw_particle(
            axis, float(unwrapped[index, 0]), float(unwrapped[index, 1]),
            float(frame[index, 2]), parameters, bool(open_order[index]),
            show_poles=True,
        )
    half = 0.5 * window
    axis.set_xlim(centre[0] - half, centre[0] + half)
    axis.set_ylim(centre[1] - half, centre[1] + half)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(
        "Local orientation and explicit di-patch geometry\n"
        f"local open order={metrics['local_open_order_fraction']:.3f}"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=190)
    plt.close(figure)


def save_history(records: list[dict[str, float]], path: Path) -> None:
    steps = [row["step"] for row in records]
    figure, axes = plt.subplots(2, 1, figsize=(7.5, 7.2), sharex=True)
    axes[0].plot(
        steps, [row["local_open_order_fraction"] for row in records],
        label="local open-order fraction",
    )
    axes[0].plot(
        steps,
        [row["largest_open_order_domain_fraction"] for row in records],
        label="largest open-order domain",
    )
    axes[0].plot(
        steps, [row["four_coordination_fraction"] for row in records],
        label="four-coordination fraction",
    )
    axes[0].set_ylabel("fraction")
    axes[0].legend(frameon=False)
    axes[1].plot(
        steps, [row["strict_hexagon_count"] for row in records]
    )
    axes[1].set_xlabel("integration step")
    axes[1].set_ylabel("strict six-member holes")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_gif(
    frames: np.ndarray,
    parameters: Parameters,
    path: Path,
    maximum_frames: int = 101,
    fps: int = 15,
) -> None:
    indices = np.unique(np.linspace(
        0, len(frames) - 1,
        min(maximum_frames, len(frames)), dtype=int,
    ))
    figure, axis = plt.subplots(figsize=(7.2, 7.2))

    def update(animation_index: int):
        axis.clear()
        frame_index = int(indices[animation_index])
        draw_frame(
            axis, frames[frame_index], parameters,
            f"Fixed-condition di-patch assembly - frame {frame_index}",
        )
        return []

    animation = FuncAnimation(
        figure, update, frames=len(indices),
        interval=1000 / fps, blit=False,
    )
    animation.save(path, writer=PillowWriter(fps=fps), dpi=100)
    plt.close(figure)
