"""Post-processing for contact topology and rearrangement."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .model import Parameters, minimum_image


CONTACT_CUTOFF = 1.38


def contact_adjacency(frame: np.ndarray, box_length: float) -> np.ndarray:
    """Distance-based near-contact graph used only after integration."""

    positions = frame[:, :2]
    count = len(frame)
    adjacency = np.zeros((count, count), dtype=bool)
    cutoff_squared = CONTACT_CUTOFF**2
    for i in range(count - 1):
        for j in range(i + 1, count):
            dx = float(minimum_image(positions[j, 0] - positions[i, 0], box_length))
            dy = float(minimum_image(positions[j, 1] - positions[i, 1], box_length))
            if dx * dx + dy * dy < cutoff_squared:
                adjacency[i, j] = True
                adjacency[j, i] = True
    return adjacency


def local_open_order_mask(
    frame: np.ndarray, adjacency: np.ndarray, box_length: float
) -> np.ndarray:
    """Original four-neighbour, two-triangle angular classifier."""

    positions = frame[:, :2]
    mask = np.zeros(len(frame), dtype=bool)
    target_gaps = np.array([60.0, 60.0, 120.0, 120.0])
    for i in range(len(frame)):
        neighbours = np.flatnonzero(adjacency[i])
        if len(neighbours) != 4:
            continue

        local_triangles = 0
        for first in range(4):
            for second in range(first + 1, 4):
                if adjacency[neighbours[first], neighbours[second]]:
                    local_triangles += 1
        if local_triangles != 2:
            continue

        angles = []
        for neighbour in neighbours:
            dx = float(minimum_image(
                positions[neighbour, 0] - positions[i, 0], box_length
            ))
            dy = float(minimum_image(
                positions[neighbour, 1] - positions[i, 1], box_length
            ))
            angles.append(math.atan2(dy, dx))
        angles = np.sort(np.asarray(angles))
        gaps = np.diff(np.r_[angles, angles[0] + 2.0 * math.pi])
        if np.max(np.abs(np.sort(np.degrees(gaps)) - target_gaps)) < 30.0:
            mask[i] = True
    return mask


def triangle_count(adjacency: np.ndarray) -> int:
    """Number of unique three-cycles in an undirected graph."""

    count = 0
    for i in range(len(adjacency) - 2):
        for j in range(i + 1, len(adjacency) - 1):
            if not adjacency[i, j]:
                continue
            for k in range(j + 1, len(adjacency)):
                if adjacency[i, k] and adjacency[j, k]:
                    count += 1
    return count


def canonical_cycle(cycle: Sequence[int]) -> tuple[int, ...]:
    cycle = list(cycle)
    alternatives: list[tuple[int, ...]] = []
    for ordering in (cycle, list(reversed(cycle))):
        for shift in range(len(cycle)):
            alternatives.append(tuple(ordering[shift:] + ordering[:shift]))
    return min(alternatives)


def unwrap_cycle(
    cycle: Sequence[int], positions: np.ndarray, box_length: float
) -> np.ndarray:
    points = [positions[cycle[0]].copy()]
    for index in range(1, len(cycle)):
        previous = cycle[index - 1]
        current = cycle[index]
        dx = float(minimum_image(
            positions[current, 0] - positions[previous, 0], box_length
        ))
        dy = float(minimum_image(
            positions[current, 1] - positions[previous, 1], box_length
        ))
        points.append(points[-1] + np.array([dx, dy]))
    return np.asarray(points)


def _points_in_convex_polygon(
    test_points: np.ndarray, polygon: np.ndarray
) -> np.ndarray:
    """Mask points lying inside or on a convex polygon."""

    edges = np.roll(polygon, -1, axis=0) - polygon
    offsets = test_points[:, None, :] - polygon[None, :, :]
    crosses = (
        edges[None, :, 0] * offsets[:, :, 1]
        - edges[None, :, 1] * offsets[:, :, 0]
    )
    tolerance = 1.0e-10
    return np.all(crosses >= -tolerance, axis=1) | np.all(
        crosses <= tolerance, axis=1
    )


def strict_hexagons(
    frame: np.ndarray, adjacency: np.ndarray, box_length: float
) -> dict[tuple[int, ...], tuple[int, ...]]:
    """Empty, chordless, convex six-cycles with contact-scale edges.

    This is a descriptive geometric diagnostic, not a force or target reward.
    """

    positions = frame[:, :2]
    neighbours = [np.flatnonzero(row).tolist() for row in adjacency]
    accepted: dict[tuple[int, ...], tuple[int, ...]] = {}

    for start in range(len(frame)):
        stack: list[tuple[int, list[int]]] = [(start, [start])]
        while stack:
            node, path = stack.pop()
            if len(path) == 6:
                if not adjacency[node, start]:
                    continue
                key = canonical_cycle(path)
                if key in accepted:
                    continue

                chordless = True
                for a in range(6):
                    for b in range(a + 1, 6):
                        adjacent_in_cycle = ((a - b) % 6) in (1, 5)
                        if not adjacent_in_cycle and adjacency[path[a], path[b]]:
                            chordless = False
                if not chordless:
                    continue

                points = unwrap_cycle(path, positions, box_length)
                edges = np.roll(points, -1, axis=0) - points
                edges[-1] = np.array([
                    minimum_image(
                        positions[path[0], 0] - positions[path[-1], 0], box_length
                    ),
                    minimum_image(
                        positions[path[0], 1] - positions[path[-1], 1], box_length
                    ),
                ])
                lengths = np.linalg.norm(edges, axis=1)
                if np.min(lengths) < 0.85 or np.max(lengths) > 1.48:
                    continue

                crosses = np.array([
                    edges[k, 0] * edges[(k + 1) % 6, 1]
                    - edges[k, 1] * edges[(k + 1) % 6, 0]
                    for k in range(6)
                ])
                if not (np.all(crosses > 0.0) or np.all(crosses < 0.0)):
                    continue

                turning = []
                for k in range(6):
                    edge_a = edges[k] / np.linalg.norm(edges[k])
                    edge_b = edges[(k + 1) % 6] / np.linalg.norm(edges[(k + 1) % 6])
                    turning.append(math.degrees(math.acos(
                        np.clip(np.dot(edge_a, edge_b), -1.0, 1.0)
                    )))
                if np.max(np.abs(np.asarray(turning) - 60.0)) > 30.0:
                    continue

                area = 0.5 * abs(
                    np.dot(points[:, 0], np.roll(points[:, 1], -1))
                    - np.dot(points[:, 1], np.roll(points[:, 0], -1))
                )
                if not 1.5 < area < 4.6:
                    continue

                relative = positions - positions[path[0]]
                relative -= box_length * np.rint(relative / box_length)
                images = points[0] + relative
                candidate_mask = np.ones(len(frame), dtype=bool)
                candidate_mask[path] = False
                occupied = np.any(_points_in_convex_polygon(
                    images[candidate_mask], points
                ))
                if not occupied:
                    accepted[key] = tuple(path)
                continue

            for neighbour in neighbours[node]:
                if neighbour == start or neighbour in path or neighbour < start:
                    continue
                stack.append((neighbour, path + [neighbour]))

    return accepted


def connected_components(adjacency: np.ndarray) -> list[set[int]]:
    visited = np.zeros(len(adjacency), dtype=bool)
    components: list[set[int]] = []
    for start in range(len(adjacency)):
        if visited[start]:
            continue
        component: set[int] = set()
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            component.add(node)
            for neighbour in np.flatnonzero(adjacency[node]):
                if not visited[neighbour]:
                    visited[neighbour] = True
                    stack.append(int(neighbour))
        components.append(component)
    return components


def frame_metrics(
    frame: np.ndarray, parameters: Parameters
) -> tuple[
    dict[str, float],
    np.ndarray,
    np.ndarray,
    dict[tuple[int, ...], tuple[int, ...]],
]:
    adjacency = contact_adjacency(frame, parameters.box_length)
    degree = adjacency.sum(axis=1)
    open_order = local_open_order_mask(
        frame, adjacency, parameters.box_length
    )
    hexagons = strict_hexagons(frame, adjacency, parameters.box_length)
    open_adjacency = adjacency & open_order[:, None] & open_order[None, :]
    components = connected_components(open_adjacency)
    largest_domain = max(
        (len(item) for item in components if any(open_order[list(item)])),
        default=0,
    )
    return {
        "local_open_order_fraction": float(np.mean(open_order)),
        "mean_coordination": float(np.mean(degree)),
        "four_coordination_fraction": float(np.mean(degree == 4)),
        "overcoordination_fraction": float(np.mean(degree > 4)),
        "triangle_count": int(triangle_count(adjacency)),
        "strict_hexagon_count": int(len(hexagons)),
        "largest_open_order_domain_fraction": float(
            largest_domain / len(frame)
        ),
    }, adjacency, open_order, hexagons


def edge_set(adjacency: np.ndarray) -> set[tuple[int, int]]:
    return {
        (i, j)
        for i in range(len(adjacency) - 1)
        for j in range(i + 1, len(adjacency))
        if adjacency[i, j]
    }


def analyse_trajectory(
    frames: np.ndarray, parameters: Parameters
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Frame observables plus late contact and pore persistence."""

    records: list[dict[str, float]] = []
    cached: list[
        tuple[np.ndarray, np.ndarray, set[tuple[int, ...]]]
    ] = []
    initial_adjacency = contact_adjacency(frames[0], parameters.box_length)
    initial_edges = edge_set(initial_adjacency)
    cumulative_displacement = np.zeros((len(frames[0]), 2))
    previous = frames[0, :, :2].copy()

    for frame_index, frame in enumerate(frames):
        metrics, adjacency, open_order, hexagons = frame_metrics(
            frame, parameters
        )
        if frame_index:
            displacement = frame[:, :2] - previous
            displacement -= parameters.box_length * np.rint(
                displacement / parameters.box_length
            )
            cumulative_displacement += displacement
            previous = frame[:, :2].copy()
        current_edges = edge_set(adjacency)
        metrics.update({
            "mean_squared_displacement": float(np.mean(
                np.sum(cumulative_displacement**2, axis=1)
            )),
            "initial_contact_retention_fraction": (
                len(initial_edges & current_edges) / len(initial_edges)
                if initial_edges else 0.0
            ),
            "new_contact_fraction": (
                len(current_edges - initial_edges) / len(current_edges)
                if current_edges else 0.0
            ),
            "frame": frame_index,
            "step": frame_index * parameters.sample_every,
        })
        records.append(metrics)
        cached.append((adjacency, open_order, set(hexagons)))

    start = 2 * len(frames) // 3
    pore_retention: list[float] = []
    core_retention: list[float] = []
    edge_retention: list[float] = []
    for index in range(start, len(frames) - 1):
        adjacency, open_order, pores = cached[index]
        adjacency_next, _, pores_next = cached[index + 1]
        edges = edge_set(adjacency)
        edges_next = edge_set(adjacency_next)
        if pores:
            pore_retention.append(len(pores & pores_next) / len(pores))

        if pores:
            core_nodes = set().union(*[set(cycle) for cycle in pores])
        else:
            core_nodes = set(np.flatnonzero(open_order).tolist())
        core_edges = {
            edge for edge in edges
            if edge[0] in core_nodes and edge[1] in core_nodes
        }
        boundary_edges = edges - core_edges
        if core_edges:
            core_retention.append(
                len(core_edges & edges_next) / len(core_edges)
            )
        if boundary_edges:
            edge_retention.append(
                len(boundary_edges & edges_next) / len(boundary_edges)
            )

    dynamic = {
        "late_hexagon_frame_persistence": (
            float(np.mean(pore_retention)) if pore_retention else float("nan")
        ),
        "late_core_bond_retention": (
            float(np.mean(core_retention))
            if core_retention else float("nan")
        ),
        "late_edge_bond_retention": (
            float(np.mean(edge_retention))
            if edge_retention else float("nan")
        ),
        "late_edge_bond_turnover": (
            1.0 - float(np.mean(edge_retention))
            if edge_retention else float("nan")
        ),
    }
    return records, dynamic
