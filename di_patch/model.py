"""Legacy pairwise Brownian-dynamics model for active di-patch colloids.

This module preserves the interaction logic used to generate the original
512-particle reference result.  It contains direct screened pole-pole
repulsion, angular occlusion, inward osmotic drift, equatorial TPM attraction,
steric exclusion and Brownian noise.  It does not construct or superpose a
concentration field.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numba import njit


@dataclass(frozen=True)
class Parameters:
    """Reference physical and numerical parameters in reduced units."""

    particle_count: int = 512
    area_fraction: float = 0.58
    time_step: float = 2.2e-4
    total_steps: int = 180_000
    stored_frames: int = 501
    seed: int = 25

    sigma: float = 1.0
    core_stiffness: float = 340.0

    epsilon_tpm: float = 6.2
    attraction_minimum: float = 1.035
    attraction_width: float = 0.22
    attraction_cutoff: float = 1.72

    patch_half_angle_deg: float = 32.0
    activity_density: float = 2.5
    pole_offset: float = 0.34
    source_regularization: float = 0.20
    screening_length: float = 0.95
    active_cutoff: float = 2.55

    angular_sectors: int = 12
    blocking_margin: float = 0.16
    blocked_transmission: float = 0.07
    blocking_cutoff: float = 2.55

    osmotic_strength: float = 0.30
    osmotic_screening_length: float = 0.80
    osmotic_regularization: float = 0.48
    osmotic_cutoff: float = 2.55
    osmotic_occlusion_fraction: float = 0.65

    translational_diffusion: float = 0.0075
    rotational_diffusion: float = 0.014

    neighbour_skin: float = 0.32
    neighbour_rebuild_interval: int = 35
    field_update_interval: int = 5
    maximum_pairs_per_particle: int = 65

    premix_steps: int = 1_400
    premix_diffusion_multiplier: float = 3.0
    interaction_ramp_steps: int = 4_200

    @property
    def box_length(self) -> float:
        particle_area = math.pi * self.sigma**2 / 4.0
        return math.sqrt(
            self.particle_count * particle_area / self.area_fraction
        )

    @property
    def sample_every(self) -> int:
        if self.stored_frames < 2:
            raise ValueError("stored_frames must be at least 2")
        return max(1, self.total_steps // (self.stored_frames - 1))


@njit(cache=True)
def minimum_image(displacement: float, box_length: float) -> float:
    return displacement - box_length * np.rint(displacement / box_length)


@njit(cache=True)
def angular_power_from_half_angle(half_angle: float) -> float:
    return math.log(0.5) / math.log(math.cos(half_angle))


@njit(cache=True)
def angular_sector(dx: float, dy: float, sector_count: int) -> int:
    angle = math.atan2(dy, dx)
    if angle < 0.0:
        angle += 2.0 * math.pi
    index = int(angle / (2.0 * math.pi) * sector_count)
    return min(index, sector_count - 1)


@njit(cache=True)
def build_neighbour_pairs(
    positions: np.ndarray,
    box_length: float,
    cutoff: float,
    maximum_pairs: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Original periodic cell-list implementation."""

    particle_count = len(positions)
    cell_count = max(1, int(box_length / cutoff))
    cell_size = box_length / cell_count
    head = np.full(cell_count * cell_count, -1, np.int64)
    next_particle = np.full(particle_count, -1, np.int64)

    for index in range(particle_count):
        cell_x = int(positions[index, 0] / cell_size) % cell_count
        cell_y = int(positions[index, 1] / cell_size) % cell_count
        cell = cell_x + cell_count * cell_y
        next_particle[index] = head[cell]
        head[cell] = index

    pair_i = np.empty(maximum_pairs, np.int64)
    pair_j = np.empty(maximum_pairs, np.int64)
    pair_count = 0
    cutoff_squared = cutoff * cutoff

    for index in range(particle_count):
        cell_x = int(positions[index, 0] / cell_size) % cell_count
        cell_y = int(positions[index, 1] / cell_size) % cell_count
        for offset_x in (-1, 0, 1):
            for offset_y in (-1, 0, 1):
                neighbour_cell = (
                    (cell_x + offset_x) % cell_count
                    + cell_count * ((cell_y + offset_y) % cell_count)
                )
                neighbour = head[neighbour_cell]
                while neighbour != -1:
                    if neighbour > index:
                        dx = minimum_image(
                            positions[neighbour, 0] - positions[index, 0],
                            box_length,
                        )
                        dy = minimum_image(
                            positions[neighbour, 1] - positions[index, 1],
                            box_length,
                        )
                        if dx * dx + dy * dy <= cutoff_squared:
                            if pair_count >= maximum_pairs:
                                return pair_i, pair_j, -1
                            pair_i[pair_count] = index
                            pair_j[pair_count] = neighbour
                            pair_count += 1
                    neighbour = next_particle[neighbour]

    return pair_i[:pair_count], pair_j[:pair_count], pair_count


@njit(cache=True)
def integrate(
    particle_count: int,
    box_length: float,
    time_step: float,
    total_steps: int,
    sample_every: int,
    sigma: float,
    core_stiffness: float,
    epsilon_tpm: float,
    attraction_minimum: float,
    attraction_width: float,
    attraction_cutoff: float,
    patch_half_angle_deg: float,
    activity_density: float,
    pole_offset: float,
    source_regularization: float,
    screening_length: float,
    active_cutoff: float,
    angular_sectors: int,
    blocking_margin: float,
    blocked_transmission: float,
    blocking_cutoff: float,
    osmotic_strength: float,
    osmotic_screening_length: float,
    osmotic_regularization: float,
    osmotic_cutoff: float,
    osmotic_occlusion_fraction: float,
    translational_diffusion: float,
    rotational_diffusion: float,
    neighbour_skin: float,
    neighbour_rebuild_interval: int,
    field_update_interval: int,
    maximum_pairs_per_particle: int,
    premix_steps: int,
    premix_diffusion_multiplier: float,
    interaction_ramp_steps: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    """Integrate the original fixed-condition pairwise model."""

    np.random.seed(seed)

    grid_x = int(math.ceil(math.sqrt(particle_count)))
    grid_y = int(math.ceil(particle_count / grid_x))
    positions = np.zeros((particle_count, 2))
    index = 0
    for grid_row in range(grid_y):
        for grid_column in range(grid_x):
            if index >= particle_count:
                break
            positions[index, 0] = (
                (grid_column + 0.5 + 0.5 * (grid_row % 2))
                * box_length / grid_x
                + 0.02 * np.random.normal()
            ) % box_length
            positions[index, 1] = (
                (grid_row + 0.5) * box_length / grid_y
                + 0.02 * np.random.normal()
            ) % box_length
            index += 1

    orientations = np.random.random(particle_count) * math.pi
    half_angle = math.radians(patch_half_angle_deg)
    angular_power = angular_power_from_half_angle(half_angle)
    reference_area = 1.0 - math.cos(math.radians(25.0))
    base_source = (
        activity_density * (1.0 - math.cos(half_angle)) / reference_area
    )

    frame_count = total_steps // sample_every + 1
    frames = np.zeros((frame_count, particle_count, 3))
    diagnostics = np.zeros((frame_count, 4))
    frames[0, :, :2] = positions
    frames[0, :, 2] = orientations
    frame_index = 1

    list_cutoff = max(
        attraction_cutoff,
        active_cutoff,
        blocking_cutoff,
        osmotic_cutoff,
    ) + neighbour_skin
    maximum_pairs = particle_count * maximum_pairs_per_particle // 2
    pair_i, pair_j, pair_count = build_neighbour_pairs(
        positions, box_length, list_cutoff, maximum_pairs
    )
    if pair_count < 0:
        return frames[:1], diagnostics[:1], base_source, angular_power, -1

    active_velocity_x = np.zeros(particle_count)
    active_velocity_y = np.zeros(particle_count)
    active_torque = np.zeros(particle_count)
    active_cutoff_squared = active_cutoff**2
    blocking_cutoff_squared = blocking_cutoff**2
    osmotic_cutoff_squared = osmotic_cutoff**2

    for step in range(total_steps):
        if step % neighbour_rebuild_interval == 0:
            pair_i, pair_j, pair_count = build_neighbour_pairs(
                positions, box_length, list_cutoff, maximum_pairs
            )
            if pair_count < 0:
                return (
                    frames[:frame_index], diagnostics[:frame_index],
                    base_source, angular_power, -1,
                )

        cos_theta = np.cos(orientations)
        sin_theta = np.sin(orientations)
        if step < premix_steps:
            interaction_scale = 0.0
        else:
            interaction_scale = min(
                1.0,
                (step - premix_steps)
                / max(1.0, float(interaction_ramp_steps)),
            )

        if step % field_update_interval == 0:
            nearest_in_sector = np.full(
                (particle_count, angular_sectors), 1.0e12
            )
            for pair_index in range(pair_count):
                i = pair_i[pair_index]
                j = pair_j[pair_index]
                dx = minimum_image(positions[j, 0] - positions[i, 0], box_length)
                dy = minimum_image(positions[j, 1] - positions[i, 1], box_length)
                radius_squared = dx * dx + dy * dy
                if 1.0e-14 < radius_squared <= blocking_cutoff_squared:
                    radius = math.sqrt(radius_squared)
                    sector_i = angular_sector(dx, dy, angular_sectors)
                    sector_j = angular_sector(-dx, -dy, angular_sectors)
                    if radius < nearest_in_sector[i, sector_i]:
                        nearest_in_sector[i, sector_i] = radius
                    if radius < nearest_in_sector[j, sector_j]:
                        nearest_in_sector[j, sector_j] = radius

            active_velocity_x[:] = 0.0
            active_velocity_y[:] = 0.0
            active_torque[:] = 0.0

            if interaction_scale > 0.0:
                for pair_index in range(pair_count):
                    i = pair_i[pair_index]
                    j = pair_j[pair_index]
                    dx = minimum_image(
                        positions[j, 0] - positions[i, 0], box_length
                    )
                    dy = minimum_image(
                        positions[j, 1] - positions[i, 1], box_length
                    )
                    radius_squared = dx * dx + dy * dy
                    if radius_squared < 1.0e-14:
                        continue
                    radius = math.sqrt(radius_squared)
                    unit_x = dx / radius
                    unit_y = dy / radius

                    visibility_i_to_j = 1.0
                    visibility_j_to_i = 1.0
                    if radius_squared <= blocking_cutoff_squared:
                        sector_i = angular_sector(dx, dy, angular_sectors)
                        sector_j = angular_sector(-dx, -dy, angular_sectors)
                        if (
                            nearest_in_sector[i, sector_i] + blocking_margin
                            < radius
                        ):
                            visibility_i_to_j = blocked_transmission
                        if (
                            nearest_in_sector[j, sector_j] + blocking_margin
                            < radius
                        ):
                            visibility_j_to_i = blocked_transmission

                    pair_visibility = math.sqrt(
                        visibility_i_to_j * visibility_j_to_i
                    )

                    if radius_squared <= active_cutoff_squared:
                        for sign_i in (-1.0, 1.0):
                            lever_i_x = sign_i * pole_offset * cos_theta[i]
                            lever_i_y = sign_i * pole_offset * sin_theta[i]
                            for sign_j in (-1.0, 1.0):
                                lever_j_x = sign_j * pole_offset * cos_theta[j]
                                lever_j_y = sign_j * pole_offset * sin_theta[j]
                                source_dx = minimum_image(
                                    (positions[i, 0] + lever_i_x)
                                    - (positions[j, 0] + lever_j_x),
                                    box_length,
                                )
                                source_dy = minimum_image(
                                    (positions[i, 1] + lever_i_y)
                                    - (positions[j, 1] + lever_j_y),
                                    box_length,
                                )
                                source_radius_squared = (
                                    source_dx * source_dx
                                    + source_dy * source_dy
                                )
                                source_radius = math.sqrt(
                                    source_radius_squared + 1.0e-16
                                )
                                denominator = (
                                    source_radius_squared
                                    + source_regularization**2
                                ) ** 1.5
                                screening = math.exp(
                                    -max(
                                        0.0,
                                        source_radius - source_regularization,
                                    ) / screening_length
                                )
                                factor = (
                                    interaction_scale
                                    * base_source
                                    * pair_visibility
                                    * screening
                                    / denominator
                                )
                                velocity_x = factor * source_dx
                                velocity_y = factor * source_dy
                                active_velocity_x[i] += velocity_x
                                active_velocity_y[i] += velocity_y
                                active_velocity_x[j] -= velocity_x
                                active_velocity_y[j] -= velocity_y
                                active_torque[i] += (
                                    lever_i_x * velocity_y
                                    - lever_i_y * velocity_x
                                )
                                active_torque[j] += (
                                    lever_j_x * (-velocity_y)
                                    - lever_j_y * (-velocity_x)
                                )

                    if (
                        radius_squared <= osmotic_cutoff_squared
                        and osmotic_strength != 0.0
                    ):
                        screening = math.exp(
                            -max(0.0, radius - sigma)
                            / osmotic_screening_length
                        )
                        occlusion_factor = (
                            1.0
                            - osmotic_occlusion_fraction
                            * (1.0 - pair_visibility)
                        )
                        speed = (
                            interaction_scale
                            * osmotic_strength
                            * base_source
                            * occlusion_factor
                            * screening
                            / (radius_squared + osmotic_regularization**2)
                        )
                        active_velocity_x[i] -= speed * unit_x
                        active_velocity_y[i] -= speed * unit_y
                        active_velocity_x[j] += speed * unit_x
                        active_velocity_y[j] += speed * unit_y

        force_x = np.zeros(particle_count)
        force_y = np.zeros(particle_count)
        torque = np.zeros(particle_count)

        for pair_index in range(pair_count):
            i = pair_i[pair_index]
            j = pair_j[pair_index]
            dx = minimum_image(positions[j, 0] - positions[i, 0], box_length)
            dy = minimum_image(positions[j, 1] - positions[i, 1], box_length)
            radius_squared = dx * dx + dy * dy
            if radius_squared < 1.0e-14:
                continue
            radius = math.sqrt(radius_squared)
            unit_x = dx / radius
            unit_y = dy / radius

            if radius < sigma:
                magnitude = core_stiffness * (sigma - radius)
                force_x[i] -= magnitude * unit_x
                force_y[i] -= magnitude * unit_y
                force_x[j] += magnitude * unit_x
                force_y[j] += magnitude * unit_y

            if interaction_scale > 0.0 and radius < attraction_cutoff:
                bond_angle = math.atan2(dy, dx)
                delta_i = orientations[i] - bond_angle
                delta_j = orientations[j] - bond_angle
                cosine_i = math.cos(delta_i)
                cosine_j = math.cos(delta_j)
                polar_i = abs(cosine_i) ** angular_power
                polar_j = abs(cosine_j) ** angular_power
                tpm_i = 1.0 - polar_i
                tpm_j = 1.0 - polar_j
                radial = math.exp(
                    -0.5
                    * ((radius - attraction_minimum) / attraction_width) ** 2
                )
                radial_derivative = (
                    epsilon_tpm
                    * interaction_scale
                    * (radius - attraction_minimum)
                    / attraction_width**2
                    * radial
                    * tpm_i
                    * tpm_j
                )
                force_x[i] += radial_derivative * unit_x
                force_y[i] += radial_derivative * unit_y
                force_x[j] -= radial_derivative * unit_x
                force_y[j] -= radial_derivative * unit_y

                derivative_i = (
                    -angular_power
                    * abs(cosine_i) ** (angular_power - 1.0)
                    * np.sign(cosine_i)
                    * math.sin(delta_i)
                )
                derivative_j = (
                    -angular_power
                    * abs(cosine_j) ** (angular_power - 1.0)
                    * np.sign(cosine_j)
                    * math.sin(delta_j)
                )
                torque[i] += (
                    epsilon_tpm * interaction_scale * radial
                    * (-derivative_i) * tpm_j
                )
                torque[j] += (
                    epsilon_tpm * interaction_scale * radial
                    * (-derivative_j) * tpm_i
                )

        premix_multiplier = (
            premix_diffusion_multiplier if step < premix_steps else 1.0
        )
        noise_t = math.sqrt(
            2.0 * translational_diffusion * premix_multiplier * time_step
        )
        noise_r = math.sqrt(
            2.0 * rotational_diffusion * premix_multiplier * time_step
        )

        for i in range(particle_count):
            positions[i, 0] = (
                positions[i, 0]
                + (force_x[i] + active_velocity_x[i]) * time_step
                + noise_t * np.random.normal()
            ) % box_length
            positions[i, 1] = (
                positions[i, 1]
                + (force_y[i] + active_velocity_y[i]) * time_step
                + noise_t * np.random.normal()
            ) % box_length
            orientations[i] = (
                orientations[i]
                + (torque[i] + active_torque[i]) * time_step
                + noise_r * np.random.normal()
            ) % math.pi

        if (step + 1) % sample_every == 0:
            frames[frame_index, :, :2] = positions
            frames[frame_index, :, 2] = orientations
            diagnostics[frame_index, 0] = step + 1
            diagnostics[frame_index, 1] = interaction_scale
            diagnostics[frame_index, 2] = np.mean(
                np.sqrt(active_velocity_x**2 + active_velocity_y**2)
            )
            diagnostics[frame_index, 3] = pair_count
            frame_index += 1

    return frames, diagnostics, base_source, angular_power, pair_count


def run_simulation(
    parameters: Parameters,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    return integrate(
        parameters.particle_count,
        parameters.box_length,
        parameters.time_step,
        parameters.total_steps,
        parameters.sample_every,
        parameters.sigma,
        parameters.core_stiffness,
        parameters.epsilon_tpm,
        parameters.attraction_minimum,
        parameters.attraction_width,
        parameters.attraction_cutoff,
        parameters.patch_half_angle_deg,
        parameters.activity_density,
        parameters.pole_offset,
        parameters.source_regularization,
        parameters.screening_length,
        parameters.active_cutoff,
        parameters.angular_sectors,
        parameters.blocking_margin,
        parameters.blocked_transmission,
        parameters.blocking_cutoff,
        parameters.osmotic_strength,
        parameters.osmotic_screening_length,
        parameters.osmotic_regularization,
        parameters.osmotic_cutoff,
        parameters.osmotic_occlusion_fraction,
        parameters.translational_diffusion,
        parameters.rotational_diffusion,
        parameters.neighbour_skin,
        parameters.neighbour_rebuild_interval,
        parameters.field_update_interval,
        parameters.maximum_pairs_per_particle,
        parameters.premix_steps,
        parameters.premix_diffusion_multiplier,
        parameters.interaction_ramp_steps,
        parameters.seed,
    )
