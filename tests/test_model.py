"""Regression tests for the preserved legacy pairwise model."""

from __future__ import annotations

from dataclasses import replace
import inspect
import math
import unittest

import numpy as np

from di_patch.analysis import contact_adjacency, strict_hexagons
from di_patch.model import (
    Parameters,
    angular_power_from_half_angle,
    angular_sector,
    build_neighbour_pairs,
    integrate,
    run_simulation,
)


class ModelTests(unittest.TestCase):
    def test_reference_parameters_match_archived_run(self):
        parameters = Parameters()
        self.assertEqual(parameters.particle_count, 512)
        self.assertEqual(parameters.area_fraction, 0.58)
        self.assertEqual(parameters.total_steps, 180_000)
        self.assertEqual(parameters.stored_frames, 501)
        self.assertEqual(parameters.seed, 25)
        self.assertEqual(parameters.epsilon_tpm, 6.2)
        self.assertEqual(parameters.activity_density, 2.5)
        self.assertEqual(parameters.osmotic_strength, 0.30)

    def test_patch_exponent_has_half_height_at_half_angle(self):
        half_angle = math.radians(32.0)
        exponent = angular_power_from_half_angle(half_angle)
        self.assertAlmostEqual(abs(math.cos(half_angle)) ** exponent, 0.5)

    def test_angular_sector_wraps_periodically(self):
        self.assertEqual(angular_sector(1.0, 0.0, 12), 0)
        self.assertEqual(angular_sector(0.0, 1.0, 12), 3)
        self.assertEqual(angular_sector(-1.0, 0.0, 12), 6)
        self.assertEqual(angular_sector(0.0, -1.0, 12), 9)

    def test_standard_cell_list_contains_unique_pairs(self):
        positions = np.array([
            [0.5, 0.5], [1.5, 0.5], [6.5, 6.5], [7.5, 6.5]
        ])
        pair_i, pair_j, count = build_neighbour_pairs(
            positions, 12.0, 2.8, 40
        )
        pairs = list(zip(pair_i[:count].tolist(), pair_j[:count].tolist()))
        self.assertEqual(count, len(set(pairs)))
        self.assertTrue(all(i < j for i, j in pairs))

    def test_hexagon_detector_requires_an_empty_interior(self):
        angles = np.arange(6) * (math.pi / 3.0)
        ring = np.column_stack((
            5.0 + np.cos(angles),
            5.0 + np.sin(angles),
            np.zeros(6),
        ))
        empty_adjacency = contact_adjacency(ring, 12.0)
        self.assertEqual(len(strict_hexagons(ring, empty_adjacency, 12.0)), 1)

        occupied = np.vstack((ring, np.array([[5.0, 5.0, 0.0]])))
        occupied_adjacency = contact_adjacency(occupied, 12.0)
        self.assertEqual(
            len(strict_hexagons(occupied, occupied_adjacency, 12.0)), 0
        )

    def test_integrator_has_no_structural_feedback_or_summed_field(self):
        source = inspect.getsource(integrate.py_func).lower()
        for forbidden in (
            "kagome", "hexagon", "triangle", "coordination",
            "concentration", "source_scale", "mobility_factor",
        ):
            self.assertNotIn(forbidden, source)

    def test_short_run_is_deterministic(self):
        parameters = replace(
            Parameters(), particle_count=64, area_fraction=0.50,
            total_steps=20, stored_frames=3, seed=17,
            premix_steps=2, interaction_ramp_steps=4,
            neighbour_rebuild_interval=5, field_update_interval=2,
            maximum_pairs_per_particle=80,
        )
        first = run_simulation(parameters)[0]
        second = run_simulation(parameters)[0]
        np.testing.assert_allclose(first, second)
        self.assertTrue(np.all(first[:, :, 2] >= 0.0))
        self.assertTrue(np.all(first[:, :, 2] < math.pi))


if __name__ == "__main__":
    unittest.main()
