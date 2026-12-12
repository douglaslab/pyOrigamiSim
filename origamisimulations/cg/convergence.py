"""Reference-free aligned-block observables for live Langevin stopping."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


def box_matrix(box: Sequence[float]) -> np.ndarray:
    """Return HOOMD triclinic box vectors as matrix columns."""
    values = np.asarray(box, dtype=np.float64)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("aligned-block stopping requires a finite six-value box")
    lx, ly, lz, xy, xz, yz = values
    if min(lx, ly, lz) <= 0:
        raise ValueError("aligned-block stopping requires positive box lengths")
    return np.asarray(
        [
            [lx, xy * ly, xz * lz],
            [0.0, ly, yz * lz],
            [0.0, 0.0, lz],
        ],
        dtype=np.float64,
    )


def _minimum_image(
    displacements: np.ndarray, matrix: np.ndarray, inverse: np.ndarray
) -> np.ndarray:
    fractional = np.asarray(displacements, dtype=np.float64) @ inverse.T
    fractional -= np.rint(fractional)
    return fractional @ matrix.T


@dataclass(frozen=True)
class TopologyUnwrapper:
    """Reconstruct periodic coordinates along the snapshot bond graph."""

    particles: int
    roots: np.ndarray
    levels: tuple[tuple[np.ndarray, np.ndarray], ...]
    components: tuple[np.ndarray, ...]

    @classmethod
    def from_snapshot(cls, snapshot: Any) -> "TopologyUnwrapper":
        particles = int(snapshot.particles.N)
        if particles < 1:
            raise ValueError("cannot unwrap an empty snapshot")
        groups = np.asarray(snapshot.bonds.group, dtype=np.int64)
        if groups.size == 0:
            groups = np.empty((0, 2), dtype=np.int64)
        if groups.ndim != 2 or groups.shape[1] != 2:
            raise ValueError("snapshot bond groups must have shape [B,2]")
        if len(groups) and (groups.min() < 0 or groups.max() >= particles):
            raise ValueError("snapshot bond refers to a nonexistent particle")

        adjacency: list[list[int]] = [[] for _ in range(particles)]
        for left, right in groups:
            left = int(left)
            right = int(right)
            if left == right:
                continue
            adjacency[left].append(right)
            adjacency[right].append(left)
        for neighbors in adjacency:
            neighbors.sort()

        visited = np.zeros(particles, dtype=np.bool_)
        roots: list[int] = []
        components: list[np.ndarray] = []
        parents_by_depth: dict[int, list[tuple[int, int]]] = {}
        for root in range(particles):
            if visited[root]:
                continue
            roots.append(root)
            visited[root] = True
            queue: deque[tuple[int, int]] = deque([(root, 0)])
            members: list[int] = []
            while queue:
                current, depth = queue.popleft()
                members.append(current)
                for neighbor in adjacency[current]:
                    if visited[neighbor]:
                        continue
                    visited[neighbor] = True
                    parents_by_depth.setdefault(depth + 1, []).append(
                        (neighbor, current)
                    )
                    queue.append((neighbor, depth + 1))
            components.append(np.asarray(sorted(members), dtype=np.int64))

        levels: list[tuple[np.ndarray, np.ndarray]] = []
        for depth in sorted(parents_by_depth):
            values = np.asarray(parents_by_depth[depth], dtype=np.int64)
            levels.append((values[:, 0], values[:, 1]))
        return cls(
            particles=particles,
            roots=np.asarray(roots, dtype=np.int64),
            levels=tuple(levels),
            components=tuple(components),
        )

    def unwrap(self, snapshot: Any, *, reference: np.ndarray | None = None) -> np.ndarray:
        positions = np.asarray(snapshot.particles.position, dtype=np.float64)
        if positions.shape != (self.particles, 3) or not np.isfinite(positions).all():
            raise ValueError("snapshot coordinates differ from the frozen topology")
        matrix = box_matrix(snapshot.configuration.box)
        inverse = np.linalg.inv(matrix)
        unwrapped = np.empty_like(positions)
        unwrapped[self.roots] = positions[self.roots]
        for children, parents in self.levels:
            local = _minimum_image(
                positions[children] - positions[parents], matrix, inverse
            )
            unwrapped[children] = unwrapped[parents] + local

        if reference is not None:
            reference = np.asarray(reference, dtype=np.float64)
            if reference.shape != unwrapped.shape or not np.isfinite(reference).all():
                raise ValueError("unwrapping reference must be finite [N,3]")
            for component in self.components:
                displacement = (
                    reference[component].mean(axis=0)
                    - unwrapped[component].mean(axis=0)
                )
                lattice_shift = np.rint(displacement @ inverse.T) @ matrix.T
                unwrapped[component] += lattice_shift
        if not np.isfinite(unwrapped).all():
            raise ValueError("topology unwrapping produced non-finite coordinates")
        return unwrapped


def align_to_reference(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Kabsch-align one coordinate array to a fixed reference."""
    reference = np.asarray(reference, dtype=np.float64)
    moving = np.asarray(moving, dtype=np.float64)
    if reference.shape != moving.shape or reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("alignment arrays must have matching [N,3] shapes")
    x = reference - reference.mean(axis=0)
    y = moving - moving.mean(axis=0)
    left, _, right = np.linalg.svd(y.T @ x)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(left @ right))
    aligned = y @ (left @ correction @ right) + reference.mean(axis=0)
    if not np.isfinite(aligned).all():
        raise ValueError("alignment produced non-finite coordinates")
    return aligned


def radius_of_gyration(coordinates: np.ndarray) -> float:
    centered = coordinates - coordinates.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))


def _z_score(change: float, previous_noise: float, noise: float, count: int) -> float:
    standard_error = math.sqrt(
        (previous_noise * previous_noise + noise * noise) / count
    )
    return float(change / max(standard_error, 1e-12))


class AlignedBlockMonitor:
    """Accumulate B0-compatible online structure/Rg/energy block scores."""

    def __init__(
        self,
        initial_snapshot: Any,
        *,
        block_frames: int,
        minimum_steps: int,
        z_threshold: float,
        patience: int,
        energy_z_threshold: float | None = None,
    ) -> None:
        if block_frames < 2:
            raise ValueError("aligned blocks require at least two frames")
        if minimum_steps < 0 or z_threshold <= 0 or patience < 1:
            raise ValueError("invalid aligned-block stopping configuration")
        if energy_z_threshold is not None and energy_z_threshold <= 0:
            raise ValueError("energy z threshold must be positive")
        self.block_frames = int(block_frames)
        self.minimum_steps = int(minimum_steps)
        self.z_threshold = float(z_threshold)
        self.patience = int(patience)
        self.energy_z_threshold = (
            None if energy_z_threshold is None else float(energy_z_threshold)
        )
        self.unwrapper = TopologyUnwrapper.from_snapshot(initial_snapshot)
        self.reference = self.unwrapper.unwrap(initial_snapshot)
        self._coordinates: list[np.ndarray] = []
        self._rg: list[float] = []
        self._energy: dict[str, list[float]] = {}
        self._energy_names: tuple[str, ...] | None = None
        self._previous_structure: np.ndarray | None = None
        self._previous_coordinate_noise = 0.0
        self._previous_rg_mean = 0.0
        self._previous_rg_noise = 0.0
        self._previous_energy_mean: dict[str, float] = {}
        self._previous_energy_noise: dict[str, float] = {}
        self._block_index = 0
        self._streak = 0

    def _energy_values(self, telemetry: dict[str, Any] | None) -> dict[str, float]:
        if self.energy_z_threshold is None:
            return {}
        if telemetry is None:
            raise ValueError("energy-block stopping requires checkpoint telemetry")
        components = telemetry.get("component_energy_per_particle")
        if not isinstance(components, dict) or not components:
            raise ValueError("energy-block stopping requires component energies")
        values = {"potential_total": float(telemetry["potential_energy_per_particle"])}
        values.update({str(name): float(value) for name, value in components.items()})
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("energy-block stopping received non-finite energy")
        names = tuple(sorted(values))
        if self._energy_names is None:
            self._energy_names = names
            self._energy = {name: [] for name in names}
        elif names != self._energy_names:
            raise ValueError("active energy components changed within a block monitor")
        return values

    def observe(
        self,
        snapshot: Any,
        *,
        relative_step: int,
        energy_telemetry: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Record one checkpoint and return a block observation/trigger."""
        aligned = align_to_reference(
            self.reference,
            self.unwrapper.unwrap(snapshot, reference=self.reference),
        )
        self._coordinates.append(aligned)
        self._rg.append(radius_of_gyration(aligned))
        for name, value in self._energy_values(energy_telemetry).items():
            self._energy[name].append(value)
        if len(self._coordinates) < self.block_frames:
            return None, False
        if len(self._coordinates) != self.block_frames:
            raise RuntimeError("aligned-block accumulator exceeded its block size")

        block = np.asarray(self._coordinates, dtype=np.float64)
        mean_structure = block.mean(axis=0)
        coordinate_noise = float(
            np.sqrt(np.mean(np.sum((block - mean_structure) ** 2, axis=2)))
        )
        rg_values = np.asarray(self._rg, dtype=np.float64)
        rg_mean = float(rg_values.mean())
        rg_noise = float(rg_values.std(ddof=1))
        energy_mean = {
            name: float(np.mean(values)) for name, values in self._energy.items()
        }
        energy_noise = {
            name: float(np.std(values, ddof=1)) for name, values in self._energy.items()
        }

        structural_change = math.nan
        structural_z = math.nan
        rg_change = math.nan
        rg_z = math.nan
        energy_change: dict[str, float] = {}
        energy_z: dict[str, float] = {}
        if self._previous_structure is not None:
            difference = mean_structure - self._previous_structure
            structural_change = float(
                np.sqrt(np.mean(np.sum(difference * difference, axis=1)))
            )
            structural_z = _z_score(
                structural_change,
                self._previous_coordinate_noise,
                coordinate_noise,
                self.block_frames,
            )
            rg_change = abs(rg_mean - self._previous_rg_mean)
            rg_z = _z_score(
                rg_change,
                self._previous_rg_noise,
                rg_noise,
                self.block_frames,
            )
            for name in energy_mean:
                change = abs(energy_mean[name] - self._previous_energy_mean[name])
                energy_change[name] = change
                energy_z[name] = _z_score(
                    change,
                    self._previous_energy_noise[name],
                    energy_noise[name],
                    self.block_frames,
                )

        has_previous = self._previous_structure is not None
        after_burnin = int(relative_step) >= self.minimum_steps
        structural_rg_pass = bool(
            has_previous
            and after_burnin
            and math.isfinite(structural_z)
            and math.isfinite(rg_z)
            and structural_z <= self.z_threshold
            and rg_z <= self.z_threshold
        )
        energy_pass = bool(
            self.energy_z_threshold is None
            or (
                energy_z
                and all(
                    math.isfinite(value) and value <= self.energy_z_threshold
                    for value in energy_z.values()
                )
            )
        )
        rule_pass = structural_rg_pass and energy_pass
        self._streak = self._streak + 1 if rule_pass else 0
        would_stop = self._streak >= self.patience
        observation = {
            "block_index": self._block_index,
            "end_relative_step": int(relative_step),
            "block_frames": self.block_frames,
            "coordinate_noise_nm": coordinate_noise,
            "rg_mean_nm": rg_mean,
            "rg_noise_nm": rg_noise,
            "structural_change_nm": (
                structural_change if math.isfinite(structural_change) else None),
            "structural_z": structural_z if math.isfinite(structural_z) else None,
            "rg_change_nm": rg_change if math.isfinite(rg_change) else None,
            "rg_z": rg_z if math.isfinite(rg_z) else None,
            "energy_mean_per_particle": energy_mean,
            "energy_noise_per_particle": energy_noise,
            "energy_change_per_particle": energy_change,
            "energy_z": energy_z,
            "max_energy_z": max(energy_z.values()) if energy_z else None,
            "after_burnin": after_burnin,
            "structural_rg_pass": structural_rg_pass,
            "energy_pass": energy_pass,
            "rule_pass": rule_pass,
            "streak": self._streak,
            "would_stop": would_stop,
        }

        self._previous_structure = mean_structure
        self._previous_coordinate_noise = coordinate_noise
        self._previous_rg_mean = rg_mean
        self._previous_rg_noise = rg_noise
        self._previous_energy_mean = energy_mean
        self._previous_energy_noise = energy_noise
        self._coordinates = []
        self._rg = []
        self._energy = {name: [] for name in self._energy}
        self._block_index += 1
        return observation, would_stop

    def config(self) -> dict[str, Any]:
        return {
            "block_frames": self.block_frames,
            "minimum_steps": self.minimum_steps,
            "z_threshold": self.z_threshold,
            "patience": self.patience,
            "energy_z_threshold": self.energy_z_threshold,
        }
