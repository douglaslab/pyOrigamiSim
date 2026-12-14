"""Coordinate utilities shared by the phase-2 audit and surrogate."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def box_matrix(box: Sequence[float]) -> np.ndarray:
    """Return HOOMD's triclinic box vectors as matrix columns."""

    values = np.asarray(box, dtype=np.float64)
    if values.shape[0] < 3 or np.any(values[:3] <= 0):
        raise ValueError(f"invalid HOOMD box: {values.tolist()}")
    lx, ly, lz = values[:3]
    xy, xz, yz = (list(values[3:6]) + [0.0, 0.0, 0.0])[:3]
    return np.asarray(
        [
            [lx, xy * ly, xz * lz],
            [0.0, ly, yz * lz],
            [0.0, 0.0, lz],
        ],
        dtype=np.float64,
    )


def unwrap_positions(frame) -> np.ndarray:
    """Unwrap one GSD frame using its particle images and triclinic box."""

    positions = np.asarray(frame.particles.position, dtype=np.float64)
    images = np.asarray(frame.particles.image, dtype=np.int64)
    if images.shape != positions.shape:
        images = np.zeros_like(positions, dtype=np.int64)
    unwrapped = positions + images @ box_matrix(frame.configuration.box).T
    if not np.isfinite(unwrapped).all():
        raise ValueError("frame contains non-finite unwrapped positions")
    return unwrapped


def _minimum_image_with_matrix(
    displacements: np.ndarray,
    matrix: np.ndarray,
    inverse: np.ndarray,
) -> np.ndarray:
    values = np.asarray(displacements, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("minimum-image displacements must have shape [N, 3]")
    fractional = values @ inverse.T
    fractional -= np.rint(fractional)
    mapped = fractional @ matrix.T
    if not np.isfinite(mapped).all():
        raise ValueError("minimum-image mapping produced non-finite values")
    return mapped


def minimum_image(displacements: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Map Cartesian displacement rows to the triclinic minimum image."""

    matrix = box_matrix(box)
    return _minimum_image_with_matrix(displacements, matrix, np.linalg.inv(matrix))


def _topology_edges(frame) -> np.ndarray:
    """Return unique local-continuity edges from physical bonds.

    Angle and dihedral tuples constrain geometry but are not guaranteed to be
    ordered as an unwrapping path. Bond-disconnected components are handled by
    reference-relative lattice placement in :class:`TopologyUnwrapper`.
    """

    pairs: set[tuple[int, int]] = set()
    topology = frame.bonds
    groups = np.asarray(topology.group, dtype=np.int64)
    if int(topology.N) != len(groups):
        raise ValueError("bond topology count disagrees with its groups")
    if len(groups) and (groups.ndim != 2 or groups.shape[1] != 2):
        raise ValueError("bond groups have invalid shape")
    for left, right in groups:
        first, second = sorted((int(left), int(right)))
        if first != second:
            pairs.add((first, second))
    if not pairs:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(sorted(pairs), dtype=np.int64)


@dataclass(frozen=True)
class TopologyUnwrapper:
    """Canonicalize periodic coordinates along the CG3B topology graph.

    Per-particle HOOMD images are trajectory-history dependent. They correctly
    identify an individual particle's periodic image, but two deterministic
    runs can serialize the same bonded structure on different image branches.
    The precomputed spanning forest instead reconstructs every connected
    component from minimum-image local displacements. Optional reference
    coordinates choose a common lattice branch for disconnected components.
    """

    particles: int
    roots: np.ndarray
    levels: tuple[tuple[np.ndarray, np.ndarray], ...]
    components: tuple[np.ndarray, ...]
    edges: np.ndarray

    @classmethod
    def from_frame(cls, frame) -> "TopologyUnwrapper":
        particles = int(frame.particles.N)
        if particles < 1:
            raise ValueError("cannot unwrap an empty topology")
        edges = _topology_edges(frame)
        if len(edges) and (int(edges.min()) < 0 or int(edges.max()) >= particles):
            raise ValueError("topology edge refers to a nonexistent particle")
        adjacency: list[list[int]] = [[] for _ in range(particles)]
        for left, right in edges:
            adjacency[int(left)].append(int(right))
            adjacency[int(right)].append(int(left))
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
            edges=edges,
        )

    def unwrap(
        self,
        frame,
        *,
        reference: np.ndarray | None = None,
        validate_edges: bool = True,
    ) -> np.ndarray:
        positions = np.asarray(frame.particles.position, dtype=np.float64)
        if positions.shape != (self.particles, 3):
            raise ValueError("frame particle count differs from unwrapping topology")
        if not np.isfinite(positions).all():
            raise ValueError("frame contains non-finite wrapped positions")
        box = np.asarray(frame.configuration.box, dtype=np.float64)
        matrix = box_matrix(box)
        inverse = np.linalg.inv(matrix)
        unwrapped = np.empty_like(positions)
        unwrapped[self.roots] = positions[self.roots]
        for children, parents in self.levels:
            displacement = _minimum_image_with_matrix(
                positions[children] - positions[parents], matrix, inverse
            )
            unwrapped[children] = unwrapped[parents] + displacement

        if reference is not None:
            reference = np.asarray(reference, dtype=np.float64)
            if reference.shape != unwrapped.shape or not np.isfinite(reference).all():
                raise ValueError("unwrapping reference must be finite [N, 3]")
            for component in self.components:
                displacement = (
                    reference[component].mean(axis=0)
                    - unwrapped[component].mean(axis=0)
                )
                lattice_shift = np.rint(displacement @ inverse.T) @ matrix.T
                unwrapped[component] += lattice_shift

        if validate_edges:
            tolerance = 1e-5 * max(1.0, float(np.max(box[:3])))
            for children, parents in self.levels:
                displacement = unwrapped[children] - unwrapped[parents]
                mapped = _minimum_image_with_matrix(displacement, matrix, inverse)
                residual = np.linalg.norm(displacement - mapped, axis=1)
                if len(residual) and float(np.max(residual)) > tolerance:
                    raise ValueError(
                        "topology spanning forest contains a periodic edge jump"
                    )
        if not np.isfinite(unwrapped).all():
            raise ValueError("topology-connected unwrapping produced non-finite values")
        return unwrapped


def align_to_reference(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Kabsch-align ``moving`` into ``reference`` coordinates."""

    reference = np.asarray(reference, dtype=np.float64)
    moving = np.asarray(moving, dtype=np.float64)
    if reference.shape != moving.shape or reference.ndim != 2:
        raise ValueError("alignment arrays must have identical [N, D] shapes")
    if reference.shape[0] == 0:
        raise ValueError("cannot align empty coordinate arrays")
    reference_center = reference.mean(axis=0)
    moving_center = moving.mean(axis=0)
    x = reference - reference_center
    y = moving - moving_center
    u, _, vt = np.linalg.svd(y.T @ x)
    correction = np.eye(reference.shape[1])
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    aligned = y @ rotation + reference_center
    if not np.isfinite(aligned).all():
        raise ValueError("alignment produced non-finite positions")
    return aligned


def rmsd(
    left: np.ndarray,
    right: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Fixed-reference coordinate RMSD in nm."""

    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 3:
        raise ValueError("RMSD arrays must have identical [N, 3] shapes")
    if mask is not None:
        mask = np.asarray(mask, dtype=np.bool_)
        if mask.shape != (left.shape[0],) or not mask.any():
            raise ValueError("RMSD mask must select at least one particle")
        left = left[mask]
        right = right[mask]
    return float(np.sqrt(np.mean(np.sum((left - right) ** 2, axis=1))))


def displacement_cosine(first: np.ndarray, second: np.ndarray) -> float:
    """Cosine between two full-structure displacement fields."""

    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0:
        return 0.0
    return float(np.dot(first, second) / denominator)
