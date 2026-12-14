"""Read native CG3B GSD snapshots as graph-learning examples.

The input is frame 0 of ``*_CG3B_init.gsd`` and the target is the final frame
of ``*_phase_1.gsd``. Particle order and topology therefore come directly from
the simulator rather than being reconstructed from caDNAno.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

import gsd.hoomd
import numpy as np
import torch


SCHEMA_VERSION = 1
UNKNOWN_TOKEN = "<unknown>"
EDGE_KIND = {"bond": 0, "angle": 1, "dihedral": 2, "axis_skip": 3}
_STRAIN_RE = re.compile(r"^(?P<prefix>.+-strain)-(?P<sign>[mp])(?P<value>\d+)$")


@dataclass(frozen=True)
class Vocabulary:
    """Integer encodings for node and interaction labels."""

    node_types: tuple[str, ...]
    edge_types: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.node_types or self.node_types[0] != UNKNOWN_TOKEN:
            raise ValueError("node vocabulary must start with <unknown>")
        if not self.edge_types or self.edge_types[0] != UNKNOWN_TOKEN:
            raise ValueError("edge vocabulary must start with <unknown>")
        if len(set(self.node_types)) != len(self.node_types):
            raise ValueError("node vocabulary contains duplicates")
        if len(set(self.edge_types)) != len(self.edge_types):
            raise ValueError("edge vocabulary contains duplicates")

    @classmethod
    def from_labels(
        cls,
        node_types: Iterable[str],
        edge_types: Iterable[str],
    ) -> "Vocabulary":
        return cls(
            (UNKNOWN_TOKEN, *sorted(set(node_types) - {UNKNOWN_TOKEN})),
            (UNKNOWN_TOKEN, *sorted(set(edge_types) - {UNKNOWN_TOKEN})),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "Vocabulary":
        return cls(
            tuple(str(item) for item in value["node_types"]),
            tuple(str(item) for item in value["edge_types"]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "node_types": list(self.node_types),
            "edge_types": list(self.edge_types),
        }

    def node_lookup(self) -> dict[str, int]:
        return {name: index for index, name in enumerate(self.node_types)}

    def edge_lookup(self) -> dict[str, int]:
        return {name: index for index, name in enumerate(self.edge_types)}


@dataclass
class GraphExample:
    """One variable-size CG3B graph and, optionally, its minimized target."""

    positions: torch.Tensor
    target: torch.Tensor | None
    node_type: torch.Tensor
    node_scalar: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    edge_scalar: torch.Tensor
    edge_kind: torch.Tensor
    particle_is_base: torch.Tensor
    design_id: str = ""
    source: str = ""
    input_step: int = 0
    target_step: int | None = None

    def validate(self) -> None:
        n_nodes = int(self.positions.shape[0])
        n_edges = int(self.edge_index.shape[1])
        if self.positions.shape != (n_nodes, 3):
            raise ValueError("positions must have shape [N, 3]")
        if self.target is not None and self.target.shape != (n_nodes, 3):
            raise ValueError("target must have shape [N, 3]")
        if self.node_type.shape != (n_nodes,):
            raise ValueError("node_type must have shape [N]")
        if self.node_scalar.shape != (n_nodes, 6):
            raise ValueError("node_scalar must have shape [N, 6]")
        if self.edge_index.shape != (2, n_edges):
            raise ValueError("edge_index must have shape [2, E]")
        if self.edge_type.shape != (n_edges,):
            raise ValueError("edge_type must have shape [E]")
        if self.edge_scalar.shape != (n_edges, 1):
            raise ValueError("edge_scalar must have shape [E, 1]")
        if self.edge_kind.shape != (n_edges,):
            raise ValueError("edge_kind must have shape [E]")
        if self.particle_is_base.shape != (n_nodes,):
            raise ValueError("particle_is_base must have shape [N]")
        if n_edges and (
            int(self.edge_index.min()) < 0 or int(self.edge_index.max()) >= n_nodes
        ):
            raise ValueError("edge_index refers to a nonexistent node")
        tensors = [self.positions, self.node_scalar, self.edge_scalar]
        if self.target is not None:
            tensors.append(self.target)
        if any(not torch.isfinite(tensor).all() for tensor in tensors):
            raise ValueError("graph contains non-finite values")

    def to(self, device: torch.device | str) -> "GraphExample":
        return GraphExample(
            positions=self.positions.to(device),
            target=None if self.target is None else self.target.to(device),
            node_type=self.node_type.to(device),
            node_scalar=self.node_scalar.to(device),
            edge_index=self.edge_index.to(device),
            edge_type=self.edge_type.to(device),
            edge_scalar=self.edge_scalar.to(device),
            edge_kind=self.edge_kind.to(device),
            particle_is_base=self.particle_is_base.to(device),
            design_id=self.design_id,
            source=self.source,
            input_step=self.input_step,
            target_step=self.target_step,
        )

    def tensor_dict(self) -> dict[str, object]:
        """Return a weights-only-safe cache representation."""

        self.validate()
        value: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "positions": self.positions.cpu(),
            "node_type": self.node_type.cpu(),
            "node_scalar": self.node_scalar.cpu(),
            "edge_index": self.edge_index.cpu(),
            "edge_type": self.edge_type.cpu(),
            "edge_scalar": self.edge_scalar.cpu(),
            "edge_kind": self.edge_kind.cpu(),
            "particle_is_base": self.particle_is_base.cpu(),
            "design_id": self.design_id,
            "source": self.source,
            "input_step": self.input_step,
            "target_step": self.target_step,
        }
        if self.target is not None:
            value["target"] = self.target.cpu()
        return value

    @classmethod
    def from_tensor_dict(cls, value: Mapping[str, object]) -> "GraphExample":
        if int(value.get("schema_version", -1)) != SCHEMA_VERSION:
            raise ValueError("unsupported graph-cache schema")
        example = cls(
            positions=value["positions"],
            target=value.get("target"),
            node_type=value["node_type"],
            node_scalar=value["node_scalar"],
            edge_index=value["edge_index"],
            edge_type=value["edge_type"],
            edge_scalar=value["edge_scalar"],
            edge_kind=value["edge_kind"],
            particle_is_base=value["particle_is_base"],
            design_id=str(value.get("design_id", "")),
            source=str(value.get("source", "")),
            input_step=int(value.get("input_step", 0)),
            target_step=(
                None if value.get("target_step") is None else int(value["target_step"])
            ),
        )
        example.validate()
        return example


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_vocabulary(path: Path, vocabulary: Vocabulary) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(vocabulary.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_vocabulary(path: Path) -> Vocabulary:
    return Vocabulary.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_graph_cache(path: Path, example: GraphExample) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(example.tensor_dict(), temporary)
    temporary.replace(path)


def load_graph_cache(path: Path) -> GraphExample:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch before weights_only was added
        value = torch.load(path, map_location="cpu")
    return GraphExample.from_tensor_dict(value)


def normalize_particle_type(name: str) -> str:
    """Collapse simulator type strings to stable chemical/topological roles."""

    parts = name.split(".")
    kind = parts[0]
    soft = len(parts) > 1 and parts[1] == "-1"
    if kind == "phosphate":
        return "phosphate:ss" if soft else "phosphate:ds"
    if kind == "base":
        if soft:
            return "base:ss"
        parity = parts[2] if len(parts) > 2 else "unknown"
        return f"base:parity:{parity}"
    return f"other:{kind}"


def normalize_interaction_type(kind: str, name: str) -> tuple[str, float]:
    """Return a stable relation label and optional strain-bin scalar."""

    match = _STRAIN_RE.match(name)
    if match is None:
        return f"{kind}:{name}", 0.0
    sign = -1.0 if match.group("sign") == "m" else 1.0
    # The simulator encodes tenths of a degree (p0100 == +10.0 degrees).
    degrees = sign * int(match.group("value")) / 10.0
    return f"{kind}:{match.group('prefix')}", degrees / 180.0


def labels_in_frame(
    frame,
    *,
    axis_strides: Sequence[int] = (2, 4, 8, 16),
) -> tuple[set[str], set[str]]:
    node_labels = {normalize_particle_type(str(name)) for name in frame.particles.types}
    edge_labels: set[str] = set()
    for kind, topology in _topology_tables(frame):
        for name in topology.types:
            label, _ = normalize_interaction_type(kind, str(name))
            edge_labels.add(label)
    edge_labels.update(f"axis_skip:{stride}" for stride in axis_strides)
    return node_labels, edge_labels


def _box_matrix(box: Sequence[float]) -> np.ndarray:
    values = np.asarray(box, dtype=np.float64)
    if values.shape[0] < 3 or np.any(values[:3] <= 0):
        raise ValueError(f"invalid HOOMD box: {values.tolist()}")
    lx, ly, lz = values[:3]
    xy, xz, yz = (list(values[3:6]) + [0.0, 0.0, 0.0])[:3]
    return np.array(
        [
            [lx, xy * ly, xz * lz],
            [0.0, ly, yz * lz],
            [0.0, 0.0, lz],
        ],
        dtype=np.float64,
    )


def unwrap_positions(frame) -> np.ndarray:
    positions = np.asarray(frame.particles.position, dtype=np.float64)
    images = np.asarray(frame.particles.image, dtype=np.int64)
    if images.shape != positions.shape:
        images = np.zeros_like(positions, dtype=np.int64)
    return positions + images @ _box_matrix(frame.configuration.box).T


def align_target_to_input(
    positions: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Rigidly align the target into the input coordinate frame."""

    if positions.shape != target.shape or positions.ndim != 2:
        raise ValueError("alignment arrays must have identical [N, D] shapes")
    input_center = positions.mean(axis=0)
    target_center = target.mean(axis=0)
    x = positions - input_center
    y = target - target_center
    u, _, vt = np.linalg.svd(y.T @ x)
    correction = np.eye(positions.shape[1])
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    return y @ rotation + input_center


def aligned_rmsd(
    prediction: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
) -> float:
    pred = np.asarray(
        prediction.detach().cpu()
        if isinstance(prediction, torch.Tensor)
        else prediction,
        dtype=np.float64,
    )
    ref = np.asarray(
        target.detach().cpu() if isinstance(target, torch.Tensor) else target,
        dtype=np.float64,
    )
    aligned = align_target_to_input(ref, pred)
    return float(np.sqrt(np.mean(np.sum((aligned - ref) ** 2, axis=1))))


def _topology_tables(frame):
    return (
        ("bond", frame.bonds),
        ("angle", frame.angles),
        ("dihedral", frame.dihedrals),
    )


def _axis_adjacency(frame) -> dict[int, set[int]]:
    adjacency: dict[int, set[int]] = {}
    topology = frame.bonds
    type_names = [str(name) for name in topology.types]
    groups = np.asarray(topology.group, dtype=np.int64)
    type_ids = np.asarray(topology.typeid, dtype=np.int64)
    for group, type_id in zip(groups, type_ids):
        name = type_names[int(type_id)]
        if not (name.startswith("b-b-near") or name.startswith("b-b-far")):
            continue
        left, right = (int(group[0]), int(group[1]))
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)
    return adjacency


def _exact_hop_pairs(
    adjacency: Mapping[int, set[int]],
    strides: Sequence[int],
) -> Iterable[tuple[int, int, int]]:
    requested = sorted({int(value) for value in strides if int(value) > 1})
    if not requested:
        return
    maximum = requested[-1]
    requested_set = set(requested)
    emitted: set[tuple[int, int, int]] = set()
    for start in sorted(adjacency):
        frontier = {start}
        visited = {start}
        for distance in range(1, maximum + 1):
            following: set[int] = set()
            for node in frontier:
                following.update(adjacency.get(node, ()))
            following.difference_update(visited)
            if not following:
                break
            if distance in requested_set:
                for end in sorted(following):
                    pair = (min(start, end), max(start, end), distance)
                    if start != end and pair not in emitted:
                        emitted.add(pair)
                        yield pair
            visited.update(following)
            frontier = following


def _edge_records(
    frame,
    *,
    axis_strides: Sequence[int],
) -> list[tuple[int, int, str, float, int]]:
    records: set[tuple[int, int, str, float, int]] = set()
    for kind, topology in _topology_tables(frame):
        type_names = [str(name) for name in topology.types]
        groups = np.asarray(topology.group, dtype=np.int64)
        type_ids = np.asarray(topology.typeid, dtype=np.int64)
        if len(groups) != int(topology.N):
            raise ValueError(f"{kind} topology count disagrees with its groups")
        endpoint = {"bond": 1, "angle": 2, "dihedral": 3}[kind]
        for group, type_id in zip(groups, type_ids):
            left, right = int(group[0]), int(group[endpoint])
            if left == right:
                continue
            label, scalar = normalize_interaction_type(kind, type_names[int(type_id)])
            role = EDGE_KIND[kind]
            records.add((left, right, label, scalar, role))
            records.add((right, left, label, scalar, role))

    for left, right, distance in _exact_hop_pairs(_axis_adjacency(frame), axis_strides):
        label = f"axis_skip:{distance}"
        role = EDGE_KIND["axis_skip"]
        records.add((left, right, label, 0.0, role))
        records.add((right, left, label, 0.0, role))

    return sorted(records, key=lambda value: (value[0], value[1], value[2]))


def _node_features(frame, edge_records) -> tuple[list[str], np.ndarray, np.ndarray]:
    n_nodes = int(frame.particles.N)
    particle_names = [str(name) for name in frame.particles.types]
    type_ids = np.asarray(frame.particles.typeid, dtype=np.int64)
    labels = [normalize_particle_type(particle_names[int(i)]) for i in type_ids]

    charge = np.asarray(frame.particles.charge, dtype=np.float32)
    diameter = np.asarray(frame.particles.diameter, dtype=np.float32)
    mass = np.asarray(frame.particles.mass, dtype=np.float32)
    if charge.shape != (n_nodes,):
        charge = np.zeros(n_nodes, dtype=np.float32)
    if diameter.shape != (n_nodes,):
        diameter = np.zeros(n_nodes, dtype=np.float32)
    if mass.shape != (n_nodes,):
        mass = np.ones(n_nodes, dtype=np.float32)

    degrees = np.zeros((n_nodes, 3), dtype=np.float32)
    # Directed records contain both orientations. Count outgoing relations.
    for source, _, _, _, role in edge_records:
        if role < 3:
            degrees[source, role] += 1.0
    degrees = np.log1p(degrees)
    scalars = np.column_stack((charge, diameter, mass, degrees)).astype(np.float32)
    is_base = np.asarray(
        [label.startswith("base:") for label in labels], dtype=np.bool_
    )
    return labels, scalars, is_base


def _encode_graph(
    frame,
    vocabulary: Vocabulary,
    *,
    axis_strides: Sequence[int],
) -> tuple[torch.Tensor, ...]:
    records = _edge_records(frame, axis_strides=axis_strides)
    labels, node_scalar, is_base = _node_features(frame, records)
    node_lookup = vocabulary.node_lookup()
    edge_lookup = vocabulary.edge_lookup()

    node_type = np.asarray(
        [node_lookup.get(label, 0) for label in labels], dtype=np.int64
    )
    if records:
        edge_index = np.asarray(
            [[record[0], record[1]] for record in records], dtype=np.int64
        ).T
        edge_type = np.asarray(
            [edge_lookup.get(record[2], 0) for record in records],
            dtype=np.int64,
        )
        edge_scalar = np.asarray([[record[3]] for record in records], dtype=np.float32)
        edge_kind = np.asarray([record[4] for record in records], dtype=np.int64)
    else:
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_type = np.empty((0,), dtype=np.int64)
        edge_scalar = np.empty((0, 1), dtype=np.float32)
        edge_kind = np.empty((0,), dtype=np.int64)
    return (
        torch.from_numpy(node_type),
        torch.from_numpy(node_scalar),
        torch.from_numpy(edge_index),
        torch.from_numpy(edge_type),
        torch.from_numpy(edge_scalar),
        torch.from_numpy(edge_kind),
        torch.from_numpy(is_base),
    )


def load_graph_pair(
    path: Path,
    vocabulary: Vocabulary,
    *,
    input_path: Path | None = None,
    design_id: str = "",
    axis_strides: Sequence[int] = (2, 4, 8, 16),
) -> GraphExample:
    """Load a native init snapshot and its final minimized phase-1 frame.

    ``input_path`` defaults to ``path`` for small fixtures and compatibility
    with an ordinary multi-frame trajectory. Real campaign preparation passes
    the simulator's single-frame ``*_CG3B_init.gsd`` explicitly.
    """

    path = Path(path)
    input_path = path if input_path is None else Path(input_path)
    with gsd.hoomd.open(str(input_path), mode="r") as trajectory:
        if len(trajectory) < 1:
            raise ValueError(f"{input_path} contains no frames")
        initial = trajectory[0]
    with gsd.hoomd.open(str(path), mode="r") as trajectory:
        if len(trajectory) < 1:
            raise ValueError(f"{path} contains no frames")
        final = trajectory[-1]
    _validate_frame_pair(initial, final, path)
    positions = unwrap_positions(initial)
    target = align_target_to_input(positions, unwrap_positions(final))
    encoded = _encode_graph(initial, vocabulary, axis_strides=axis_strides)
    example = GraphExample(
        positions=torch.from_numpy(positions.astype(np.float32)),
        target=torch.from_numpy(target.astype(np.float32)),
        node_type=encoded[0],
        node_scalar=encoded[1],
        edge_index=encoded[2],
        edge_type=encoded[3],
        edge_scalar=encoded[4],
        edge_kind=encoded[5],
        particle_is_base=encoded[6],
        design_id=design_id or path.name.removesuffix("_phase_1.gsd"),
        source=str(input_path),
        input_step=int(initial.configuration.step),
        target_step=int(final.configuration.step),
    )
    example.validate()
    return example


def load_graph_input(
    path: Path,
    vocabulary: Vocabulary,
    *,
    frame_index: int = 0,
    design_id: str = "",
    axis_strides: Sequence[int] = (2, 4, 8, 16),
) -> GraphExample:
    """Load one native CG3B frame for inference."""

    path = Path(path)
    with gsd.hoomd.open(str(path), mode="r") as trajectory:
        if len(trajectory) < 1:
            raise ValueError(f"{path} contains no frames")
        frame = trajectory[frame_index]
        positions = unwrap_positions(frame)
        encoded = _encode_graph(frame, vocabulary, axis_strides=axis_strides)
        example = GraphExample(
            positions=torch.from_numpy(positions.astype(np.float32)),
            target=None,
            node_type=encoded[0],
            node_scalar=encoded[1],
            edge_index=encoded[2],
            edge_type=encoded[3],
            edge_scalar=encoded[4],
            edge_kind=encoded[5],
            particle_is_base=encoded[6],
            design_id=design_id or path.stem,
            source=str(path),
            input_step=int(frame.configuration.step),
        )
    example.validate()
    return example


def _validate_frame_pair(initial, final, path: Path) -> None:
    if int(initial.particles.N) != int(final.particles.N):
        raise ValueError(f"{path} changes particle count across phase 1")
    for name in ("bonds", "angles", "dihedrals"):
        left = getattr(initial, name)
        right = getattr(final, name)
        if int(left.N) != int(right.N):
            raise ValueError(f"{path} changes {name} count across phase 1")
        if list(left.types) != list(right.types):
            raise ValueError(f"{path} changes {name} types across phase 1")
        if not np.array_equal(left.typeid, right.typeid):
            raise ValueError(f"{path} changes {name} type ids across phase 1")
        if not np.array_equal(left.group, right.group):
            raise ValueError(f"{path} changes {name} groups across phase 1")
    if list(initial.particles.types) != list(final.particles.types):
        raise ValueError(f"{path} changes particle types across phase 1")
    if not np.array_equal(initial.particles.typeid, final.particles.typeid):
        raise ValueError(f"{path} changes particle type ids across phase 1")


def random_rotation(
    *,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    matrix = torch.randn((3, 3), generator=generator, dtype=dtype, device=device)
    q, r = torch.linalg.qr(matrix)
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1
    q = q @ torch.diag(signs)
    if torch.linalg.det(q) < 0:
        q[:, -1] *= -1
    return q


def rotate_example(
    example: GraphExample,
    rotation: torch.Tensor,
) -> GraphExample:
    target = None if example.target is None else example.target @ rotation.T
    return GraphExample(
        positions=example.positions @ rotation.T,
        target=target,
        node_type=example.node_type,
        node_scalar=example.node_scalar,
        edge_index=example.edge_index,
        edge_type=example.edge_type,
        edge_scalar=example.edge_scalar,
        edge_kind=example.edge_kind,
        particle_is_base=example.particle_is_base,
        design_id=example.design_id,
        source=example.source,
        input_step=example.input_step,
        target_step=example.target_step,
    )
