"""Capacity-matched terminal-Langevin surrogate architectures A, B, and C."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
from typing import Literal, Mapping

import torch
from torch import nn

from model_sandbox.minimizer_surrogate.data import GraphExample
from model_sandbox.minimizer_surrogate.model import (
    EquivariantLayer,
    SurrogateConfig,
    _mlp,
)


Architecture = Literal["A", "B", "C"]
GlobalHead = Literal["none", "principal_twist", "body_quartic"]

_BODY_QUARTIC_EXPONENTS = tuple(
    exponent
    for total in range(1, 5)
    for exponent in itertools.product(range(total + 1), repeat=3)
    if sum(exponent) == total
)
_BODY_QUARTIC_COEFFICIENTS = 3 * len(_BODY_QUARTIC_EXPONENTS)


@dataclass(frozen=True)
class TerminalSurrogateConfig:
    node_type_count: int
    edge_type_count: int
    architecture: Architecture
    hidden_dim: int = 96
    edge_dim: int = 32
    trunk_layers: int = 4
    head_layer_budget: int = 2
    max_coordinate_step_nm: float = 2.0
    dropout: float = 0.0
    global_head: GlobalHead = "none"

    def __post_init__(self) -> None:
        if self.architecture not in ("A", "B", "C"):
            raise ValueError("terminal architecture must be A, B, or C")
        if self.node_type_count < 1 or self.edge_type_count < 1:
            raise ValueError("terminal vocabulary sizes must be positive")
        if self.trunk_layers < 1:
            raise ValueError("terminal shared trunk must have at least one layer")
        if self.head_layer_budget != 2:
            raise ValueError(
                "A/B/C capacity matching currently requires exactly two head layers"
            )
        if self.global_head not in ("none", "principal_twist", "body_quartic"):
            raise ValueError("unsupported terminal global head")
        if self.global_head != "none" and self.architecture != "C":
            raise ValueError("terminal global heads are architecture-C extensions")

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "TerminalSurrogateConfig":
        return cls(
            node_type_count=int(value["node_type_count"]),
            edge_type_count=int(value["edge_type_count"]),
            architecture=str(value["architecture"]),  # type: ignore[arg-type]
            hidden_dim=int(value.get("hidden_dim", 96)),
            edge_dim=int(value.get("edge_dim", 32)),
            trunk_layers=int(value.get("trunk_layers", 4)),
            head_layer_budget=int(value.get("head_layer_budget", 2)),
            max_coordinate_step_nm=float(value.get("max_coordinate_step_nm", 2.0)),
            dropout=float(value.get("dropout", 0.0)),
            global_head=str(value.get("global_head", "none")),  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def layer_config(self) -> SurrogateConfig:
        return SurrogateConfig(
            node_type_count=self.node_type_count,
            edge_type_count=self.edge_type_count,
            hidden_dim=self.hidden_dim,
            edge_dim=self.edge_dim,
            layers=self.trunk_layers + self.head_layer_budget,
            max_coordinate_step_nm=self.max_coordinate_step_nm,
            dropout=self.dropout,
        )


@dataclass
class TerminalPrediction:
    mean_nm: torch.Tensor
    rmsf_nm: torch.Tensor
    minimum_nm: torch.Tensor | None
    global_parameters: torch.Tensor | None = None


@dataclass
class TerminalTargets:
    mean_nm: torch.Tensor
    rmsf_nm: torch.Tensor
    minimum_nm: torch.Tensor | None

    def to(self, device: torch.device | str) -> "TerminalTargets":
        return TerminalTargets(
            mean_nm=self.mean_nm.to(device),
            rmsf_nm=self.rmsf_nm.to(device),
            minimum_nm=(
                None if self.minimum_nm is None else self.minimum_nm.to(device)
            ),
        )

    def validate(self, nodes: int, *, require_minimum: bool) -> None:
        if self.mean_nm.shape != (nodes, 3):
            raise ValueError("terminal mean target must have shape [N, 3]")
        if self.rmsf_nm.shape != (nodes,):
            raise ValueError("terminal RMSF target must have shape [N]")
        if require_minimum and self.minimum_nm is None:
            raise ValueError("architecture C requires the phase-1 minimum target")
        if self.minimum_nm is not None and self.minimum_nm.shape != (nodes, 3):
            raise ValueError("terminal minimum target must have shape [N, 3]")
        tensors = [self.mean_nm, self.rmsf_nm]
        if self.minimum_nm is not None:
            tensors.append(self.minimum_nm)
        if any(not torch.isfinite(value).all() for value in tensors):
            raise ValueError("terminal target contains non-finite values")
        if torch.any(self.rmsf_nm < 0):
            raise ValueError("terminal RMSF target cannot be negative")


class TerminalSurrogate(nn.Module):
    """Map an architecture-specific input to the phase-2 mean.

    A consumes a phase-1 minimum and B consumes frame 0; both spend two head
    layers serially on the mean. C consumes frame 0 and spends one layer on
    the mean and one on the auxiliary minimum. All three instantiate the same
    number of equivariant layers and share the scalar RMSF-head capacity.
    """

    def __init__(self, config: TerminalSurrogateConfig):
        super().__init__()
        self.config = config
        layer_config = config.layer_config()
        self.node_embedding = nn.Embedding(config.node_type_count, config.hidden_dim)
        self.node_scalar_encoder = _mlp(
            6,
            config.hidden_dim,
            config.hidden_dim,
            dropout=config.dropout,
        )
        self.edge_embedding = nn.Embedding(config.edge_type_count, config.edge_dim)
        self.edge_scalar_encoder = _mlp(
            1,
            config.edge_dim,
            config.edge_dim,
            dropout=0.0,
        )
        self.trunk = nn.ModuleList(
            EquivariantLayer(layer_config) for _ in range(config.trunk_layers)
        )
        mean_layers = 2 if config.architecture in ("A", "B") else 1
        minimum_layers = 1 if config.architecture == "C" else 0
        self.mean_head = nn.ModuleList(
            EquivariantLayer(layer_config) for _ in range(mean_layers)
        )
        self.minimum_head = nn.ModuleList(
            EquivariantLayer(layer_config) for _ in range(minimum_layers)
        )
        self.rmsf_head = _mlp(
            config.hidden_dim,
            config.hidden_dim,
            1,
            dropout=config.dropout,
            final_activation=nn.Softplus(),
        )
        self.global_head: nn.Sequential | None = None
        if config.global_head == "principal_twist":
            self.global_head = _mlp(
                config.hidden_dim + 4,
                config.hidden_dim,
                4,
                dropout=config.dropout,
            )
        elif config.global_head == "body_quartic":
            self.global_head = _mlp(
                config.hidden_dim + 4,
                config.hidden_dim,
                _BODY_QUARTIC_COEFFICIENTS,
                dropout=config.dropout,
            )
        if self.global_head is not None:
            final = self.global_head[-1]
            if not isinstance(final, nn.Linear):
                raise TypeError("terminal global head must end in a linear layer")
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    @staticmethod
    def _center_output(positions: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        return positions - positions.mean(dim=0, keepdim=True) + center

    @staticmethod
    def _run_layers(
        layers: nn.ModuleList,
        node: torch.Tensor,
        positions: torch.Tensor,
        graph: GraphExample,
        edge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for layer in layers:
            node, positions = layer(
                node,
                positions,
                graph.edge_index,
                edge,
                graph.edge_scalar,
            )
        return node, positions

    def _apply_global_head(
        self,
        positions: torch.Tensor,
        node: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.global_head is None:
            return positions, None
        if self.config.global_head == "body_quartic":
            return self._apply_body_quartic(positions, node)

        center = positions.mean(dim=0, keepdim=True)
        centered = positions - center
        covariance = centered.T @ centered / len(centered)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.float())
        # Projectors q q^T and the axial twist field are sign-independent.  The
        # detached basis avoids unstable eigenvector gradients for nearly
        # symmetric cross-sections while preserving coordinate gradients.
        eigenvalues = eigenvalues.to(dtype=positions.dtype).detach()
        eigenvectors = eigenvectors.to(dtype=positions.dtype).detach()
        size_features = torch.cat(
            (
                positions.new_tensor([float(len(positions))]).log1p(),
                torch.sqrt(eigenvalues.clamp_min(0)).log1p(),
            )
        ).to(dtype=node.dtype)
        raw = self.global_head(torch.cat((node.mean(dim=0), size_features)))
        scales = 1.0 + 0.2 * torch.tanh(raw[:3])
        twist = 0.02 * torch.tanh(raw[3])

        transformed = torch.zeros_like(centered)
        for index in range(3):
            axis = eigenvectors[:, index]
            transformed = transformed + (
                scales[index] * (centered @ axis)[:, None] * axis[None, :]
            )
        principal_axis = eigenvectors[:, -1]
        axial_coordinate = centered @ principal_axis
        transverse_rotation = torch.cross(
            principal_axis[None, :].expand_as(centered), centered, dim=-1
        )
        transformed = (
            transformed + twist * axial_coordinate[:, None] * transverse_rotation
        )
        parameters = torch.cat((scales, twist[None]))
        return transformed + center, parameters

    @staticmethod
    def _canonical_body_frame(
        centered: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a deterministic proper body frame and per-axis RMS scales.

        The longest covariance axis supplies the axial direction. Indexed
        coordinate moments fix its sign and the transverse direction, avoiding
        both endpoint ties and the arbitrary basis of a nearly degenerate
        transverse eigenspace. These choices commute with proper rigid
        rotations for a fixed node order.
        """

        # CUDA has no bfloat16 eigendecomposition.  Autocast can lower the
        # covariance matmul even after an explicit ``.float()``, so keep the
        # entire detached body-frame calculation outside autocast.
        with torch.autocast(device_type=centered.device.type, enabled=False):
            geometry = centered.detach().float()
            covariance = geometry.T @ geometry / len(geometry)
            _, eigenvectors = torch.linalg.eigh(covariance)
            axial_axis = eigenvectors[:, -1]
            index = torch.linspace(
                -1.0,
                1.0,
                steps=len(geometry),
                dtype=geometry.dtype,
                device=geometry.device,
            )
            indexed_weights = torch.stack((index, index.square(), index**3), dim=0)
            indexed_weights = indexed_weights - indexed_weights.mean(
                dim=1, keepdim=True
            )
            anchors = indexed_weights @ geometry
            axial_anchor_projections = anchors @ axial_axis
            axial_anchor = torch.argmax(torch.abs(axial_anchor_projections))
            axial_sign = torch.where(
                axial_anchor_projections[axial_anchor] < 0,
                axial_axis.new_tensor(-1.0),
                axial_axis.new_tensor(1.0),
            )
            axial_axis = axial_axis * axial_sign
            axial = geometry @ axial_axis

            anchor_axial = anchors @ axial_axis
            transverse_candidates = (
                anchors - anchor_axial[:, None] * axial_axis[None, :]
            )
            transverse_norm_squared = torch.sum(
                transverse_candidates * transverse_candidates, dim=-1
            )
            transverse_anchor = torch.argmax(transverse_norm_squared)
            transverse_axis = transverse_candidates[transverse_anchor]
            transverse_norm = torch.linalg.vector_norm(transverse_axis)
            if float(transverse_norm.detach().cpu()) <= torch.finfo(geometry.dtype).eps:
                radial = geometry - axial[:, None] * axial_axis[None, :]
                radial_norm_squared = torch.sum(radial * radial, dim=-1)
                transverse_axis = radial[torch.argmax(radial_norm_squared)]
                transverse_norm = torch.linalg.vector_norm(transverse_axis)
            transverse_axis = transverse_axis / transverse_norm.clamp_min(
                torch.finfo(geometry.dtype).eps
            )
            second_transverse_axis = torch.cross(axial_axis, transverse_axis, dim=0)
            second_transverse_axis = second_transverse_axis / torch.linalg.vector_norm(
                second_transverse_axis
            ).clamp_min(torch.finfo(geometry.dtype).eps)
            basis = torch.stack(
                (transverse_axis, second_transverse_axis, axial_axis), dim=1
            )
            body = geometry @ basis
            scales = torch.sqrt(torch.mean(body * body, dim=0)).clamp_min(
                torch.finfo(geometry.dtype).eps
            )
        return (
            basis.to(dtype=centered.dtype),
            scales.to(dtype=centered.dtype),
        )

    def _apply_body_quartic(
        self,
        positions: torch.Tensor,
        node: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.global_head is None:
            raise RuntimeError("body-quartic head is absent")
        center = positions.mean(dim=0, keepdim=True)
        centered = positions - center
        basis, scales = self._canonical_body_frame(centered)
        minimum_scale = scales.max().detach() * 1e-4
        active_axes = scales > minimum_scale
        safe_scales = scales.clamp_min(minimum_scale)
        normalized_body = (centered @ basis) / safe_scales[None, :]
        normalized_body = torch.where(
            active_axes[None, :], normalized_body, torch.zeros_like(normalized_body)
        )
        exponents = torch.tensor(
            _BODY_QUARTIC_EXPONENTS,
            dtype=torch.int64,
            device=normalized_body.device,
        )
        monomials = torch.prod(
            normalized_body[:, None, :] ** exponents[None, :, :], dim=-1
        )
        monomials = monomials - monomials.mean(dim=0, keepdim=True)
        monomial_rms = torch.sqrt(torch.mean(monomials * monomials, dim=0))
        monomials = monomials / monomial_rms.detach().clamp_min(1e-6)[None, :]
        size_features = torch.cat(
            (
                positions.new_tensor([float(len(positions))]).log1p(),
                safe_scales.log1p(),
            )
        ).to(dtype=node.dtype)
        coefficients = self.global_head(
            torch.cat((node.mean(dim=0), size_features))
        ).reshape(len(_BODY_QUARTIC_EXPONENTS), 3)
        residual_body = monomials @ coefficients
        transformed = centered + residual_body @ basis.T
        return transformed + center, coefficients.flatten()

    def forward(self, graph: GraphExample) -> TerminalPrediction:
        input_center = graph.positions.mean(dim=0, keepdim=True)
        positions = graph.positions - input_center
        node = self.node_embedding(graph.node_type) + self.node_scalar_encoder(
            graph.node_scalar
        )
        edge = self.edge_embedding(graph.edge_type) + self.edge_scalar_encoder(
            graph.edge_scalar
        )
        node, positions = self._run_layers(self.trunk, node, positions, graph, edge)
        rmsf = self.rmsf_head(node).squeeze(-1)

        _, mean_positions = self._run_layers(
            self.mean_head, node, positions, graph, edge
        )
        mean_positions = self._center_output(mean_positions, input_center)
        mean_positions, global_parameters = self._apply_global_head(
            mean_positions, node
        )

        minimum_positions: torch.Tensor | None = None
        if self.config.architecture == "C":
            _, minimum_positions = self._run_layers(
                self.minimum_head, node, positions, graph, edge
            )
            minimum_positions = self._center_output(minimum_positions, input_center)
        return TerminalPrediction(
            mean_nm=mean_positions,
            rmsf_nm=rmsf,
            minimum_nm=minimum_positions,
            global_parameters=global_parameters,
        )


def coordinate_and_bond_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    graph: GraphExample,
    *,
    bond_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coordinate_mse = torch.mean(torch.sum((prediction - target) ** 2, dim=-1))
    bond_mask = graph.edge_kind == 0
    if bond_mask.any():
        receiver = graph.edge_index[0, bond_mask]
        sender = graph.edge_index[1, bond_mask]
        predicted_length = torch.linalg.vector_norm(
            prediction[receiver] - prediction[sender], dim=-1
        )
        target_length = torch.linalg.vector_norm(
            target[receiver] - target[sender], dim=-1
        )
        bond_mse = torch.mean((predicted_length - target_length) ** 2)
    else:
        bond_mse = coordinate_mse.new_zeros(())
    return coordinate_mse + float(bond_weight) * bond_mse, coordinate_mse, bond_mse


def terminal_loss(
    prediction: TerminalPrediction,
    targets: TerminalTargets,
    graph: GraphExample,
    *,
    architecture: Architecture,
    mean_bond_weight: float = 0.5,
    minimum_weight: float = 1.0,
    minimum_bond_weight: float = 0.5,
    rmsf_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if architecture not in ("A", "B", "C"):
        raise ValueError("terminal architecture must be A, B, or C")
    if min(mean_bond_weight, minimum_weight, minimum_bond_weight, rmsf_weight) < 0:
        raise ValueError("terminal loss weights must be nonnegative")
    targets.validate(len(graph.positions), require_minimum=architecture == "C")
    mean_loss, mean_coordinate_mse, mean_bond_mse = coordinate_and_bond_loss(
        prediction.mean_nm,
        targets.mean_nm,
        graph,
        bond_weight=mean_bond_weight,
    )
    rmsf_mse = torch.mean((prediction.rmsf_nm - targets.rmsf_nm) ** 2)
    total = mean_loss + float(rmsf_weight) * rmsf_mse
    minimum_coordinate_mse = total.new_zeros(())
    minimum_bond_mse = total.new_zeros(())
    minimum_loss = total.new_zeros(())
    if architecture == "C":
        if prediction.minimum_nm is None or targets.minimum_nm is None:
            raise ValueError("architecture C requires minimum prediction and target")
        minimum_loss, minimum_coordinate_mse, minimum_bond_mse = (
            coordinate_and_bond_loss(
                prediction.minimum_nm,
                targets.minimum_nm,
                graph,
                bond_weight=minimum_bond_weight,
            )
        )
        total = total + float(minimum_weight) * minimum_loss
    elif prediction.minimum_nm is not None:
        raise ValueError("architectures A/B cannot emit a minimum prediction")
    return total, {
        "loss": total.detach(),
        "mean_coordinate_mse": mean_coordinate_mse.detach(),
        "mean_bond_mse": mean_bond_mse.detach(),
        "minimum_coordinate_mse": minimum_coordinate_mse.detach(),
        "minimum_bond_mse": minimum_bond_mse.detach(),
        "rmsf_mse": rmsf_mse.detach(),
    }
