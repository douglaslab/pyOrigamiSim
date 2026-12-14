"""A compact E(3)-equivariant displacement model for native CG3B graphs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import torch
from torch import nn

from .data import GraphExample


@dataclass(frozen=True)
class SurrogateConfig:
    node_type_count: int
    edge_type_count: int
    hidden_dim: int = 96
    edge_dim: int = 32
    layers: int = 6
    max_coordinate_step_nm: float = 2.0
    dropout: float = 0.0

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "SurrogateConfig":
        return cls(
            node_type_count=int(value["node_type_count"]),
            edge_type_count=int(value["edge_type_count"]),
            hidden_dim=int(value.get("hidden_dim", 96)),
            edge_dim=int(value.get("edge_dim", 32)),
            layers=int(value.get("layers", 6)),
            max_coordinate_step_nm=float(value.get("max_coordinate_step_nm", 2.0)),
            dropout=float(value.get("dropout", 0.0)),
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    dropout: float,
    final_activation: nn.Module | None = None,
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.LayerNorm(hidden_dim),
    ]
    if dropout:
        layers.append(nn.Dropout(dropout))
    layers.extend([nn.Linear(hidden_dim, output_dim)])
    if final_activation is not None:
        layers.append(final_activation)
    return nn.Sequential(*layers)


class EquivariantLayer(nn.Module):
    def __init__(self, config: SurrogateConfig):
        super().__init__()
        hidden = config.hidden_dim
        edge = config.edge_dim
        self.max_coordinate_step_nm = config.max_coordinate_step_nm
        self.edge_features = _mlp(
            2 * hidden + edge + 2,
            hidden,
            hidden,
            dropout=config.dropout,
        )
        self.coordinate_weight = _mlp(
            hidden,
            hidden,
            1,
            dropout=0.0,
            final_activation=nn.Tanh(),
        )
        self.node_update = _mlp(
            2 * hidden,
            hidden,
            hidden,
            dropout=config.dropout,
        )
        self.node_norm = nn.LayerNorm(hidden)

    def forward(
        self,
        node: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        edge_scalar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        receiver, sender = edge_index
        relative = positions[receiver] - positions[sender]
        distance2 = torch.sum(relative * relative, dim=-1, keepdim=True)
        distance_feature = torch.log1p(distance2)
        message = self.edge_features(
            torch.cat(
                (
                    node[receiver],
                    node[sender],
                    edge_features,
                    edge_scalar,
                    distance_feature,
                ),
                dim=-1,
            )
        )

        count = positions.new_zeros((positions.shape[0], 1))
        count.index_add_(
            0,
            receiver,
            torch.ones_like(distance_feature),
        )
        count = count.clamp_min_(1.0)

        unit = relative * torch.rsqrt(distance2.clamp_min(1e-8))
        scale = self.coordinate_weight(message) * self.max_coordinate_step_nm
        coordinate_message = unit * scale
        coordinate_delta = positions.new_zeros(positions.shape)
        coordinate_delta.index_add_(0, receiver, coordinate_message)
        coordinate_delta = coordinate_delta / count
        positions = positions + coordinate_delta

        aggregated = node.new_zeros(node.shape)
        # Embeddings keep ``node`` in fp32 while autocast can produce bf16
        # messages. Accumulate in the node dtype for both compatibility and
        # stable high-degree reductions.
        aggregated.index_add_(0, receiver, message.to(dtype=aggregated.dtype))
        aggregated = aggregated / count
        node = self.node_norm(
            node + self.node_update(torch.cat((node, aggregated), dim=-1))
        )
        return node, positions


class MinimizerSurrogate(nn.Module):
    """Predict minimized coordinates while preserving E(3) equivariance."""

    def __init__(self, config: SurrogateConfig):
        super().__init__()
        self.config = config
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
        self.layers = nn.ModuleList(
            EquivariantLayer(config) for _ in range(config.layers)
        )

    def forward(self, graph: GraphExample) -> torch.Tensor:
        initial_center = graph.positions.mean(dim=0, keepdim=True)
        positions = graph.positions - initial_center
        node = self.node_embedding(graph.node_type) + self.node_scalar_encoder(
            graph.node_scalar
        )
        edge = self.edge_embedding(graph.edge_type) + self.edge_scalar_encoder(
            graph.edge_scalar
        )
        for layer in self.layers:
            node, positions = layer(
                node,
                positions,
                graph.edge_index,
                edge,
                graph.edge_scalar,
            )
        # Remove any numerical center drift. This makes the output use the same
        # rigid translation as frame 0 and leaves only learned deformation.
        positions = positions - positions.mean(dim=0, keepdim=True)
        return positions + initial_center


def coordinate_loss(
    prediction: torch.Tensor,
    graph: GraphExample,
    *,
    bond_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if graph.target is None:
        raise ValueError("coordinate loss requires a minimized target")
    position_mse = torch.mean(torch.sum((prediction - graph.target) ** 2, dim=-1))

    bond_mask = graph.edge_kind == 0
    if bond_mask.any():
        receiver = graph.edge_index[0, bond_mask]
        sender = graph.edge_index[1, bond_mask]
        predicted_length = torch.linalg.vector_norm(
            prediction[receiver] - prediction[sender], dim=-1
        )
        target_length = torch.linalg.vector_norm(
            graph.target[receiver] - graph.target[sender], dim=-1
        )
        bond_mse = torch.mean((predicted_length - target_length) ** 2)
    else:
        bond_mse = position_mse.new_zeros(())
    loss = position_mse + float(bond_weight) * bond_mse
    return loss, {
        "loss": loss.detach(),
        "position_mse": position_mse.detach(),
        "bond_mse": bond_mse.detach(),
    }
