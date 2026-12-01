import math

import torch
from torch import nn

from .Fno_Mesh import FNO2D
from .Transolver_Irregular_Mesh import Model


class Transolver(nn.Module):
    """Compatibility wrapper around the canonical Transolver in model/."""

    model_kind = "transolver"

    def __init__(
        self,
        feature_dim=23,
        space_dim=2,
        output_dim=2,
        hidden_dim=128,
        layers=6,
        heads=8,
        slice_num=64,
        mlp_ratio=2,
        dropout=0.0,
        zero_output=False,
        fourier_features=0,
        history_feature_dim=0,
        normalize_strain_features=False,
        time_fourier_features=0,
        time_one_hot_steps=0,
        pointwise_decoder=False,
        pointwise_time_steps=0,
        separate_time_decoders=False,
        geometry_feature_dim=0,
        nodal_grid_size=0,
        nodal_time_steps=0,
        source=None,
    ):
        super().__init__()
        self.fourier_features = int(fourier_features)
        self.history_feature_dim = int(history_feature_dim)
        self.normalize_strain_features = bool(normalize_strain_features)
        self.time_fourier_features = int(time_fourier_features)
        self.time_one_hot_steps = int(time_one_hot_steps)
        self.pointwise_decoder_enabled = bool(pointwise_decoder)
        self.pointwise_time_steps = int(pointwise_time_steps)
        self.separate_time_decoders = bool(separate_time_decoders)
        if self.separate_time_decoders and not self.pointwise_time_steps:
            raise ValueError(
                "separate_time_decoders requires pointwise_time_steps > 0"
            )
        self.geometry_feature_dim = int(geometry_feature_dim)
        self.base_feature_dim = int(feature_dim)
        self.nodal_grid_size = int(nodal_grid_size)
        self.nodal_time_steps = int(nodal_time_steps)
        if bool(self.nodal_grid_size) != bool(self.nodal_time_steps):
            raise ValueError("nodal_grid_size and nodal_time_steps must be enabled together")
        if self.nodal_grid_size:
            self.nodal_decoder = nn.Parameter(torch.zeros(
                self.nodal_time_steps,
                self.nodal_grid_size * self.nodal_grid_size,
                output_dim,
            ))
        augmented_feature_dim = (
            feature_dim
            + 4 * self.fourier_features
            + (1 + 2 * self.time_fourier_features if self.time_fourier_features else 0)
            + self.time_one_hot_steps
        )
        self.net = Model(
            space_dim=space_dim,
            n_layers=layers,
            n_hidden=hidden_dim,
            dropout=dropout,
            n_head=heads,
            fun_dim=augmented_feature_dim,
            out_dim=output_dim,
            slice_num=slice_num,
            mlp_ratio=mlp_ratio,
        )
        if self.pointwise_decoder_enabled:
            if self.separate_time_decoders:
                self.pointwise_decoder = nn.Sequential(
                    nn.Linear(space_dim + augmented_feature_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                )
                self.pointwise_time_heads = nn.ModuleList(
                    nn.Linear(hidden_dim, output_dim)
                    for _ in range(self.pointwise_time_steps)
                )
            else:
                self.pointwise_decoder = nn.Sequential(
                    nn.Linear(
                        space_dim + augmented_feature_dim + self.pointwise_time_steps,
                        hidden_dim,
                    ),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, output_dim),
                )
        if zero_output:
            final_block = self.net.blocks[-1]
            if hasattr(final_block, "mlp2"):
                nn.init.zeros_(final_block.mlp2.weight)
                nn.init.zeros_(final_block.mlp2.bias)
            if self.pointwise_decoder_enabled:
                if self.separate_time_decoders:
                    for head in self.pointwise_time_heads:
                        nn.init.zeros_(head.weight)
                        nn.init.zeros_(head.bias)
                else:
                    nn.init.zeros_(self.pointwise_decoder[-1].weight)
                    nn.init.zeros_(self.pointwise_decoder[-1].bias)

    def forward(self, coordinates, features, token_mask=None):
        if self.history_feature_dim:
            features = torch.cat(
                (
                    torch.zeros_like(features[..., : self.history_feature_dim]),
                    features[..., self.history_feature_dim :],
                ),
                dim=-1,
            )
        pointwise_time = None
        nodal_output = None
        if self.nodal_grid_size:
            if not self.time_fourier_features:
                raise ValueError("nodal decoder requires time_fourier_features > 0")
            time_coordinate = features[..., self.base_feature_dim]
            step_index = torch.round(
                time_coordinate[:, 0] * self.nodal_time_steps
            ).to(torch.long).clamp(1, self.nodal_time_steps) - 1
            grid_xy = torch.round(
                coordinates * (self.nodal_grid_size - 1)
            ).to(torch.long).clamp(0, self.nodal_grid_size - 1)
            node_index = (
                grid_xy[..., 1] * self.nodal_grid_size + grid_xy[..., 0]
            )
            nodal_output = self.nodal_decoder[
                step_index[:, None], node_index
            ]
        if self.pointwise_decoder_enabled and self.pointwise_time_steps:
            if not self.time_fourier_features:
                raise ValueError(
                    "pointwise_time_steps requires time_fourier_features > 0"
                )
            time_coordinate = features[..., self.base_feature_dim]
            step_index = torch.round(
                time_coordinate * self.pointwise_time_steps
            ).to(torch.long).clamp(1, self.pointwise_time_steps) - 1
            pointwise_time = torch.nn.functional.one_hot(
                step_index, num_classes=self.pointwise_time_steps
            ).to(features.dtype)
        if self.fourier_features:
            frequency = (2.0 ** torch.arange(
                self.fourier_features,
                dtype=coordinates.dtype,
                device=coordinates.device,
            )) * math.pi
            phase = coordinates[..., None] * frequency # x 和 y 都有6个频率
            position_features = torch.cat(
                (phase.sin(), phase.cos()), dim=-1
            ).flatten(start_dim=-2) # 24个维度
            features = torch.cat((features, position_features), dim=-1)
        pointwise_output = None
        if self.pointwise_decoder_enabled:
            pointwise_inputs = [coordinates, features]
            if pointwise_time is not None and not self.separate_time_decoders:
                pointwise_inputs.append(pointwise_time)
            pointwise_hidden = self.pointwise_decoder(
                torch.cat(pointwise_inputs, dim=-1)
            )
            if self.separate_time_decoders:
                pointwise_output = torch.zeros(
                    *pointwise_hidden.shape[:-1],
                    self.pointwise_time_heads[0].out_features,
                    dtype=pointwise_hidden.dtype,
                    device=pointwise_hidden.device,
                )
                step_index = pointwise_time.argmax(dim=-1)[:, 0]
                for selected_step in step_index.unique().tolist():
                    rows = step_index == selected_step
                    pointwise_output[rows] = self.pointwise_time_heads[
                        selected_step
                    ](pointwise_hidden[rows])
            else:
                pointwise_output = pointwise_hidden
        if token_mask is None:
            output = self.net(coordinates, features)
            if pointwise_output is not None:
                output = output + pointwise_output
            if nodal_output is not None:
                output = output + nodal_output
            return output

        mask = token_mask.to(features.dtype)
        if bool(token_mask.to(torch.bool).all()):
            output = self.net(coordinates, features)
            if pointwise_output is not None:
                output = output + pointwise_output
            if nodal_output is not None:
                output = output + nodal_output
            return output * mask[..., None]

        output = features.new_zeros(*features.shape[:-1], 2)
        valid = token_mask.to(torch.bool)
        for row in range(features.shape[0]):
            node_count = int(valid[row].sum().item())
            if node_count == 0:
                continue
            prediction = self.net(
                coordinates[row : row + 1, :node_count],
                features[row : row + 1, :node_count],
            )
            if pointwise_output is not None:
                prediction = prediction + pointwise_output[
                    row : row + 1, :node_count
                ]
            if nodal_output is not None:
                prediction = prediction + nodal_output[
                    row : row + 1, :node_count
                ]
            output[row : row + 1, :node_count] = prediction
        return output * mask[..., None]


class FNO(nn.Module):
    """Structured-grid FNO wrapper using the full background mesh."""

    model_kind = "fno"

    def __init__(
        self,
        feature_dim=24,
        space_dim=2,
        output_dim=2,
        hidden_dim=128,
        layers=6,
        modes1=16,
        modes2=16,
        zero_output=False,
        geometry_feature_dim=0,
        source=None,
    ):
        super().__init__()
        self.geometry_feature_dim = int(geometry_feature_dim)
        self.net = FNO2D(
            space_dim=space_dim,
            n_layers=layers,
            n_hidden=hidden_dim,
            modes1=modes1,
            modes2=modes2,
            fun_dim=feature_dim,
            out_dim=output_dim,
        )
        if zero_output:
            nn.init.zeros_(self.net.fc2.weight)
            nn.init.zeros_(self.net.fc2.bias)

    @staticmethod
    def _grid_shape(coordinates):
        x_count = int(torch.unique(coordinates[0, :, 0]).numel())
        y_count = int(torch.unique(coordinates[0, :, 1]).numel())
        if x_count * y_count != coordinates.shape[1]:
            raise ValueError("FNO requires a complete structured background grid.")
        return y_count, x_count

    def forward(self, coordinates, features, token_mask=None):
        height, width = self._grid_shape(coordinates)
        output = self.net(coordinates, features, H=height, W=width)
        if token_mask is not None:
            output = output * token_mask.to(output.dtype)[..., None]
        return output


__all__ = ["FNO", "Model", "Transolver"]
