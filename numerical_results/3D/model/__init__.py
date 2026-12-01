import torch
from torch import nn

from .Fno_Mesh import FNO2D
from .Transolver_Irregular_Mesh import Model


class Transolver(nn.Module):
    """Compatibility wrapper around the canonical Transolver in model/."""

    model_kind = "transolver"

    def __init__(
        self,
        feature_dim=32,
        space_dim=3,
        output_dim=3,
        hidden_dim=128,
        layers=6,
        heads=8,
        slice_num=64,
        mlp_ratio=2,
        dropout=0.0,
        zero_output=False,
        source=None,
    ):
        super().__init__()
        self.net = Model(
            space_dim=space_dim,
            n_layers=layers,
            n_hidden=hidden_dim,
            dropout=dropout,
            n_head=heads,
            fun_dim=feature_dim,
            out_dim=output_dim,
            slice_num=slice_num,
            mlp_ratio=mlp_ratio,
        )
        self.output_dim = output_dim
        if zero_output:
            final_block = self.net.blocks[-1]
            if hasattr(final_block, "mlp2"):
                nn.init.zeros_(final_block.mlp2.weight)
                nn.init.zeros_(final_block.mlp2.bias)

    def forward(self, coordinates, features, token_mask=None):
        if token_mask is None:
            return self.net(coordinates, features)

        mask = token_mask.to(features.dtype)
        if bool(token_mask.to(torch.bool).all()):
            return self.net(coordinates, features) * mask[..., None]

        output = features.new_zeros(*features.shape[:-1], self.output_dim)
        valid = token_mask.to(torch.bool)
        for row in range(features.shape[0]):
            node_count = int(valid[row].sum().item())
            if node_count == 0:
                continue
            prediction = self.net(
                coordinates[row : row + 1, :node_count],
                features[row : row + 1, :node_count],
            )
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
        source=None,
    ):
        super().__init__()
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
