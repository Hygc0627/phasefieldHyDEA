"""
DeepONet model for HyDEA pressure solver.
Adapted from HyDEA (Bai & Bian 2025) with configurable resolution.
"""

import torch
import torch.nn as nn
import numpy as np
from unet_parts import DoubleConv, Down, Up, OutConv


class TrunkNet(nn.Module):
    def __init__(self, input_dim, mid1, mid2, output_dim):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, mid1, bias=True),
            nn.ReLU(),
            nn.Linear(mid1, mid2, bias=True),
            nn.ReLU(),
            nn.Linear(mid2, output_dim, bias=False),
        )

    def forward(self, x, nx, ny):
        out = self.trunk(x)
        return out.reshape(1, ny, nx, -1)


class BranchFNN(nn.Module):
    def __init__(self, input_dim, mid, output_dim):
        super().__init__()
        self.branchfnn = nn.Sequential(
            nn.Linear(input_dim, mid, bias=True),
            nn.ReLU(),
            nn.Linear(mid, output_dim, bias=False),
        )

    def forward(self, x):
        return self.branchfnn(x)


class BranchNet(nn.Module):
    def __init__(self, hidden_size2, bilinear=False):
        super().__init__()
        self.inc = DoubleConv(1, hidden_size2)
        self.down1 = Down(hidden_size2, 2 * hidden_size2)
        self.down2 = Down(2 * hidden_size2, 4 * hidden_size2)
        self.down3 = Down(4 * hidden_size2, 8 * hidden_size2)
        factor = 2 if bilinear else 1
        self.down4 = Down(8 * hidden_size2, 16 * hidden_size2 // factor)
        self.up1 = Up(16 * hidden_size2, 8 * hidden_size2 // factor, bilinear)
        self.up2 = Up(8 * hidden_size2, 4 * hidden_size2 // factor, bilinear)
        self.up3 = Up(4 * hidden_size2, 2 * hidden_size2 // factor, bilinear)
        self.up4 = Up(2 * hidden_size2, hidden_size2, bilinear)
        self.outc = OutConv(hidden_size2, hidden_size2)
        self.branchfnn = BranchFNN(hidden_size2, 100, 200)

    def forward(self, x):
        x = x.float()
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x6 = self.up1(x5, x4)
        x7 = self.up2(x6, x3)
        x8 = self.up3(x7, x2)
        x9 = self.up4(x8, x1)
        x10 = self.outc(x9)
        x10 = x10.permute(0, 2, 3, 1)
        x11 = self.branchfnn(x10)
        return x11


class DeepONet(nn.Module):
    def __init__(
        self,
        hidden_size2=40,
        input_dim_trunk=2,
        midtrunk1=100,
        midtrunk2=100,
        outtrunk=200,
        bilinear=False,
    ):
        super().__init__()
        self.branchnet = BranchNet(hidden_size2, bilinear)
        self.trunknet = TrunkNet(input_dim_trunk, midtrunk1, midtrunk2, outtrunk)

    def forward(self, x, trunk_input, nx, ny):
        branch_out = self.branchnet(x)
        trunk_out = self.trunknet(trunk_input, nx, ny)
        trunk_out = trunk_out.reshape(ny, nx, -1)
        out = torch.einsum("bijk,ijk->bij", branch_out, trunk_out)
        return out.unsqueeze(1)


class FluidModel(nn.Module):
    """Wrapper matching HyDEA's fluid_model structure for state_dict compatibility."""

    def __init__(self, **kwargs):
        super().__init__()
        self.deeponet = DeepONet(**kwargs)

    def forward(self, x, trunk_input, nx, ny):
        return self.deeponet(x, trunk_input, nx, ny)


def build_trunk_input(nx, ny, device="cpu"):
    xs = np.linspace(0, 1, nx, dtype=np.float32)
    ys = np.linspace(0, 1, ny, dtype=np.float32)
    grid = np.vstack([xx.ravel() for xx in np.meshgrid(xs, ys)]).T
    return torch.from_numpy(grid).to(device)


def load_model(state_path, device="cpu"):
    model = FluidModel(
        hidden_size2=40,
        input_dim_trunk=2,
        midtrunk1=100,
        midtrunk2=100,
        outtrunk=200,
        bilinear=False,
    )
    state = torch.load(state_path, map_location=device)
    model_dict = state["model0"]
    model.load_state_dict(model_dict)
    model.to(device)
    model.eval()
    return model
