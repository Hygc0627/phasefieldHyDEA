#这段代码实现了一个基于 DeepONet (Deep Operator Network) 架构的深度学习模型，专门针对 2D 空间数据（如流体力学中的速度场或压力场）进行了定制。


import torch
import torch.nn as nn
import torch.nn.functional as F
from get_params import toCuda
from unet_parts import *


class trunkNet(nn.Module):
    def __init__(self,a,b,c,d):
        super(trunkNet,self).__init__()

        self.trunk = nn.Sequential(
            nn.Linear(a,b,bias=True),
            nn.ReLU(),
            nn.Linear(b,c,bias=True),
            nn.ReLU(),
            nn.Linear(c,d,bias=False)
        )

    def forward(self,x):
        x1 = self.trunk(x)  #[16384,500]
        x1 = x1.reshape(1,192,192,200)
        return x1


class branchFNN(nn.Module):
    def __init__(self,input,mid,out):
        super(branchFNN,self).__init__()
        self.branchfnn = nn.Sequential(
            nn.Linear(input,mid,bias=True),
            nn.ReLU(),
            nn.Linear(mid,out,bias=False)
        )

    def forward(self,x):
        return self.branchfnn(x)

class branchNet(nn.Module):
    def __init__(self,hidden_size2,bilinear=True):
        super(branchNet,self).__init__()
        self.hidden_size2 = hidden_size2
        self.bilinear = bilinear

        self.inc = DoubleConv(1, self.hidden_size2)
        self.down1 = Down(self.hidden_size2, 2 * self.hidden_size2)
        self.down2 = Down(2*self.hidden_size2, 4 * self.hidden_size2)
        self.down3 = Down(4 * self.hidden_size2, 8 * self.hidden_size2)
        factor = 2 if bilinear else 1
        self.down4 = Down(8 * self.hidden_size2, 16 * self.hidden_size2 // factor)
        self.up1 = Up(16 * self.hidden_size2, 8 * self.hidden_size2 // factor, bilinear)
        self.up2 = Up(8 * self.hidden_size2, 4 * self.hidden_size2 // factor, bilinear)
        self.up3 = Up(4 * self.hidden_size2, 2 * self.hidden_size2 // factor, bilinear)
        self.up4 = Up(2 * self.hidden_size2, self.hidden_size2, bilinear)
        self.outc = OutConv(self.hidden_size2, self.hidden_size2)

        self.branchfnn = branchFNN(40,100,200)

    def forward(self,x):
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

        x10 = x10.permute(0,2,3,1)

        x11 = self.branchfnn(x10)

        return x11

class DeepONet1(nn.Module):
    def __init__(self,hidden_size2,input_dim_trunk,midtrunk1,midtrunk2,outtrunk,bilinear):
        super(DeepONet1,self).__init__()

        self.branchnet = branchNet(hidden_size2,bilinear)
        self.trunknet = trunkNet(input_dim_trunk,midtrunk1,midtrunk2,outtrunk)

        self.bias_last_P = torch.as_tensor(torch.zeros(1))
        self.bias_last_P.requires_grad_ = True
        self.bias_last_P = toCuda(self.bias_last_P)

    def forward(self,x,t):

        branch_out1 = self.branchnet(x)
        trunk_out1 = self.trunknet(t)

        if branch_out1.shape[-1]!=trunk_out1.shape[-1]:
            raise AssertionError("Output sizes of branch net and trunk net do not match.")

        trunk_out1 = trunk_out1.reshape(192,192,200)

        P_out_final = torch.einsum('bijk,ijk->bij', branch_out1, trunk_out1)  # [bs,192,192]

        P_out_final = P_out_final.unsqueeze(-1)  #[bs,192,192,1]
        P_out_final = P_out_final.permute(0,3,1,2)  #[bs,1,192,192]

        return P_out_final







