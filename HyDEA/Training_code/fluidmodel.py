#get_Net(params) 训练脚本（main.py）不需要知道模型的具体类名，只需要调用 get_Net(params)
#这是一个继承自 nn.Module 的类，将DeepONet封装进来


import torch
import torch.nn as nn
import torch.nn.functional as F
from DeepONet import DeepONet1

def get_Net(params):
    if params.net == "fluid_model":
        net = fluid_model(params.hidden_size2, params.input_dim_trunk, params.midtrunk1, params.midtrunk2, params.outtrunk,params.bilinear)
    return net

class fluid_model(nn.Module):
    def __init__(self,hidden_size2,input_dim_trunk,midtrunk1,midtrunk2,outtrunk,bilinear):
        super(fluid_model,self).__init__()

        self.hidden_size2 = hidden_size2
        self.input_dim_trunk = input_dim_trunk
        self.midtrunk1 = midtrunk1
        self.midtrunk2 = midtrunk2
        self.outtrunk = outtrunk
        self.bilinear = bilinear

        self.deeponet = DeepONet1(self.hidden_size2,self.input_dim_trunk,self.midtrunk1,self.midtrunk2,self.outtrunk,self.bilinear)

    def forward(self,x,t):
        xp = self.deeponet(x,t)

        return xp
