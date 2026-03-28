#封装训练数据，并提供随机采样功能以生成“小批量”（Mini-batch）数据供神经网络训练使用。


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Dataset:
    def __init__(self,batchsize,fluiddata_train_dict,imagexsize,imageysize,dataset_train):

        self.batchsize = batchsize
        self.fluiddata_train_dict = fluiddata_train_dict
        self.imagexsize = imagexsize
        self.imageysize = imageysize
        self.dataset_train_size = dataset_train
        self.train_dataset_input = self.fluiddata_train_dict[0:self.dataset_train_size,0:1,:,:]
        self.make_dataset_train(self.train_dataset_input)

    def make_dataset_train(self,input):
        self.train_input_tensor = torch.from_numpy(input)

    def minibatch_train_method(self):
        self.indices_train = np.random.choice(self.dataset_train_size,self.batchsize,replace=False)
        self.indices_train = torch.tensor(self.indices_train)

        return self.train_input_tensor[self.indices_train]

