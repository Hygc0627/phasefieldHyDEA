from dataset import Dataset
from fluidmodel import fluid_model,get_Net
from torch.optim import Adam
import torch
import numpy as np
from get_params import params,toCuda,toCpu,get_hyperparam_fluid
from Logger import Logger
import pickle
from samalgorithm import SAM
from read_data import readA_sparse


#Coefficient matrix input
filenameA = '/../../DBNG'+'/DGsparse'  #Coefficient matrix position
A = readA_sparse(filenameA,'f','coo')

values = torch.tensor(A.data,dtype=torch.float32)
indices = torch.tensor([A.row,A.col],dtype = torch.int64)
A_torch = toCuda(torch.sparse_coo_tensor(indices,values,A.shape))


#Dataset location
projDir = '/../..'
f = open(projDir +'/b_rhs/' +'_b_rhs','rb')
fluiddata_train = pickle.load(f)
f.close()

data_size = fluiddata_train.shape[0]

torch.manual_seed(0)
torch.set_num_threads(4)
np.random.seed(0)

epochs = params.num_epochs
batch_num = params.num_batches_per_epoch
batch_size = params.batch_size

input_dim_trunk = params.input_dim_trunk
imagexsize = params.imagexsize
imageysize = params.imageysize

bilinear = params.bilinear

fluiddata_train_used = fluiddata_train.reshape(data_size,1,imageysize,imagexsize)

rho = params.rho

dataset_train = params.dataset_size_train

#Initialize training data
dataset = Dataset(batch_size,fluiddata_train_used,imagexsize,imageysize,dataset_train)

model = toCuda(get_Net(params))

paras_model = model.parameters()
base_optimizer = Adam(model.parameters(), lr=params.lr1)
optimizer = SAM(model,paras_model,base_optimizer,rho) #SAM lgorithm
optimizer0 = optimizer.base_optimizer

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer0,T_max=params.num_epochs)

logger = Logger(get_hyperparam_fluid(params), use_csv=False, use_tensorboard=False)
if params.load_latest or params.load_date_time is not None or params.load_index is not None:
    if params.load_optimizer:
        params.load_date_time, params.load_index = logger.load_state(model,optimizer,params.load_date_time,params.load_index)
    else:
        params.load_date_time, params.load_index = logger.load_state(model,None,params.load_date_time,params.load_index)
    params.load_index = int(params.load_index)
    print(f"loaded: {params.load_date_time}, {params.load_index}")


params.load_index = 0 if params.load_index is None else params.load_index

#Trunknet_input
trunkin = torch.zeros([imagexsize*imageysize,2])
locations = []
locations.append(np.linspace(0,1,imagexsize,dtype=np.float32))
locations.append(np.linspace(0,1,imageysize,dtype=np.float32))

location = np.vstack([xx.ravel() for xx in np.meshgrid(*locations)]).T  #[point,2]

trunkin_tensor = torch.from_numpy(np.float32(location))
trunkin = trunkin_tensor
trunkin = toCuda(trunkin)

def loss_fun(x):
    return torch.pow(x,2)

def loss_fuse(train_bs_inputdata,model,trunkin,batch_size,imageysize,imagexsize,A_torch):

    train_bs_output_fr = model(train_bs_inputdata, trunkin)  # [bs,1,imageysize,imagexsize]

    a = train_bs_inputdata.reshape(batch_size, imagexsize*imageysize).contiguous()
    mout = train_bs_output_fr.reshape(batch_size, imagexsize*imageysize).contiguous()
    b = mout @ A_torch

    r = a - b

    loss_total = torch.mean(loss_fun(r), dim=(0, 1))

    return loss_total


def backward_f(loss):
    return loss.backward()

for epoch in range(params.load_index,params.num_epochs):
    for i in range(params.num_batches_per_epoch):
        print(f"{epoch} / {params.num_epochs}: {i}")

        train_bs_inputdata = toCuda(dataset.minibatch_train_method())  #[bs,1,imageysize,imagexsize]
        paras = [train_bs_inputdata,trunkin, batch_size, imageysize, imagexsize, model, loss_fuse, backward_f,A]
        optimizer.paras = paras
        optimizer.step(True)

        loss_total = optimizer.loss_total

        print(f"loss_total: {loss_total.detach().cpu().numpy()}")

    scheduler.step()

    if params.log:
        logger.save_state(model,optimizer0,epoch+1)


