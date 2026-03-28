import numpy as np
from scipy.sparse import csr_matrix
import scipy.sparse
import petsc4py
from petsc4py import PETSc
from petsc4py.PETSc import Mat
from petsc4py.PETSc import Vec
import sys
import torch
from get_params import params,toCuda,toCpu,get_hyperparam_fluid
from Logger import Logger
from fluidmodel import get_Net
import time


#The path of this example
projDir = '/home/baiheming/pIBMtimeD/petibm/PetIBM/examples/navierstokesHyDEA/192cavity'

#batch_size_use = params.batchsize_use
#dataset_size_use = params.dataset_size_use

imagexsize = params.imagexsize
imageysize = params.imageysize

#The trained model
model = toCuda(get_Net(params))
logger = Logger(get_hyperparam_fluid(params),use_csv=False,use_tensorboard=False)
date_time,index = logger.load_state(model,None,datetime=params.load_date_time,index=params.load_index)
print(f"loaded:{date_time}, index:{index}")
model.eval()

#Construct trunk net
trunkin = torch.zeros([imagexsize*imageysize,2])
locations = []
locations.append(np.linspace(0,1,imagexsize,dtype=np.float32))
locations.append(np.linspace(0,1,imageysize,dtype=np.float32))

location = np.vstack([xx.ravel() for xx in np.meshgrid(*locations)]).T  #[point,2]
trunki_tensor = torch.from_numpy(np.float32(location))
trunkin = trunki_tensor
trunkin = toCuda(trunkin)

atol = 1*1e-6  #termination criterion
max_it = 800
dt = 0.002  #CFD time step

petsc4py.init(sys.argv)

Num_CGtype = 3
Num_DLSM = 2

viewer = PETSc.Viewer().createBinary(projDir+'/Matrix/DBNGMatrix.bin', 'r')
mat_petsc = PETSc.Mat().create()
mat_petsc.load(viewer)
rows, cols = mat_petsc.getSize()
values = mat_petsc.getValuesCSR()
num = values[0]
col = values[1]
valueresult = values[2]

DBNG_scipy = scipy.sparse.csr_matrix((valueresult,col,num),shape=(rows,cols))
A_scipy = -1*DBNG_scipy/dt

A_scipy_coo = A_scipy.tocoo()

values_scipy = A_scipy_coo.data
indices = np.vstack((A_scipy_coo.row,A_scipy_coo.col))
i = torch.LongTensor(indices)
v = torch.FloatTensor(values_scipy)
shape = A_scipy_coo.shape

A_torch = toCuda(torch.sparse.FloatTensor(i,v,torch.Size(shape)))

residuals=[]
residuals_array=[]


def monitor1(ksp, its, rnorm):
    residuals.append(rnorm)
    print('its:',its, 'r_norm:',rnorm)


# HyDEA
def HyDEA(dP_numpy_array,rhs2_numpy_array):

    residuals.clear()
    residuals_array.clear()

    time_b = []

    vec_petsc_rhs2 = PETSc.Vec().create()
    vec_petsc_dP = PETSc.Vec().create()

    vec_petsc_rhs2.setType(PETSc.Vec.Type.SEQ)
    vec_petsc_rhs2.setSizes(rhs2_numpy_array.size)
    vec_petsc_rhs2.setArray(rhs2_numpy_array)

    vec_petsc_dP.setType(PETSc.Vec.Type.SEQ)
    vec_petsc_dP.setSizes(dP_numpy_array.size)
    vec_petsc_dP.setArray(dP_numpy_array)

    vec_petsc_rhs2 = vec_petsc_rhs2 / (-1 * dt)

    rhs = vec_petsc_rhs2.getArray().reshape(-1,1)

    vec_petsc_rhs2.assemblyBegin()
    vec_petsc_rhs2.assemblyEnd()

    vec_petsc_dP.assemblyBegin()
    vec_petsc_dP.assemblyEnd()

    petsc_mat_A = Mat().createAIJ(size=A_scipy.shape, csr=(A_scipy.indptr, A_scipy.indices, A_scipy.data))
    petsc_mat_A.assemblyBegin()
    petsc_mat_A.assemblyEnd()

    ksp = PETSc.KSP()
    ksp.create(comm=petsc_mat_A.getComm())
    ksp.setType(PETSc.KSP.Type.CG)
    ksp.getPC().setType(PETSc.PC.Type.ICC)

    ksp.setInitialGuessNonzero(True)

    ksp.setNormType(PETSc.KSP.NormType.NORM_UNPRECONDITIONED)
    ksp.setTolerances(rtol=1e-9,atol=atol, divtol=None, max_it=Num_CGtype)

    ksp.setOperators(petsc_mat_A)
    ksp.setFromOptions()

    ksp.setMonitor(monitor1)

    start_time = time.perf_counter()

    ksp.solve(vec_petsc_rhs2, vec_petsc_dP)  #solve

    if residuals[-1] <= atol:
        end_time = time.perf_counter()
        time_b.append(end_time-start_time)
        return vec_petsc_dP,residuals,time_b,residuals_array

    h = Num_CGtype

    while h >=1 and h< max_it:
        x = vec_petsc_dP.getArray().reshape(-1, 1)
        rhs_tensor = toCuda(torch.tensor(rhs).float())

        if (h+Num_DLSM)%(Num_CGtype+Num_DLSM) == 0:
            p_list = []
            Ap = []
            alfa = []

            DLSM_count = 0

            x_init_tensor = toCuda(torch.tensor(x).float())
            r_t = rhs_tensor.reshape(1,imageysize*imagexsize) - torch.matmul(x_init_tensor.reshape(1,imageysize*imagexsize),A_torch)

            r_t = r_t.reshape(1, 1, imageysize, imagexsize)
            r_norm = r_t / r_t.norm().item()
            r_norm = r_norm.float()

            q = model(r_norm,trunkin)
            q_used = q.clone().detach()

            r_t = r_t.reshape(imageysize*imagexsize,1)

            q_used = q_used.reshape(imageysize*imagexsize,1)

            rq = torch.matmul(q_used.t(), r_t)
            Aq = torch.matmul(q_used.t(), A_torch)
            qAq = torch.matmul(Aq, q_used)
            alpha = toCpu(rq / qAq).item()

            p_list.append(q_used)
            Ap.append(Aq)
            alfa.append(qAq)

            q_used = toCpu(q_used)
            q_used_numpy = q_used.numpy()

            #Update
            x += alpha*q_used_numpy
            r = rhs - A_scipy@x

            r_norm = np.linalg.norm(r, 2)
            h += 1
            print("Num_DLSM_Interation:", h, "r_norm:", r_norm)
            residuals.append(r_norm)

            if r_norm <= atol:
                end_time = time.perf_counter()
                time_b.append(end_time - start_time)
                return x.astype(np.float64), residuals,time_b,residuals_array

            DLSM_count += 1

            while DLSM_count < Num_DLSM:
                x_init_tensor = toCuda(torch.tensor(x).float())
                r_t = rhs_tensor.reshape(1, imageysize * imagexsize) - torch.matmul(x_init_tensor.reshape(1, imageysize * imagexsize), A_torch)

                r_t = r_t.reshape(1, 1, imageysize, imagexsize)
                r_norm = r_t / r_t.norm().item()
                r_norm = r_norm.float()

                q = model(r_norm, trunkin)
                q_used = q.clone().detach()

                r_t = r_t.reshape(imageysize * imagexsize, 1)

                q_used = q_used.reshape(imageysize * imagexsize, 1)

                rq = torch.matmul(q_used.t(), r_t)
                Aq = torch.matmul(q_used.t(), A_torch)
                qAq = torch.matmul(Aq, q_used)
                alpha = toCpu(rq / qAq).item()

                q_used = toCpu(q_used)
                q_used_numpy = q_used.numpy()

                #Update
                x += alpha*q_used_numpy
                r = rhs - A_scipy @ x

                DLSM_count += 1

                r_norm = np.linalg.norm(r, 2)
                h += 1
                print("Num_DLSM_Interation:", h, "r_norm:", r_norm)
                residuals.append(r_norm)

                if r_norm <= atol:
                    end_time = time.perf_counter()
                    time_b.append(end_time - start_time)
                    return x.astype(np.float64), residuals, time_b, residuals_array

        #CG-type
        else:
            x_copy = x.flatten()
            vec_petsc_dP.setArray(x_copy)
            ksp.solve(vec_petsc_rhs2, vec_petsc_dP)  #solve

            if residuals[-1] < atol:
                end_time = time.perf_counter()
                time_b.append(end_time - start_time)
                return vec_petsc_dP,residuals,time_b,residuals_array

            h += Num_CGtype

    end_time = time.perf_counter()
    time_b.append(end_time - start_time)

    return vec_petsc_dP,residuals,time_b,residuals_array


