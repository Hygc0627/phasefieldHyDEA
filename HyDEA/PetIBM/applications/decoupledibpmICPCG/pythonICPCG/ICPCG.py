import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import pickle

from scipy.sparse import csr_matrix
import scipy.sparse
import petsc4py
from petsc4py import PETSc
from petsc4py.PETSc import Mat
from petsc4py.PETSc import Vec

import sys
import copy
import time


#这两个量在python部分给出
max_it = 10000
atol_origin = 1*1e-6
dt = 0.002  #Time step of CFD

petsc4py.init(sys.argv)

projDir = '/.../.../...'   #Directory of your examples
viewer = PETSc.Viewer().createBinary(projDir+'/Matrix/DBNGMatrix.bin', 'r')

mat_petsc = PETSc.Mat().create()
mat_petsc.load(viewer)
rows, cols = mat_petsc.getSize()

values = mat_petsc.getValuesCSR()
num = values[0]
col = values[1]
valueresult = values[2]

DBNG_scipy = scipy.sparse.csr_matrix((valueresult,col,num),shape=(rows,cols))
DG_scipy = -1*DBNG_scipy/dt

residuals = []
residuals_array=[]


def monitor(ksp,its,rnorm):
    residuals.append(rnorm)
    print("Iteration number:", its, "，r_norm:", rnorm)


def ICPCG(dP_numpy_array,rhs2_numpy_array):

    residuals.clear()

    time_b = []

    vec_petsc_rhs2 = PETSc.Vec().create()
    vec_petsc_dP = PETSc.Vec().create()

    vec_petsc_rhs2.setType(PETSc.Vec.Type.SEQ)
    vec_petsc_rhs2.setSizes(rhs2_numpy_array.size)
    vec_petsc_rhs2.setArray(rhs2_numpy_array)

    vec_petsc_dP.setType(PETSc.Vec.Type.SEQ)
    vec_petsc_dP.setSizes(dP_numpy_array.size)
    vec_petsc_dP.setArray(dP_numpy_array)

    vec_petsc_rhs2 = vec_petsc_rhs2/(-1*dt)

    vec_petsc_rhs2.assemblyBegin()
    vec_petsc_rhs2.assemblyEnd()

    vec_petsc_dP.assemblyBegin()
    vec_petsc_dP.assemblyEnd()

    petsc_mat_A = Mat().createAIJ(size=DG_scipy.shape, csr=(DG_scipy.indptr, DG_scipy.indices, DG_scipy.data))
    petsc_mat_A.assemblyBegin()
    petsc_mat_A.assemblyEnd()

    ksp = PETSc.KSP()
    ksp.create(comm=petsc_mat_A.getComm())
    ksp.setType(PETSc.KSP.Type.CG)
    ksp.getPC().setType(PETSc.PC.Type.ICC)

    ksp.setInitialGuessNonzero(True)

    ksp.setNormType(PETSc.KSP.NormType.NORM_UNPRECONDITIONED)
    ksp.setTolerances(rtol=1e-9,atol=atol_origin, divtol=None, max_it=max_it)

    ksp.setOperators(petsc_mat_A)
    ksp.setFromOptions()

    ksp.setMonitor(monitor)

    start_time = time.perf_counter()

    ksp.solve(vec_petsc_rhs2, vec_petsc_dP)

    end_time = time.perf_counter()

    time_b.append(end_time - start_time)

    return vec_petsc_dP,residuals,time_b,residuals_array  