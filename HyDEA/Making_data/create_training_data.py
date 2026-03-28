import numpy as np
import scipy
import time
import scipy.linalg
from read_data import readA_sparse
import pickle

# ============================
# Lanczos 算法实现, making data for training using Lanczos
# ============================
def _lanczos_algorithm(A, init_v, num_ritz_vec, ortho_iters=0, cut_off_tol=1e-10):
    """
    输入:
        A: 大型稀疏矩阵 (N x N)
        init_v: 初始向量
        num_ritz_vec: 需要生成的 Ritz 向量数量 (迭代步数 m)
        ortho_iters: 正交化迭代次数 (若为 np.inf 则全正交化)
    输出:
        V: Krylov 子空间的基向量 (m x N)
        alpha: 三对角矩阵的主对角线元素
        beta: 三对角矩阵的次对角线元素
    """
    assert A.shape[0] == A.shape[1], "A is not square"
    n = A.shape[0]
    m = num_ritz_vec
    
    # V 用于存储基向量，形状为 (m, n)
    V = np.zeros((m, n))
    alpha = np.zeros(m)
    beta = np.zeros(m-1)
    
    # 初始化第一个向量（归一化）
    V[0] = init_v / np.linalg.norm(init_v)
    
    # 第一步 Lanczos 迭代
    w = A @ V[0]
    alpha[0] = w.dot(V[0])
    w = w - alpha[0] * V[0]

    # 后续迭代循环
    for j in range(1, m):
        print(j) # 打印当前进度
        beta[j-1] = np.linalg.norm(w)
        
        # 检查是否收敛（不变子空间），若 beta 接近 0 则截断
        if beta[j-1] < cut_off_tol:
            print("Cut off at", j)
            return V[:j], alpha[:j], beta[:j-1]
        else:
            V[j] = w / beta[j-1]
            
        # 标准 Lanczos 递归公式: w = A*v_j - beta*v_{j-1}
        w = A @ V[j]
        alpha[j] = w.dot(V[j])
        w = w - alpha[j] * V[j] - beta[j-1] * V[j-1]
        
        # 确定重正交化的范围
        it = min(max(j-1, 0), ortho_iters)

        # 全重正交化 (Fully reorthogonalized)
        # 针对之前所有的基向量进行 Gram-Schmidt 正交化，防止数值发散
        for k in reversed(range(it)):
            w = w - V[k].dot(w) * V[k]
            
    return V, alpha, beta

# ============================
# 计算 Ritz 向量
# ============================
def createRitzVec(A, rhs, num_ritz_vectors, ortho=True):
    print("Lanczos Iteration is running...")
    start = time.time()
    
    # 运行 Lanczos 算法获取三对角矩阵 (diagonal, sub_diagonal) 和基底 W
    if ortho:
        # np.inf 开启完全重正交化
        W, diagonal, sub_diagonal = _lanczos_algorithm(A, rhs, num_ritz_vectors, np.inf)
    else:
        W, diagonal, sub_diagonal = _lanczos_algorithm(A, rhs, num_ritz_vectors, 0)
    print("Lanczos Iteration took", time.time() - start, 's')
    
    print("Calculating eigenvectors of the tridiagonal matrix")
    start = time.time()
    # 求解三对角矩阵的特征值分解
    # Q 是三对角矩阵的特征向量
    ritz_vals, Q = scipy.linalg.eigh_tridiagonal(diagonal, sub_diagonal, select='a')
    print("Calculating eigenvectors took", time.time() - start, 's')
    
    # 将小矩阵的特征向量 Q 映射回大矩阵空间
    # Ritz Vectors = W^T * Q
    ritz_vectors = (W.T @ Q[:, :num_ritz_vectors]).T # 最终形状 m x n
    return ritz_vals, ritz_vectors


# ============================
# 创建训练数据 (RHS)
# ============================
def createTrainingData(ritz_vectors, sample_size, nxn):
    small_matmul_size = sample_size

    # 计算批次 (当前逻辑 for_outside 基本为 1)
    for_outside = int(sample_size/small_matmul_size)
    b_rhs_temp = np.zeros([small_matmul_size, nxn])
    
    # 设定截断点：前 60% 的向量将被赋予更高的权重
    cut_idx = int(num_ritz_vectors * 0.6)
    sample_size = small_matmul_size 
    coef_matrix = np.zeros([len(ritz_vectors), sample_size])

    for it in range(for_outside):
        # 1. 生成正态分布的随机系数
        coef_matrix[:] = np.random.normal(0, 1, [len(ritz_vectors), sample_size])
        
        # 2. 权重调整：放大前 60% Ritz 向量的系数 (乘以 9)
        # 这通常是为了让生成的数据集中包含更多低频/主导模态的信息
        coef_matrix[0:cut_idx] *= 9
        
        # 3. 线性组合：生成数据 b = Coeff^T * RitzVectors
        b_rhs_temp[:] = coef_matrix.T @ ritz_vectors
        
        # 设定当前批次的索引范围
        l_b = small_matmul_size * it
        r_b = small_matmul_size * (it+1)

        # 4. 归一化每个生成的向量
        for i in range(l_b, r_b):
            b_rhs_temp[i-l_b] = b_rhs_temp[i-l_b]/np.linalg.norm(b_rhs_temp[i-l_b])
            
    print(b_rhs_temp.shape)
    return b_rhs_temp


# ============================
# 主程序
# ============================
projDir = '../../..'

# 读取系数矩阵 (Matrix A)
filenameA = '../../../DBNG'+'/DGsparse'  
A = readA_sparse(filenameA,'f','csr') 

# 参数设置
num_ritz_vectors = 7000  # Lanczos 迭代步数 (非常大，计算会很耗时)
num_rhs = 54000          # 要生成的训练样本数量
N = 192                  # 网格分辨率 (矩阵大小为 192*192 = 36864)

if __name__ == '__main__':
    # 初始化一个随机向量，并乘以 A 一次作为起始点
    rand_vec_x_init = np.random.normal(0,1,[N**2])
    rand_vec_x_init_used = A.dot(rand_vec_x_init)

    # 1. 计算 A 的 Ritz 向量 (近似特征向量)
    ritz_vals, ritz_vectors = createRitzVec(A, rand_vec_x_init_used, num_ritz_vectors)
    
    # 2. 基于 Ritz 向量合成训练数据集 b_rhs
    b_rhs_temp = createTrainingData(ritz_vectors, num_rhs, N**2)

    # 3. 将生成的数据集保存为 pickle 文件
    f = open(projDir + '/b_rhs/' + '_b_rhs', 'wb')
    pickle.dump(b_rhs_temp, f)
    f.close()