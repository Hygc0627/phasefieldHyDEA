from petsc4py import PETSc
import scipy.sparse
import numpy as np
# 导入自定义模块，用于写入稀疏矩阵数据
from write_data import writeA_sparse 

# ==============================
# 1. 配置参数与文件路径
# ==============================
# 定义输出文件的路径和名称（不包含后缀，具体格式可能由writeA_sparse决定）
filenameDBNG = '/../../DBNG/DGsparse'   

# 设置 CFD (计算流体力学) 模拟的时间步长
dt = 0.002  

# ==============================
# 2. 读取 PETSc 二进制矩阵
# ==============================
# 创建一个 PETSc Viewer 对象，以只读模式 ('r') 打开二进制文件
# 注意：路径中的 '/../../' 是相对路径，指向存放 DBNGMatrix.bin 的位置
viewer = PETSc.Viewer().createBinary('/../../Matrix/DBNGMatrix.bin', 'r')

# 创建一个 PETSc 矩阵对象
mat_petsc = PETSc.Mat().create()

# 将二进制文件中的数据加载到 PETSc 矩阵对象中
mat_petsc.load(viewer)

# ==============================
# 3. 转换格式: PETSc -> SciPy
# ==============================
# 获取矩阵的维度（行数和列数）
rows, cols = mat_petsc.getSize()

# 提取 CSR (Compressed Sparse Row) 格式的数据
# getValuesCSR() 返回一个包含三个数组的元组
values = mat_petsc.getValuesCSR()

num = values[0]         # 对应 SciPy 的 indptr (行指针)：指示每一行非零元素的起始位置
col = values[1]         # 对应 SciPy 的 indices (列索引)：每个非零元素所在的列
valueresult = values[2] # 对应 SciPy 的 data：实际的非零元素数值

# 利用提取的数据构建 SciPy 的 CSR 稀疏矩阵
# 构造函数格式: csr_matrix((data, indices, indptr), shape=(M, N))
DBNG_scipy = scipy.sparse.csr_matrix((valueresult, col, num), shape=(rows, cols))

# ==============================
# 4. 数学运算与处理
# ==============================
# 对矩阵进行物理量计算：除以时间步长 dt 并取反
# 公式: DG = - (DBNG / dt)
# 这种操作通常见于时间离散化方程，将累积量转换为变化率
DG_scipy = -1 * DBNG_scipy / dt

# ==============================
# 5. 保存结果
# ==============================
# 调用自定义函数将处理后的矩阵写入磁盘
# 参数解释:
#   - DG_scipy: 要保存的稀疏矩阵数据
#   - filenameDBNG: 输出文件名
#   - 'f': 可能代表数据精度格式 (float) 或文件格式标识 (fortran order 等)
writeA_sparse(DG_scipy, filenameDBNG, 'f')

print(f"处理完成。矩阵已保存至: {filenameDBNG}")