import struct
import numpy as np
import scipy.sparse as sparse

def readA_sparse(filenameA, dtype='d', sparse_type='csr', shape=None):
    '''
    功能: 从自定义二进制文件中读取稀疏矩阵
    参数:
        filenameA: 文件路径
        dtype: 数据精度 ('d' 为双精度 8字节, 'f' 为单精度 4字节)
        sparse_type: 目标稀疏矩阵类型 ('csr', 'coo', 'csc')
        shape: 强制指定矩阵形状 (可选)
    '''
    
    # 初始化列表
    cols = []
    outerIdxPtr = []
    rows = []
    
    # 确定单个浮点数的字节长度
    if dtype == 'd':
        len_data = 8
    elif dtype == 'f':
        len_data = 4
    
    # === 1. 读取二进制文件 ===
    with open(filenameA, 'rb') as f:
        length = 4  # 整数 (int) 通常占 4 个字节
        
        # --- 读取文件头 (Header) ---
        b = f.read(length)
        num_rows = struct.unpack('i', b)[0]  # 行数
        
        b = f.read(length)
        num_cols = struct.unpack('i', b)[0]  # 列数
        
        b = f.read(length)
        nnz = struct.unpack('i', b)[0]       # 非零元素总数 (Number of Non-Zeros)
        
        b = f.read(length)
        outS = struct.unpack('i', b)[0]      # 行指针数组的长度 (通常是 num_rows + 1)
        
        b = f.read(length)
        innS = struct.unpack('i', b)[0]      # 冗余长度字段 (对应 write 代码中的 innS)
        
        # 预分配列表空间 (虽然比 append 快，但不如 numpy 直接读取快)
        data = [0.0] * nnz
        outerIdxPtr = [0] * outS
        cols = [0] * nnz
        rows = [0] * nnz
        
        # --- 读取数据体 (Body) ---
        # 1. 读取非零元素值
        for i in range(nnz):
            b = f.read(len_data)
            data[i] = struct.unpack(dtype, b)[0]
            
        # 2. 读取行指针 (对应 CSR 的 indptr)
        for i in range(outS): 
            length = 4
            b = f.read(length)
            outerIdxPtr[i] = struct.unpack('i', b)[0]
            
        # 3. 读取列索引 (对应 CSR 的 indices)
        for i in range(nnz): 
            length = 4
            b = f.read(length)
            cols[i] = struct.unpack('i', b)[0]

    # === 2. 数据重构 (CSR 指针 -> COO 行坐标) ===
    # 注意：这里强行补了一个 nnz 到末尾，是为了防止原文件 indptr 长度不足导致下方循环越界
    # 如果原文件 outS 已经是 num_rows + 1 且包含 nnz，这一步可能产生冗余，但通常无害
    outerIdxPtr = outerIdxPtr + [nnz]
    
    # 核心逻辑：将“压缩”的行指针展开为每个元素的行坐标
    # 例如 outerIdxPtr = [0, 2, 3] 表示第0行有2个元素，第1行有1个元素
    # 展开后 rows = [0, 0, 1]
    for ii in range(num_rows):
        # 将第 ii 行的所有元素在 rows 数组中标记为 ii
        rows[outerIdxPtr[ii]:outerIdxPtr[ii+1]] = [ii] * (outerIdxPtr[ii+1] - outerIdxPtr[ii])

    # === 3. 构建 SciPy 稀疏矩阵 ===
    if shape is None:
        shape = [num_rows, num_cols]
    
    # 根据指定的类型返回对应的矩阵对象
    # 这里的构造方式是 (data, (row_indices, col_indices))，这是 COO 格式的标准构造法
    if sparse_type.lower() == 'csr':
        return sparse.csr_matrix((data, (rows, cols)), dtype=dtype, shape=shape)
    elif sparse_type.lower() == 'coo':
        return sparse.coo_matrix((data, (rows, cols)), dtype=dtype, shape=shape)
    elif sparse_type.lower() == 'csc':
        return sparse.csc_matrix((data, (rows, cols)), dtype=dtype, shape=shape)
    else:
        raise Exception("Sparse type only supports coo or csr")
    
    