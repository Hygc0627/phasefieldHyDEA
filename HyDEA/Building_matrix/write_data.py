import struct
import scipy.io as io
import numpy as np

def writeA_sparse(A, filenameA, dtype='d'):
    '''
    功能: 将 SciPy CSR 稀疏矩阵保存为自定义二进制文件
    参数:
        A: scipy.sparse.csr_matrix 对象
        filenameA: 输出文件的路径
        dtype: 数据精度字符, 'd' 代表双精度 (8 bytes), 'f' 代表单精度 (4 bytes)
    '''
    
    # 1. 获取矩阵的基本属性
    # A.shape 返回 (行数, 列数)
    num_rows, num_cols = A.shape
    
    # A.nnz 是 Number of Non-Zero elements (非零元素总数)
    nnz = A.nnz
    
    # A.indptr 是 CSR 格式的行指针数组
    # 其长度通常为 num_rows + 1
    outS = len(A.indptr)

    # 这里定义了 innS = outS。
    # 在某些稀疏格式变体中可能区分内部/外部大小，但通过这里看，它仅仅是重复记录了 indptr 的长度。
    innS = outS

    # 2. 开始写入二进制文件
    # 'wb' 表示以二进制写入模式打开 (Write Binary)
    with open(filenameA, 'wb') as f:
        
        # --- 写入文件头 (Header) ---
        # 使用 struct.pack('i', value) 将整数打包为 4字节二进制数据
        
        # 写入行数
        b = struct.pack('i', num_rows)
        f.write(b)
        
        # 写入列数
        b = struct.pack('i', num_cols)
        f.write(b)
        
        # 写入非零元素总数
        b = struct.pack('i', nnz)
        f.write(b)
        
        # 写入行指针数组长度
        b = struct.pack('i', outS)
        f.write(b)
        
        # 再次写入长度 (可能是为了兼容某些旧的读取格式)
        b = struct.pack('i', innS)
        f.write(b)

        # --- 写入数据体 (Body) ---
        
        # 3. 写入非零元素的值 (A.data)
        # 根据传入的 dtype ('d' 或 'f') 打包数据
        # 这是一个显式的 Python 循环，逐个写入数据
        for i in range(nnz):
            b = struct.pack(dtype, A.data[i])
            f.write(b)

        # 4. 写入行指针数组 (A.indptr)
        # 这些是索引，必须是整数 'i'
        for i in range(outS):
            b = struct.pack('i', A.indptr[i])
            f.write(b)

        # 5. 写入列索引数组 (A.indices)
        # 这些是索引，必须是整数 'i'
        for i in range(nnz):
            b = struct.pack('i', A.indices[i])
            f.write(b)

    # 文件操作在 with 块结束后自动关闭