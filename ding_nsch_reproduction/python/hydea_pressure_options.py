HYDEA_OPTIONS = {
    # ICPCG settings (PETSc)
    "ksp_type": "cg",
    "pc_type": "icc",
    "norm_type": "unpreconditioned",

    # HyDEA alternating strategy
    # 默认按论文设置：ICPCG 少量步、DLSM 若干步交替
    "num_icpcg": 3,
    "num_dlsm": 2,
    "max_rounds": 100,
    # 外层整体残差阈值（用于 ICPCG+DLSM 交替收敛判断）
    "atol": 1.0e-6,

    # 纯 ICPCG（num_dlsm=0 且 max_rounds=1）时，
    # 使用下列 PETSc 容差，让其行为成为 petsc_pressure_solver.py 的子集
    "rtol": 1.0e-8,
    "ksp_atol": 1.0e-50,
    "max_it": 1000,

    # DeepONet model
    "model_resolution": 192,
    "model_path": "",

    # Logging
    "monitor": True,
    "monitor_stdout": False,
}
