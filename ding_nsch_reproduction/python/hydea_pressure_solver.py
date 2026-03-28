#!/usr/bin/env python3
"""
HyDEA pressure Poisson solver: alternates ICPCG (PETSc) with DLSM (DeepONet).
Implements the hybrid strategy from Bai & Bian (2025), arXiv:2506.03016.
"""

import argparse
import importlib.util
import sys
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp

# Ensure the python/ directory is on the path so local modules are found.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from petsc4py import PETSc

from hydea_deeponet import load_model, build_trunk_input


# ---------------------------------------------------------------------------
# Helpers shared with petsc_pressure_solver.py
# ---------------------------------------------------------------------------

def load_options(path: Path):
    spec = importlib.util.spec_from_file_location("hydea_pressure_options", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load HyDEA options file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    options = getattr(module, "HYDEA_OPTIONS", None)
    if options is None:
        raise RuntimeError("HYDEA_OPTIONS dict missing in options file")
    return options


def read_triplets(path: Path):
    with path.open("r", encoding="utf-8") as f:
        header = f.readline().split()
        nrows, ncols, nnz = map(int, header)
        rows, cols, vals = [], [], []
        for line in f:
            r, c, v = line.split()
            rows.append(int(r))
            cols.append(int(c))
            vals.append(float(v))
    if len(rows) != nnz:
        raise RuntimeError(f"triplet count mismatch: expected {nnz}, got {len(rows)}")
    return nrows, ncols, rows, cols, vals


def read_vector(path: Path):
    with path.open("r", encoding="utf-8") as f:
        n = int(f.readline().strip())
        values = [float(line.strip()) for line in f if line.strip()]
    if len(values) != n:
        raise RuntimeError(f"vector length mismatch: expected {n}, got {len(values)}")
    return values


def resolve_norm_type(name: str):
    mapping = {
        "default": PETSc.KSP.NormType.DEFAULT,
        "none": PETSc.KSP.NormType.NONE,
        "preconditioned": PETSc.KSP.NormType.PRECONDITIONED,
        "unpreconditioned": PETSc.KSP.NormType.UNPRECONDITIONED,
        "natural": PETSc.KSP.NormType.NATURAL,
    }
    key = name.strip().lower()
    if key not in mapping:
        raise RuntimeError(f"unsupported PETSc norm type: {name}")
    return mapping[key]


# ---------------------------------------------------------------------------
# DLSM iteration (Algorithm 1 from the paper)
# ---------------------------------------------------------------------------

def dlsm_iteration(model, trunk_input, M_scipy, x_np, rhs_np, nx, ny, device):
    """One DLSM iteration: predict search direction via DeepONet, line-search update.

    Returns updated (x_np, r_np, rnorm).
    """
    r_np = rhs_np - M_scipy.dot(x_np)
    rnorm = np.linalg.norm(r_np)
    if rnorm < 1e-30:
        return x_np, r_np, rnorm

    r_normalised = r_np / rnorm

    model_res = model.deeponet.trunknet.trunk[0].in_features  # always 2
    native_nx = nx
    native_ny = ny

    model_nx = trunk_input.shape[0]
    # Infer model grid size from trunk_input length
    model_n = trunk_input.shape[0]
    model_side = int(round(np.sqrt(model_n)))
    model_nx = model_side
    model_ny = model_side

    need_interpolation = (nx != model_nx) or (ny != model_ny)

    if need_interpolation:
        r_2d = r_normalised.reshape(nx, ny)
        r_tensor = torch.from_numpy(r_2d).float().unsqueeze(0).unsqueeze(0)
        r_tensor = torch.nn.functional.interpolate(
            r_tensor, size=(model_ny, model_nx), mode="bilinear", align_corners=False
        )
    else:
        r_tensor = torch.from_numpy(
            r_normalised.reshape(1, 1, ny, nx)
        ).float()

    r_tensor = r_tensor.to(device)

    with torch.no_grad():
        e_nn = model(r_tensor, trunk_input, model_nx, model_ny)

    e_nn_np = e_nn.squeeze().cpu().numpy()

    if need_interpolation:
        e_tensor = torch.from_numpy(e_nn_np).float().unsqueeze(0).unsqueeze(0)
        e_tensor = torch.nn.functional.interpolate(
            e_tensor, size=(ny, nx), mode="bilinear", align_corners=False
        )
        e_nn_np = e_tensor.squeeze().numpy()

    e_flat = e_nn_np.flatten()

    Me = M_scipy.dot(e_flat)
    rTe = np.dot(r_np, e_flat)
    eTMe = np.dot(e_flat, Me)

    if abs(eTMe) < 1e-30:
        return x_np, r_np, rnorm

    alpha = rTe / eTMe
    x_np = x_np + alpha * e_flat
    r_np = rhs_np - M_scipy.dot(x_np)
    rnorm = np.linalg.norm(r_np)

    return x_np, r_np, rnorm


# ---------------------------------------------------------------------------
# ICPCG phase using PETSc
# ---------------------------------------------------------------------------

def run_icpcg_iterations(mat, rhs_petsc, x_petsc, options, num_iters, monitor=None):
    """Run ICPCG using PETSc KSP, starting from x_petsc.

    If monitor is provided, it will be registered as the KSP monitor callback.
    In hybrid模式下，num_iters 控制本轮最多的 KSP 迭代步数；
    在纯 PETSc 模式下，我们会忽略 num_iters，直接用 options['max_it']。
    """
    ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
    ksp.setOperators(mat)
    ksp.setType(options.get("ksp_type", "cg"))
    ksp.setNormType(resolve_norm_type(options.get("norm_type", "unpreconditioned")))
    pc = ksp.getPC()
    pc.setType(options.get("pc_type", "icc"))
    # 默认用于 hybrid：最多 num_iters 步，不设置 rtol 约束
    ksp.setTolerances(rtol=0.0, atol=1e-50, max_it=num_iters)
    ksp.setInitialGuessNonzero(True)
    if monitor is not None:
        ksp.setMonitor(monitor)
    ksp.setFromOptions()
    ksp.solve(rhs_petsc, x_petsc)
    return ksp.getIterationNumber(), ksp.getResidualNorm()


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--rhs", required=True)
    parser.add_argument("--solution", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--log-prefix", default="")
    parser.add_argument("--monitor-log", default="")
    parser.add_argument("--grid-nx", type=int, required=True)
    parser.add_argument("--grid-ny", type=int, required=True)
    args = parser.parse_args()

    options = load_options(Path(args.config))
    nrows, ncols, rows, cols, vals = read_triplets(Path(args.matrix))
    rhs_values = read_vector(Path(args.rhs))

    if len(rhs_values) != nrows:
        raise RuntimeError("rhs length does not match matrix size")

    nx = args.grid_nx
    ny = args.grid_ny
    assert nrows == nx * ny

    # -----------------------------------------------------------------------
    # Build PETSc matrix
    # -----------------------------------------------------------------------
    mat = PETSc.Mat().createAIJ([nrows, ncols], comm=PETSc.COMM_SELF)
    mat.setUp()
    for r, c, v in zip(rows, cols, vals):
        mat.setValue(r, c, v, addv=True)
    mat.assemblyBegin()
    mat.assemblyEnd()

    nullspace = PETSc.NullSpace().create(constant=True, comm=PETSc.COMM_SELF)
    mat.setNullSpace(nullspace)

    rhs_petsc = PETSc.Vec().createSeq(nrows, comm=PETSc.COMM_SELF)
    rhs_petsc.setValues(range(nrows), rhs_values)
    rhs_petsc.assemblyBegin()
    rhs_petsc.assemblyEnd()
    nullspace.remove(rhs_petsc)

    x_petsc = rhs_petsc.duplicate()
    x_petsc.set(0.0)

    # -----------------------------------------------------------------------
    # HyDEA alternating / pure-ICPCG configuration
    # -----------------------------------------------------------------------
    num_icpcg = options.get("num_icpcg", 3)
    num_dlsm = options.get("num_dlsm", 2)
    max_rounds = options.get("max_rounds", 100)
    atol = options.get("atol", 1e-6)
    # 纯 ICPCG 时使用的 PETSc 容差（与 petsc_pressure_solver.py 对齐）
    rtol = options.get("rtol", 1.0e-8)
    ksp_atol = options.get("ksp_atol", 1.0e-50)
    max_it = options.get("max_it", 1000)
    prefix = args.log_prefix.strip()

    monitor_log = None
    enable_monitor = options.get("monitor", False) and (
        bool(args.monitor_log) or options.get("monitor_stdout", False)
    )
    if enable_monitor:
        if args.monitor_log:
            monitor_path = Path(args.monitor_log)
            monitor_path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if monitor_path.exists() else "w"
            monitor_log = monitor_path.open(mode, encoding="utf-8")
            if prefix:
                monitor_log.write(f"{prefix} begin\n")

    def log(msg):
        if monitor_log is not None:
            monitor_log.write(msg + "\n")
        elif enable_monitor:
            print(msg)

    # -----------------------------------------------------------------------
    # 分支 1：纯 PETSc ICPCG（num_dlsm == 0 且 max_rounds == 1）
    # 行为尽量与 petsc_pressure_solver.py 保持一致，
    # 只是 monitor 前缀会带上 [ICPCG]，方便区分。
    # -----------------------------------------------------------------------
    if num_dlsm == 0 and max_rounds == 1:
        ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        ksp.setOperators(mat)
        ksp.setType(options.get("ksp_type", "cg"))
        ksp.setNormType(resolve_norm_type(options.get("norm_type", "unpreconditioned")))
        pc = ksp.getPC()
        pc.setType(options.get("pc_type", "icc"))
        ksp.setTolerances(rtol=rtol, atol=ksp_atol, max_it=max_it)

        if enable_monitor:
            def monitor(_ksp, its, rnorm):
                if prefix:
                    line = f"{prefix} [ICPCG] petsc iter {its} residual={rnorm:.6e}"
                else:
                    line = f"[ICPCG] petsc iter {its} residual={rnorm:.6e}"
                if monitor_log is not None:
                    monitor_log.write(line + "\n")
                else:
                    print(line)

            ksp.setMonitor(monitor)

        ksp.setFromOptions()
        ksp.solve(rhs_petsc, x_petsc)

        x_np = np.array(x_petsc.getArray(readonly=True))
        rnorm = ksp.getResidualNorm()
        total_iter = ksp.getIterationNumber()
        converged = ksp.getConvergedReason() > 0

        if monitor_log is not None:
            end_tag = "ICPCG"
            if prefix:
                monitor_log.write(
                    f"{prefix} end solver={end_tag} iterations={total_iter} residual={rnorm:.6e}\n"
                )
            else:
                monitor_log.write(
                    f"[hydea] end solver={end_tag} iterations={total_iter} residual={rnorm:.6e}\n"
                )
            monitor_log.close()

        if not converged:
            print(
                f"WARNING: HyDEA (ICPCG-only) did not converge, "
                f"iterations={total_iter} residual={rnorm:.6e} (rtol={rtol:.1e})",
                file=sys.stderr,
            )

    # -----------------------------------------------------------------------
    # 分支 2：ICPCG + DLSM 交替（原始 HyDEA 策略）
    # -----------------------------------------------------------------------
    else:
        # Build scipy matrix for DLSM and load model only在需要 ML 时进行
        M_scipy = sp.csr_matrix(
            (np.array(vals), (np.array(rows), np.array(cols))),
            shape=(nrows, ncols),
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_path = args.model_path
        if not os.path.isfile(model_path):
            raise RuntimeError(f"model state file not found: {model_path}")

        model = load_model(model_path, device=device)

        model_res = options.get("model_resolution", 192)
        trunk_input = build_trunk_input(model_res, model_res, device=device)

        rhs_np = np.array(rhs_values)
        x_np = np.zeros(nrows)
        total_iter = 0
        converged = False

        for rnd in range(max_rounds):
            # ---------- ICPCG phase ----------
            x_petsc.setValues(range(nrows), x_np.tolist())
            x_petsc.assemblyBegin()
            x_petsc.assemblyEnd()

            icpcg_iters, icpcg_rnorm = run_icpcg_iterations(
                mat, rhs_petsc, x_petsc, options, num_icpcg, monitor=None
            )
            x_np = np.array(x_petsc.getArray(readonly=True))

            r_np = rhs_np - M_scipy.dot(x_np)
            rnorm = np.linalg.norm(r_np)

            for k in range(icpcg_iters):
                total_iter += 1
                line = (
                    f"{prefix} [ICPCG] iter {total_iter} residual={rnorm:.6e}"
                    if prefix
                    else f"[ICPCG] iter {total_iter} residual={rnorm:.6e}"
                )
                log(line)

            if rnorm < atol:
                converged = True
                break

            # ---------- DLSM phase ----------
            for dl in range(num_dlsm):
                x_np, r_np, rnorm = dlsm_iteration(
                    model, trunk_input, M_scipy, x_np, rhs_np, nx, ny, device
                )
                total_iter += 1
                line = (
                    f"{prefix} [ML] iter {total_iter} residual={rnorm:.6e}"
                    if prefix
                    else f"[ML] iter {total_iter} residual={rnorm:.6e}"
                )
                log(line)

                if rnorm < atol:
                    converged = True
                    break

            if converged:
                break


    # -----------------------------------------------------------------------
    # Write solution
    # -----------------------------------------------------------------------
    solution_path = Path(args.solution)
    with solution_path.open("w", encoding="utf-8") as f:
        f.write(f"{nrows}\n")
        for v in x_np:
            f.write(f"{v:.17e}\n")

    # -----------------------------------------------------------------------
    # Write report
    # -----------------------------------------------------------------------
    report_path = Path(args.report)
    with report_path.open("w", encoding="utf-8") as f:
        f.write(f"converged_reason {1 if converged else -1}\n")
        f.write(f"iterations {total_iter}\n")
        f.write(f"residual_norm {rnorm:.17e}\n")
        f.write(f"norm_type {options.get('norm_type', 'unpreconditioned')}\n")
        # 在纯 ICPCG 情况下标记为 icpcg，在 hybrid 情况下标记为 hydea_icpcg+dlsm
        if num_dlsm == 0 and max_rounds == 1:
            f.write(f"ksp_type icpcg\n")
        else:
            f.write(f"ksp_type hydea_icpcg+dlsm\n")
        f.write(f"pc_type {options.get('pc_type', 'icc')}\n")


if __name__ == "__main__":
    main()
