#!/usr/bin/env python3

import argparse
import importlib.util
from pathlib import Path

from petsc4py import PETSc


def load_options(path: Path):
    spec = importlib.util.spec_from_file_location("petsc_pressure_options", path)
    if spec is None or spec.loader is None:
      raise RuntimeError(f"cannot load PETSc options file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    options = getattr(module, "PETSCPRESSURE_OPTIONS", None)
    if options is None:
      raise RuntimeError("PETSCPRESSURE_OPTIONS dict missing in PETSc options file")
    return options


def read_triplets(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline().split()
        nrows, ncols, nnz = map(int, header)
        rows = []
        cols = []
        vals = []
        for line in handle:
            row, col, value = line.split()
            rows.append(int(row))
            cols.append(int(col))
            vals.append(float(value))
    if len(rows) != nnz:
        raise RuntimeError(f"triplet count mismatch: expected {nnz}, got {len(rows)}")
    return nrows, ncols, rows, cols, vals


def read_vector(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        n = int(handle.readline().strip())
        values = [float(line.strip()) for line in handle if line.strip()]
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--rhs", required=True)
    parser.add_argument("--solution", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-prefix", default="")
    parser.add_argument("--monitor-log", default="")
    args = parser.parse_args()

    options = load_options(Path(args.config))
    nrows, ncols, rows, cols, vals = read_triplets(Path(args.matrix))
    rhs_values = read_vector(Path(args.rhs))

    if len(rhs_values) != nrows:
        raise RuntimeError("rhs length does not match matrix size")

    mat = PETSc.Mat().createAIJ([nrows, ncols], comm=PETSc.COMM_SELF)
    mat.setUp()
    for row, col, value in zip(rows, cols, vals):
        mat.setValue(row, col, value, addv=True)
    mat.assemblyBegin()
    mat.assemblyEnd()

    rhs = PETSc.Vec().createSeq(nrows, comm=PETSc.COMM_SELF)
    rhs.setValues(range(nrows), rhs_values)
    rhs.assemblyBegin()
    rhs.assemblyEnd()

    nullspace = PETSc.NullSpace().create(constant=True, comm=PETSc.COMM_SELF)
    mat.setNullSpace(nullspace)
    nullspace.remove(rhs)

    x = rhs.duplicate()
    x.set(0.0)

    ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
    ksp.setOperators(mat)
    ksp.setType(options.get("ksp_type", "cg"))
    ksp.setNormType(resolve_norm_type(options.get("norm_type", "unpreconditioned")))
    pc = ksp.getPC()
    pc.setType(options.get("pc_type", "jacobi"))
    ksp.setTolerances(
        rtol=options.get("rtol", 1.0e-8),
        atol=options.get("atol", 1.0e-50),
        max_it=options.get("max_it", 1000),
    )

    monitor_log = None
    prefix = args.log_prefix.strip()
    enable_monitor = options.get("monitor", False) and (bool(args.monitor_log) or options.get("monitor_stdout", False))
    if enable_monitor:
        if args.monitor_log:
            monitor_path = Path(args.monitor_log)
            monitor_path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if monitor_path.exists() else "w"
            monitor_log = monitor_path.open(mode, encoding="utf-8")
            if prefix:
                monitor_log.write(f"{prefix} begin\n")

        def monitor(_ksp, its, rnorm):
            if prefix:
                line = f"{prefix} petsc iter {its} residual={rnorm:.6e}"
            else:
                line = f"[petsc pressure] iter {its} residual={rnorm:.6e}"
            if monitor_log is not None:
                monitor_log.write(line + "\n")
            else:
                print(line)

        ksp.setMonitor(monitor)

    ksp.setFromOptions()
    ksp.solve(rhs, x)

    solution_path = Path(args.solution)
    with solution_path.open("w", encoding="utf-8") as handle:
        handle.write(f"{nrows}\n")
        for value in x.getArray(readonly=True):
            handle.write(f"{value:.17e}\n")

    report_path = Path(args.report)
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write(f"converged_reason {ksp.getConvergedReason()}\n")
        handle.write(f"iterations {ksp.getIterationNumber()}\n")
        handle.write(f"residual_norm {ksp.getResidualNorm():.17e}\n")
        handle.write(f"norm_type {options.get('norm_type', 'unpreconditioned')}\n")
        handle.write(f"ksp_type {ksp.getType()}\n")
        handle.write(f"pc_type {pc.getType()}\n")

    if monitor_log is not None:
        if prefix:
            monitor_log.write(f"{prefix} end iterations={ksp.getIterationNumber()} residual={ksp.getResidualNorm():.6e}\n")
        else:
            monitor_log.write(f"[petsc pressure] end iterations={ksp.getIterationNumber()} residual={ksp.getResidualNorm():.6e}\n")
        monitor_log.close()

    if ksp.getConvergedReason() <= 0:
        raise RuntimeError(f"PETSc KSP did not converge, reason={ksp.getConvergedReason()}")


if __name__ == "__main__":
    main()
