# Phase 0 Gap Analysis

## Scope

This audit covers the current prototype in:

- `src/main.cpp`
- `src/solver.hpp`
- `src/solver.cpp`
- `testcases/*.cfg`
- `python/petsc_pressure_solver.py`
- `python/hydea_pressure_solver.py`
- `CMakeLists.txt`

The target is a staged reproduction of Ding, Spelt, Shu (JCP 2007), not just a runnable prototype.

## Executive Summary

The current code is not a pure collocated prototype anymore. It already contains a 2D MAC-style arrangement, a conservative CH advection operator with WENO5 reconstruction, and an incremental variable-coefficient pressure-correction step. That is useful as a baseline.

However, the implementation is still far from a paper-level reproduction in three important ways:

1. The solver is monolithic. Grid, field location, CH, NS, coupling, diagnostics, and file I/O all live in one class.
2. Several paper-critical discretization choices are still engineering approximations rather than faithful reproductions.
3. The verification infrastructure is too weak for staged numerical reproduction: there are config files, but no unit-test layer, no automated convergence scripts, and no `results/phase_xxx/` structure.

Conclusion: the current solver is a useful transitional implementation, but it should be treated as a reference baseline, not as the final reproduction core.

## Current Repository Snapshot

- `src/solver.cpp` contains nearly all numerical logic.
- `Field2D` is a generic array container without type-safe location semantics.
- `u` and `v` are stored on face-like index ranges, while `c`, `mu`, `rho`, `eta`, and `pressure` are cell-centered.
- Pressure Poisson can be solved by in-code Jacobi or external Python/PETSc or HyDEA wrappers.
- Test cases exist as `.cfg` files, but there is no automated phase runner, no unit-test framework, and no post-processing pipeline for convergence figures.
- Output currently goes to `output/<case_name>/`, not `results/phase_xxx/`.

## Gap Matrix

### 1. Grid arrangement and variable placement

Status: partially aligned

What matches the paper direction:

- Scalar quantities `C`, `mu`, `rho`, `eta`, `pressure` are cell-centered.
- Velocity components are stored on face-shaped arrays:
  - `u_` has `(nx + 1, ny)`
  - `v_` has `(nx, ny + 1)`
- Basic staggered operators exist:
  - cell divergence of face velocities
  - cell-to-face density/viscosity interpolation
  - cell-centered velocity recovery for diagnostics/output

What is only approximate / transitional:

- There is only one generic `Field2D` type. It does not encode whether data live on cell centers, x-faces, or y-faces.
- Boundary conditions are implemented by ad hoc ghost filling functions on raw arrays, not by a reusable boundary-condition layer tied to field location.
- There is no explicit grid/metric object that could later absorb axisymmetric terms or 3D extension.

What must be rewritten later:

- Introduce explicit field-location-aware types or wrappers:
  - cell scalar field
  - x-face field
  - y-face field
- Separate grid geometry from physics.
- Design operators so the same interface can later support axisymmetric corrections.

Assessment:

- The prototype is already using a MAC-style layout.
- It is still missing the software structure needed for a reproducible paper-grade solver.

### 2. CH discretization

Status: partly aligned, still approximate

What matches the paper direction:

- CH is advanced before surface tension and NS inside each outer iteration.
- Advection is written in conservative finite-volume flux form.
- WENO5 reconstruction is used for phase advection face values.
- The code explicitly documents an Eq. (25)-style split semi-implicit intent.
- The fourth-order stiffness is handled through a stabilized semi-implicit form.

What is only approximate:

- The implicit CH solve is not a faithful matrix-based reproduction of the paper form; it is solved by stationary/Picard-style iteration.
- Stabilization coefficients are configurable engineering parameters, not paper-calibrated discrete coefficients.
- Mobility is hard-coded as `max(0, C(1-C))`, with no modular mobility law abstraction.
- The chemical potential and free-energy discretization are embedded directly in `Solver`, not isolated as a CH module.

What is inconsistent with the staged reproduction target:

- The code updates CH inside outer coupling iterations, so after the first outer sweep the phase field is no longer updated strictly with `u^n`.
- There is no standalone CH module or CH-only automated verification harness despite config names suggesting one exists.
- `mode = ch_only` is not actually used to bypass NS/projection logic; `mode` only affects phase initialization.

What must be rewritten later:

- Build a standalone CH module with clear ownership of:
  - `C`
  - `phi` / chemical potential
  - mobility law
  - advection operator
  - diffusion/stabilization operator
- Make the CH time step follow the intended stage contract exactly.
- Add CH-specific verification scripts and error metrics before coupling it back into NS.

Assessment:

- Numerically, this is a useful transitional CH implementation.
- From a reproduction standpoint, it is not yet cleanly separated or strictly sequenced.

### 3. NS discretization

Status: only partially aligned

What matches the paper direction:

- The solver uses a projection-style method.
- Momentum transport is written in conservative variable-density form, using face/corner densities.
- A variable-viscosity stress-divergence operator is present on the MAC layout.
- Pressure correction is incremental rather than resetting pressure every step.

What is only approximate:

- The viscous term is not implemented as a clear Crank-Nicolson discretization. The current predictor behaves like an iterative implicit Euler/Picard update, not a clean CN split.
- The momentum predictor is not expressed as a reusable linear system on MAC unknowns.
- Old and new viscous contributions are not separated in a way that can be audited against the paper.
- Convection uses AB2-style history only through stored previous RHS terms, inside a monolithic solver path.

What is inconsistent with the target:

- There is no isolated single-phase MAC/projection kernel.
- There is no dedicated operator test layer for:
  - `div(grad p)`
  - projection defect
  - interpolation consistency
  - wall-boundary operator behavior
- There is no clear path yet to verify Taylor-Green / cavity / Poiseuille independently of CH.

What must be rewritten later:

- Create a standalone single-phase NS/projection kernel first.
- Make AB2 convection, CN viscosity, and pressure correction explicit in code structure.
- Add operator-level and benchmark-level validation before reintroducing two-phase coupling.

Assessment:

- The current NS path is useful as a smoke-test backbone.
- It is not yet a verified paper-grade projection kernel.

### 4. Pressure Poisson / projection

Status: structurally close, verification still insufficient

What matches the paper direction:

- The pressure correction solve uses a variable-coefficient operator of the form
  `div((1/rho) grad(delta_p)) = div(u*) / dt`.
- Face-centered `1/rho` coefficients are used in the discrete operator.
- Periodic directions are wrapped explicitly.
- Non-periodic directions omit the boundary face coefficient, corresponding to zero normal derivative for the correction.
- The nullspace is handled in the PETSc path by attaching a constant nullspace and removing the RHS mean.

What is only approximate / transitional:

- The in-code default solver is Jacobi, which is fine for debugging but not a serious production verification path.
- The pressure solve is coupled to filesystem export/import and `std::system(...)` when using PETSc or HyDEA.
- The code solves for `delta_p` correctly, but pressure BCs and wall treatment are not abstracted or tested independently.

What must be rewritten later:

- Separate operator assembly from solver backend.
- Add a dedicated Poisson/projection test harness.
- Make pressure BC treatment explicit per boundary side.
- Keep PETSc backend optional, but remove the current file-based coupling as the core architecture.

Assessment:

- This is one of the stronger parts of the current prototype.
- It still needs isolation, tests, and backend cleanup before it can be treated as a reusable kernel.

### 5. Surface tension coupling

Status: conceptually aligned, materially incomplete

What matches the paper direction:

- Surface tension is computed after CH update.
- The force uses the diffuse-interface form `f_st = phi * grad(C)`.
- The force is built using `C_mid = 0.5 * (C^n + C^{n+1})`.
- Face forces are constructed on velocity control-volume faces.

What is only approximate:

- `rho` and `eta` are updated from `C^{n+1}`, not from a clearly defined midpoint state.
- There is no balanced-force analysis or discrete force/pressure compatibility study.
- Static droplet support exists only as a smoke-style test, not as a systematic spurious-current benchmark.

What must be rewritten later:

- Use explicit midpoint material-state handling where required by the intended reproduction stage.
- Build a dedicated static droplet test driver with grid/Cn studies.
- Keep force construction modular so pressure-force balance can be audited.

Assessment:

- The bridge from CH to NS exists.
- It is not yet verified to the standard needed for the later rising-bubble cases.

### 6. Boundary conditions

Status: limited

What currently exists:

- Periodic boundary conditions in x and/or y.
- Non-periodic scalar BC implemented as zero normal gradient through ghost fill.
- Velocity wall handling equivalent to no-slip for the current default non-periodic treatment.

Missing relative to the staged target:

- Slip / no-penetration boundary conditions are not implemented as configurable options.
- Boundary conditions are not selectable independently on each side.
- Wall BC behavior is not packaged as a reusable boundary module.
- CH wall conditions are not separated from generic scalar ghost fill.

Assessment:

- Enough for smoke tests.
- Not enough for a reusable MAC benchmark framework.

### 7. Time sequencing

Status: important mismatch

Target sequence requested for reproduction:

1. Use `u^n` to update `C^{n+1}`
2. Use `0.5 * (C^n + C^{n+1})` to compute surface tension
3. Advance NS to `u^{n+1}`

What the current solver does:

- It performs outer coupling iterations inside each time step.
- In each outer iteration it re-solves CH, updates materials, computes surface tension, advances momentum, solves pressure, and corrects velocity.
- After the first outer iteration, the CH update is no longer driven strictly by `u^n`; it is driven by the most recently updated velocity field from the same step.

Assessment:

- This is a major methodological gap for strict staged reproduction.
- The outer coupling loop may be numerically useful, but it is not the same algorithmic contract requested for the reproduction program.

### 8. Software structure and extensibility

Status: poor

Current state:

- One large `Solver` class owns everything:
  - configuration parsing
  - field storage
  - operators
  - physics updates
  - diagnostics
  - visualization
  - external solver invocation

Why this is a problem:

- It is hard to verify operators independently.
- It is hard to swap discretization choices phase by phase.
- It is hard to add axisymmetric terms without contaminating all solver logic.
- It encourages regression when making targeted changes.

What must be introduced later:

- Separate modules for:
  - grid
  - fields
  - operators
  - boundary conditions
  - CH
  - NS
  - coupling
  - I/O and diagnostics

### 9. Verification and reproducibility infrastructure

Status: insufficient

What exists:

- Multiple config files under `testcases/`
- Runtime diagnostics printed to stdout
- VTK output for visualization

What is missing:

- Automated test runner per phase
- Unit tests
- Convergence-study scripts
- Plot generation scripts tied to each phase
- Results directories by phase
- Machine-readable summary tables for paper-style reproduction

Important audit finding:

- Several config names imply isolated modes such as `projection_only` and `ch_only`, but the solver does not actually branch on those modes in the main time-advancement path.
- This makes current tests weaker than their names suggest.

## What Already Matches the Later Goal

These parts are worth preserving conceptually:

- 2D staggered velocity / cell-centered scalar layout
- Conservative CH advection flux construction with WENO5
- Variable-coefficient projection operator
- Midpoint surface-tension forcing concept
- Variable-density conservative momentum flux intent

These should be treated as design hints for the new modular kernels, not as a reason to keep the current monolithic implementation.

## What Should Be Treated as Transitional Implementation

The following should be explicitly treated as transitional, not final:

- Monolithic `Solver`
- `Field2D` without location-safe semantics
- Outer coupling iteration inside every time step
- Stationary-iteration CH implicit solve
- Momentum predictor without explicit CN structure
- File-based external pressure-solver interface
- Manual config-driven smoke tests without automation
- `output/`-based result layout

## Immediate Recommendations for Phase 1+

1. Freeze the current prototype as a baseline reference and stop expanding it monolithically.
2. Build a clean single-phase MAC kernel next, independent of CH.
3. Add operator tests before adding new physics.
4. Reintroduce CH as a separate module only after single-phase NS is verified.
5. Do not rely on current `mode` flags for staged verification; implement real phase-specific runners/tests.

## Phase 0 Exit Criteria Check

Required by the user:

- Clear view of current gaps to the paper method: yes
- Follow-up plan organized as "kernel first, then coupling, then paper benchmarks": addressed in `docs/phase0_refactor_plan.md`

Phase 0 recommendation:

- Pass Phase 0 after reviewing the companion refactor plan.
- Do not start Phase 1 until the proposed modular layout and validation order are accepted.
