# Phase 0 Refactor Plan

## Goal

Refactor toward a staged reproduction of Ding, Spelt, Shu (JCP 2007) without performing a disruptive rewrite in one step.

The rule for later phases is:

- build and verify kernels first
- couple only after kernels are trustworthy
- run paper-style benchmark cases only after the coupled core is stable

## Refactor Principles

1. Keep the current prototype as a baseline reference during the transition.
2. Do not expand `src/solver.cpp` further.
3. Introduce new modules beside the prototype and switch over only after tests pass.
4. Each phase must own its own configs, runner script, logs, figures, and summary tables.
5. All numerical operators must state variable locations explicitly.
6. Prefer correctness, traceability, and verification over performance.

## Recommended Target Layout

```text
ding_nsch_reproduction/
  CMakeLists.txt
  docs/
    phase0_gap_analysis.md
    phase0_refactor_plan.md
    reproduction_report.md
  src/
    legacy/
      prototype_solver.hpp
      prototype_solver.cpp
    common/
      config.hpp
      config.cpp
      diagnostics.hpp
      diagnostics.cpp
    grid/
      grid2d.hpp
      grid2d.cpp
      index_layout.hpp
    field/
      scalar_field.hpp
      scalar_field.cpp
      face_field_x.hpp
      face_field_x.cpp
      face_field_y.hpp
      face_field_y.cpp
    bc/
      bc_types.hpp
      scalar_bc.hpp
      velocity_bc.hpp
    operators/
      scalar_ops.hpp
      scalar_ops.cpp
      staggered_ops.hpp
      staggered_ops.cpp
      interpolation.hpp
      interpolation.cpp
    poisson/
      poisson_assembly.hpp
      poisson_assembly.cpp
      pressure_projection.hpp
      pressure_projection.cpp
      poisson_backend_jacobi.hpp
      poisson_backend_jacobi.cpp
      poisson_backend_petsc.hpp
      poisson_backend_petsc.cpp
    ns/
      ns_state.hpp
      ns_operators.hpp
      ns_operators.cpp
      ns_projection_step.hpp
      ns_projection_step.cpp
    ch/
      ch_state.hpp
      ch_free_energy.hpp
      ch_free_energy.cpp
      ch_mobility.hpp
      ch_advection_weno.hpp
      ch_advection_weno.cpp
      ch_diffusion.hpp
      ch_diffusion.cpp
      ch_step.hpp
      ch_step.cpp
    coupling/
      material_laws.hpp
      material_laws.cpp
      surface_tension.hpp
      surface_tension.cpp
      chns_step.hpp
      chns_step.cpp
    io/
      vtk_writer.hpp
      vtk_writer.cpp
      csv_writer.hpp
      csv_writer.cpp
    app/
      run_phase1_ns.cpp
      run_phase2_ch.cpp
      run_phase3_chns.cpp
      run_reproduction_case.cpp
  tests/
    unit/
      test_scalar_ops.cpp
      test_staggered_ops.cpp
      test_projection.cpp
      test_poisson_variable_coeff.cpp
      test_ch_mass_conservation.cpp
    phase1/
    phase2/
    phase3/
    phase4/
    scripts/
      run_phase1_tests.sh
      run_phase2_tests.sh
      run_phase3_tests.sh
      run_phase4_tests.sh
      run_phase5_bubble_convergence.sh
      run_phase6_rt.sh
      run_phase7_axisym_bubble.sh
      run_phase8_collision.sh
  cases/
    phase1/
    phase2/
    phase3/
    phase4/
    phase5/
    phase6/
    phase7/
    phase8/
  results/
    phase0/
    phase1/
    phase2/
    phase3/
    phase4/
    phase5/
    phase6/
    phase7/
    phase8/
    phase9/
```

## Why This Layout

### `src/grid/` and `src/field/`

Purpose:

- make field location explicit
- prevent operator misuse
- prepare for axisymmetric and 3D extensions

### `src/operators/`

Purpose:

- centralize reusable discrete operators
- test them independently of physics modules

### `src/poisson/`

Purpose:

- isolate variable-coefficient projection machinery
- separate assembly from linear-solver backend

### `src/ns/`

Purpose:

- implement and validate the single-phase MAC/projection kernel first

### `src/ch/`

Purpose:

- implement and validate convective CH as an independent module

### `src/coupling/`

Purpose:

- keep material laws and surface-tension coupling separate from the NS and CH kernels

### `tests/` and `cases/`

Purpose:

- keep machine-run validation separate from handwritten example configs
- ensure every phase has one-command reproducibility

### `results/phase_xxx/`

Purpose:

- match the requested workflow
- keep logs, figures, and tables phase-scoped

Recommended within each phase result directory:

```text
results/phaseN/
  logs/
  tables/
  figures/
  vtk/
  summaries/
```

## Migration Strategy

### Step A: Freeze the prototype

Action:

- leave the current `src/solver.*` path in place for comparison
- stop adding new numerical complexity there

Reason:

- we need a baseline that can still run while the new kernels are introduced

### Step B: Build a clean single-phase MAC kernel

Action:

- introduce `grid`, `field`, `operators`, `poisson`, and `ns` modules first

Reason:

- projection accuracy and BC behavior must be trusted before coupling two-phase physics

### Step C: Build a standalone CH kernel

Action:

- implement a separate CH state and stepping path on cell-centered scalars

Reason:

- the CH module needs its own mass/free-energy/overshoot verification before coupling

### Step D: Add coupling and static droplet tests

Action:

- connect `C -> rho, eta, phi -> surface tension -> NS`

Reason:

- static droplet and spurious-current control are the gateway to variable-density bubble problems

### Step E: Add variable-density/viscosity and paper benchmarks

Action:

- move to the full reproduction cases only after the previous kernels are verified

Reason:

- otherwise benchmark failures will be impossible to diagnose

## Phase-by-Phase Implementation Order

### Phase 1

Deliver:

- reusable 2D MAC grid and field types
- discrete operators
- single-phase projection kernel
- periodic / no-slip / slip-no-penetration BC support
- operator tests
- Taylor-Green plus one wall-bounded benchmark

Do not carry over directly from the prototype:

- monolithic `Solver`
- ad hoc velocity/scalar BC functions
- coupling loop

### Phase 2

Deliver:

- standalone CH module
- WENO5 conservative advection
- split semi-implicit diffusion/stabilization
- periodic first, then wall zero-flux
- mass/free-energy/overshoot monitoring

Carry over only conceptually:

- WENO5 flux idea
- conservative flux form

### Phase 3

Deliver:

- strict sequential bridge:
  - `u^n -> C^{n+1}`
  - `C_mid -> surface tension`
  - `rho_mid, eta_mid -> NS`
- equal-density/equal-viscosity static droplet verification

### Phase 4

Deliver:

- variable-density / variable-viscosity full core
- variable-coefficient projection verification
- CN-style viscous treatment made explicit and testable

### Phase 5 to Phase 8

Deliver:

- paper-style benchmark configurations
- automated tables and plots
- comparison outputs suitable for final reproduction reporting

## Concrete Risks to Manage

### Risk 1: Carrying prototype semantics into the new core

Example:

- continuing to use a generic `Field2D` for all locations

Mitigation:

- enforce field-location-specific APIs in the new modules

### Risk 2: Reusing the outer coupling loop

Example:

- repeating CH updates within a time step

Mitigation:

- implement the requested stage contract explicitly in the coupled stepper

### Risk 3: Confusing smoke tests with verification

Example:

- relying on config cases named `projection_only` or `ch_only` when the solver path does not really isolate those physics

Mitigation:

- create real phase-specific runners and unit tests

### Risk 4: File-based pressure backends becoming architecture

Example:

- treating text-file export/import and `std::system(...)` as the permanent Poisson interface

Mitigation:

- keep backend abstraction separate from operator assembly
- file-based PETSc coupling may remain as a temporary backend only

## Minimal Changes Recommended Right Now

For Phase 0 only:

- add this plan document
- add the gap analysis document
- do not modify numerical code yet

Optional cleanup to defer to Phase 1:

- create `src/legacy/` and move the current solver there
- add a testing framework in CMake
- add a phase runner script
- add `results/` directory scaffolding

## Definition of Done for Phase 0

Phase 0 is complete when:

1. The current prototype has been classified into:
   - aligned
   - approximate
   - must rewrite
2. The next steps clearly follow:
   - kernels first
   - coupling next
   - paper benchmarks last
3. No premature large-scale rewrite has been performed.

## Recommendation

Proceed to Phase 1 only after confirming this layout and the rule that new development will happen in modular kernels, not by continuing to grow the current monolithic solver.
