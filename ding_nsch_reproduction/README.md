# Ding 2007 NSCH reproduction

这个项目给出一个独立的 C++ 实现，用来把二维交错网格 CHNS 原型升级成更接近 Ding, Spelt, Shu (JCP 226, 2007) 算法风格的不可压变密度 diffuse-interface 求解器：

1. 每个时间步进行 `CH -> surface tension/material update -> momentum predictor -> pressure correction` 的步内耦合迭代
2. `C` 与 `mu` 采用守恒通量形式的稳定化半隐式 Picard 更新
3. 压力使用增量式 pressure-correction，而不是每步从零开始的非增量投影

实现重点：

- 二维 MAC staggered grid
- `C` 在单元中心，`u/v` 在面中心
- Cahn-Hilliard 方程保持有限体积守恒通量形式
- CH 步使用 Eq. (25) 风格的半隐式更新，对流项恢复为 WENO5；非周期边界通过标量 ghost 做一侧 WENO 闭合
- 动量对流项改成守恒形式的二阶迎风面通量
- 压力修正改成变系数增量式 projection
- 黏性项离散成更接近 `div[eta(grad u + grad u^T)]` 的 MAC 应力散度
- 表面张力先在单元中心构造，再插值到速度控制体位置
- 所有“分步骤测试算例”统一放在 `testcases/`

注意：

- 这是“更接近论文算法结构”的工程复现，不是逐式逐系数的完整论文重打。
- 论文中的 axisymmetric/3D 结果、极细网格和全部 benchmark 仍未完整搬进来；当前版本是二维笛卡尔实现。
- CH 半隐式部分采用了论文风格的稳定化 Picard 结构，但具体线性化系数仍属工程近似，代码注释里已标明。

## 构建

```bash
cd /home/weiyy/phaseField/dinghang/ding_nsch_reproduction
cmake -S . -B build
cmake --build build -j
```

## 运行单个算例

```bash
./build/ding_nsch testcases/05_static_droplet_periodic.cfg
```

程序会按配置输出 VTK 文件，可直接用 ParaView 打开。

## 批量运行测试算例

```bash
for f in testcases/*.cfg; do ./build/ding_nsch "$f"; done
```

## 可视化输出

可配置项：

- `write_vtk = true|false`
- `write_every = N`
- `output_dir = output`

输出字段：

- `phase_fraction`
- `pressure`
- `chemical_potential`
- `velocity`

时间序列：

- 每个算例的输出都会放到 `output/<case_name>/`
- 每个算例还会额外生成一个 `<case_name>.pvd`
- 在 ParaView 中直接打开这个 `.pvd` 文件即可按时间序列浏览全部输出帧

## 测试算例说明

- `01_equilibrium_interface.cfg`
  检查静态 tanh 界面在离散网格上不引入速度场，验证自由能、化学势和表面张力模块接线是否正确。
- `02_ch_advection_mass.cfg`
  只开启 CH 步，周期边界平移界面，检查守恒对流和质量守恒。
- `03_projection_divergence.cfg`
  只做投影步骤，检查速度散度是否显著下降。
- `04_coupled_capillary_smoke.cfg`
  全耦合 smoke test，检查整个 `CH -> surface tension -> projection` 流程是否稳定。
- `05_static_droplet_periodic.cfg`
  最小验收算例：静止液滴、周期边界、小时间步。用来检查质量漂移、散度、CH 残差、外层耦合残差和压力修正残差。
- `08_ch_weno_nonperiodic.cfg`
  最小非周期边界回归：检查 CH 对流在非周期边界上不再退化成常值面通量，而是走统一的 WENO5 stencil。

## 主要新增配置

- `coupling_iterations`
- `coupling_tolerance`
- `ch_tolerance`
- `pressure_tolerance`
- `momentum_tolerance`
- `use_phase_clamp_debug_only`
- `momentum_advection_scheme`
- `pressure_scheme`
- `petsc_python_executable`
- `petsc_solver_script`
- `petsc_solver_config`

`momentum_advection_scheme` 当前支持：

- `upwind2`
- `centered`
- `donor-cell`

`pressure_scheme` 当前支持：

- `incremental`
- `petsc_pcg`

当 `pressure_scheme = petsc_pcg` 时：

- C++ 仍负责组装当前变系数压力泊松方程
- 线性系统会写到 `output/<case_name>/pressure_solver/`
- `python/petsc_pressure_solver.py` 用 `petsc4py` 读取系统并求解
- `python/petsc_pressure_options.py` 用来配置 PETSc 的 `ksp_type`、`pc_type`、`rtol`、`max_it` 和是否开启 monitor

## 当前实现与论文的关系

已经更接近论文的部分：

- `C` 与速度不是完全顺序分裂，而是每步内有外层耦合迭代
- CH 不再是简单显式 Euler/AB2 + clamp
- 压力不再每步 `fill(0)` 直接求整场，而是增量式压力修正
- 动量对流不再用简单中心差分
- 黏性项不再退化为简单 `eta Lap(u)`

仍属于工程近似的部分：

- CH 稳定化系数与论文 Eq. (25) 的最优系数并未逐式标定
- 动量预测器仍是迭代型离散，没有做更强的线性求解器/多重网格
- 目前仍是二维笛卡尔版本，未做论文中的轴对称和 3D 基准

## Variable-Density Consistency

当前动量对流不再直接对速度做“无密度”的通量散度，而是更接近 variable-density projection methods 的工程一致输运：

- `u` 方程的对流项使用 `div(rho u u, rho v u) / rho_face`
- `v` 方程的对流项使用 `div(rho u v, rho v v) / rho_face`
- 面密度和角点密度都从相场生成的 `rho(c)` 一致插值

这不是 Ding 2007 的逐式抄写，但比简单速度通量更适合大密度比场景。

## CH 求解器现状

当前 `solve_cahn_hilliard_semi_implicit()` 已从“伪半隐式 fixed-point 回填”升级为更明确的 split-form 半隐式结构：

- 对流项仍保持守恒通量形式并显式处理
- `mu` 写成“显式冻结非线性项 + 隐式稳定化局部项 + 隐式 capillary 刚性项”
- 将 `c` 的更新写成包含 `L2(c)` 与 `L4(c)` 的隐式线性系统
- 通过内层 Picard / stationary iteration 联立更新 `c` 与 `mu`

其中：

- `stabilization_a1` 主要控制双稳态自由能势曲率
- `stabilization_a2` 主要增强四阶 capillary stiffness 的阻尼

这已经比旧版本更接近 Ding 2007 一类稳定化半隐式 CH 结构，但仍然不是论文 Eq. (25) 的逐式矩阵复刻。
