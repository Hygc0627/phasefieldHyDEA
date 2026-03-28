这个目录统一存放测试算例。

- `01_equilibrium_interface.cfg` 对应论文中的自由能/化学势/表面张力模块
- `02_ch_advection_mass.cfg` 对应论文步骤 (1): Cahn-Hilliard 更新
- `03_projection_divergence.cfg` 对应论文步骤 (3): 投影法压力修正
- `04_coupled_capillary_smoke.cfg` 对应完整 `CH -> surface tension -> NS projection` 流程
- `05_static_droplet_periodic.cfg` 对应最小论文风格验收算例：周期边界下静止液滴，小时间步检查质量守恒、压力修正和耦合残差
- `06_periodic_pressure_correction_check.cfg` 专门检查周期边界下 pressure correction 前后边界面速度不再被错误硬置零
- `07_static_droplet_high_density_ratio.cfg` 高密度比静止液滴，用来观察 variable-density consistency 和整体稳健性
