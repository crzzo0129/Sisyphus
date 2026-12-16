# 变坡手胸交接的复现实验

请先按[仓库说明](../README.md)配置 `gait_seed/requirements.txt` 中的 CPU 环境和 `G1_ASSETS`、`SISYPHUS_ASSETS`。进入 `hand_reach` 目录后逐条运行以下命令。试验只使用本地 CPU 和 29 个原生位置伺服器。仅绘图需要额外安装 Matplotlib，本机验证版本为 3.11.2。图中文字优先使用微软雅黑，无此字体时使用 Noto Sans CJK SC。

已复核的小型结果表和图随包放在 `study_data/`，下列命令会在 `outputs/` 重建一份。两套目录互相独立。

## 一次准备

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$py = 'python'
& $py -B -X utf8 study_setup.py list
& $py -B -X utf8 study_setup.py caps
```

`study_setup.py` 按 `recipes/`、`study_recipes/`、`outputs/transfer/` 的顺序读取 JSON。只做肩限幅实验需要 `ramp_chest_15b.json` 和 `grade_hands_15.json`。它在本机从零积分两条名义轨迹并写出本机可用的 XML，不需要预先上传大型轨迹。已有完整原始轨迹则检查配置后保留。若要试验在空目录生成的方法，可加 `--test-folder check_empty`，输出放到 `outputs/check_empty`。后续正式实验读取 `outputs/transfer`。

在另一台电脑复现时，请使用对应平台的 Python 路径。应从小配置重建模型，避免复用含旧资源绝对路径的 XML。与名义运行的时间、模型或检查点不相同时，脚本会停止并提示检查。

## 两种姿态和三种限幅时机

第一轮以 25、22、19、16、13、10、7 N·m 七档同时约束左右肩俯仰、侧摆和偏航。`full` 从仿真开始就限幅，`at_gate` 在实测负荷触发时限幅，`prepared` 从同一触发状态选择姿态，4.324 s 后才施加限幅。`shoulder_caps.py` 让规划器在施加新限幅时马上使用新上限的 94%。`shoulder_blind.py` 将规划上限固定在原来的 23.5 N·m。两组都使用 MuJoCo 实际关节力矩硬截断，并反馈实际状态。

```powershell
& $py -B -X utf8 shoulder_caps.py seed
& $py -B -X utf8 shoulder_caps.py all --retain --skip-existing
& $py -B -X utf8 cap_replay.py
& $py -B -X utf8 shoulder_report.py
& $py -B -X utf8 caps_metrics.py
& $py -B -X utf8 shoulder_blind.py all --retain --skip-existing
& $py -B -X utf8 shoulder_blind.py audit
& $py -B -X utf8 shoulder_blind.py report
& $py -B -X utf8 caps_compare.py
& $py -B -X utf8 caps_energy.py
& $py -B -X utf8 condition_plot.py --view wide
& $py -B -X utf8 demand_plot.py
& $py -B -X utf8 energy_plot.py
```

快速抽查可用 `shoulder_caps.py at_gate 13 --retain` 或 `shoulder_blind.py prepared 7 --retain`。每个组合的 JSON 包含共用的分叉状态哈希、实际施加的时序和全部验收条件。`--retain` 保留控制输入和状态供独立复播。`--skip-existing` 仅用于同一实验设置续跑。若改动配置或控制器，应另用工作副本从空输出目录开始。

结果存入 `outputs/caps/` 与 `outputs/caps_unaware/`。`caps_compare.py` 要求两组每一档位的名义模型、物理复播和限幅数据均通过校验，并把触发前已失败的两条相同前段合并为一条记录。`outputs/caps/comparison.json`、`comparison.csv` 和 `seven_caps.png` 汇总这部分结果。

`caps_energy.py` 仅对双方都严格达标的条件，从同一决策状态开始比较球心等升高的正功和肩负担。另将同步更新组在当场降额时的全部 14 条命令序列重新放到肩部物理限值一直为 25 N·m 的机体上复播。结果是 `outputs/caps/energy.{json,csv}` 和 `voluntary.{json,csv}`。`demand_plot.py`、`energy_plot.py` 分别生成 `clip_demand.png` 和 `energy.png`。

## 从决策到降额的间隔

第二轮取 7、10、13 N·m 三档。两种规划方式都在 0 至 4.56 s 间每 0.38 s 取一个时刻，另保留初试的 4.324 s。0 和 4.324 s 直接复用已验证的第一轮记录。

```powershell
& $py -B -X utf8 lead_grid.py sweep --skip-existing
& $py -B -X utf8 lead_grid.py audit --skip-existing
& $py -B -X utf8 lead_grid.py summary
& $py -B -X utf8 lead_blind.py sweep --skip-existing
& $py -B -X utf8 lead_blind.py audit --skip-existing
& $py -B -X utf8 lead_blind.py summary
& $py -B -X utf8 lead_merge.py
& $py -B -X utf8 condition_plot.py --view lead
```

可用 `--ms 3420 3800` 和 `--caps 7 10` 对 `sweep` 或 `audit` 指定子网格。`lead_merge.py` 只在两种信息条件的所有档位均完成独立物理复播后生成正式数据。它核验同一动作、同一降额时刻在不同肩上限和不同信息条件中的肩限幅生效前状态相同。动作不同则仅保证负荷触发时状态相同。

主要输出为 `outputs/lead/combined.json`、`combined.csv` 和 `outputs/caps/lead_map.png`。原始审计按信息条件分别位于 `outputs/lead/` 和 `outputs/lead_unaware/` 中的各个 `lead_XXXX/checks/` 子目录。

## 简单的替代方法

只改变双手参考掌心的末段高度，躯干和步态仍为纯掌方案。保留原 735 mm 对照，再试 785、835、885 mm。即刻和预留 4.324 s 的两种时机都包含 7、10、13 N·m，另有原始 25 N·m 参照。此组采用同步更新上限的规划器。压力复核还读取第一轮未更新上限的原始姿态。

```powershell
& $py -B -X utf8 palm_alt.py sweep --skip-existing
& $py -B -X utf8 palm_alt.py audit
& $py -B -X utf8 palm_alt.py summary
& $py -B -X utf8 height_contact.py --skip-existing
```

`outputs/palm_height/height_grid.json` 和同名 CSV 保留所有档位。`contacts.json` 及同名 CSV 仅报告完成任务的轨迹，包含末段和过渡段的实际掌高、肩俯仰等效力臂、压力分布、足掌滑移和各组力矩。压力复核采用 `tile_quality.py` 的统一 3×3 面积划分，先合并相距小于 2 mm 的接触点，再判断是否至少三个区域各承担 10% 载荷，同时短长轴加权标准差分别不低于 8 和 10 mm。

## 在弯坡提前交接和等升高对照

追加 `early_deg16.json` 和 `early_m32.json` 两份配置。若只需生成弯坡原始成对轨迹，可用 `study_setup.py early`。`all` 会补齐名义与弯坡两类轨迹，并在缺少时运行原生控制复播和碰撞审核。

```powershell
& $py -B -X utf8 study_setup.py all
& $py -B -X utf8 rise_evidence.py
& $py -B -X utf8 rise_plot.py
```

结果见 [提前交接说明](EARLY_TRANSFER.md) 和 `outputs/rise/equal_height.{json,csv,png}`。本组是独立的坡度与质量试验，不属于 15° 30 kg 肩限幅网格。

## 保存与读取

- 参考模型、均匀坡面角、球质量和原控制器说明见 [TRANSFER.md](TRANSFER.md)。实际物理世界用一组固定平面形成连续变陡的长坡。
- `common25.npz` 中的 `state` 是负荷触发时 MuJoCo 的完整积分状态。复播先从初始静止状态重建它，然后分别执行两个后续命令序列。`qpos`、`qvel`、`ctrl` 的每行是该物理步积分前的数据，`tau` 和 `N` 是该步实际求得的力矩与接触。`tau` 取 `qfrc_actuator[6:35]`。
- `N` 的七列依次为左掌、右掌、胸垫、左脚、右脚、球地、异常接触的法向力。所有检查逐物理步进行，间隔 2 ms。短暂卸载仍进入统计。
- 肩限幅试验的 `x_m` 取起坡坐标的 x 增量。`rise_evidence.py` 另按固定重力方向积分球的升高量，用于相同球体势能增量下的累计工作比较。
- 只发布小配置、脚本和汇总即可复现。机内缓存的 `.npz` 与含绝对路径的 `.xml` 可由上述命令重建。
