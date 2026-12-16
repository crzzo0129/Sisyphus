# 同一机体的手胸交接与纯掌对照

以下命令重新生成轨迹、同速工作量、逐关节 CSV 和比较图。

## 从零重算

工作目录为 `Sisyphus_stage3/hand_reach`。需要原 G1 资产目录下的 `playground_g1/xmls/g1_mjx_feetonly.xml` 与 `unitree_g1/assets`。默认在本目录上两级的 `Sisyphus/assets` 中寻找，可用环境变量 `SISYPHUS_ASSETS` 指定。环境为 Python 3.12.1、MuJoCo 4.1.0、NumPy 2.5.5 和 SciPy 1.18.1。出图另用 Matplotlib 3.11.2 与微软雅黑或 Noto Sans CJK SC。

```powershell
$py = (Get-Command python).Source
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MPLCONFIGDIR = Join-Path (Get-Location) 'outputs\mplconfig'
& $py -B -X utf8 replay_grade.py ramp_chest_15b
& $py -B -X utf8 transfer_check.py rerun_ramp_chest_15b
```

复现只需要代码、资产和 `recipes/ramp_chest_15b.json`。整个闭环从零速开始，一次连续积分到 37.8 s。输出 `rerun_ramp_chest_15b.{xml,npz,json}`。如果本地还有原始 NPZ，则额外比较位置、速度、控制、力矩、法向力和判据输入。现有机器上逐元素完全一致。不同库版本和浮点后端可能改变接触切换。原始轨迹 `qpos` 数组的 SHA-256 为 `9cdf76d442033e549b29e5e807f9052e6a5ae390ab7cf2dfff13bc7f312c788c`。

### 纯掌配对与统计

下面所有步骤只用重算产生的新前缀。模拟器不读取旧轨迹。第一条命令基于手胸配方创建纯掌对照。

```powershell
& $py -B -X utf8 grade_controls.py rerun_ramp_chest_15b rerun_grade_hands_15
& $py -B -X utf8 transfer_check.py rerun_grade_hands_15 --paired rerun_ramp_chest_15b
& $py -B -X utf8 transfer_clearance.py rerun_ramp_chest_15b rerun_grade_hands_15
& $py -B -X utf8 compare_transfer.py rerun_ramp_chest_15b rerun_grade_hands_15 rerun_shared_work_15
& $py -B -X utf8 compare_figure.py rerun_shared_work_15
```

只需要比较原始两组已保存的完整轨迹时，依次执行以下命令。

```powershell
& $py -B -X utf8 transfer_check.py ramp_chest_15b
& $py -B -X utf8 transfer_check.py grade_hands_15 --paired ramp_chest_15b
& $py -B -X utf8 transfer_clearance.py ramp_chest_15b grade_hands_15
& $py -B -X utf8 compare_transfer.py
& $py -B -X utf8 compare_figure.py
```

原 XML 引用了绝对路径。换机器后应先从 JSON 重新生成 XML、轨迹和复算数据。

### 固定 12° 的先导实验

```powershell
& $py -B -X utf8 replay_transfer.py hand_chest_12
& $py -B -X utf8 transfer_check.py rerun_hand_chest_12
```

该实验用于确认低坡上连续交接的可达性。靠近通过步态时钟安排，交接依据实时胸垫间隙。低坡连续 17 s 共推 2.767 m，7.466 s 触胸后再推 1.188 m。推力阈值判据用于变坡实验。

## 设计与因果顺序

1. `hybrid_scene.py` 固定保留原 G1 躯干惯量，整场移除头部可视与碰撞几何。胸垫按 `brace/model.py` 的形状采用一个横向胶囊，半径 43 mm，直段 90 mm，躯干局部端点为 (0.088, ±0.045, 0.248) m。对球使用摩擦 0.18、`condim=3`、`solref=.018 1`、`solimp=.80 .96 .0018`、`solreffriction=.15 1`。胸垫、九分块掌与原始脚整程固定，没有按阶段启停碰撞。
2. `grade_motion.py` 将两端平坡和中间 16 个过渡平面同时写入 MJCF。以初始坡面为坐标系，x 沿上坡、y 向机器人左侧、z 离坡面，重力固定在 `[-9.81 sin(12°), 0, -9.81 cos(12°)]`。地面以弧长 2.15 m 开始变陡，经过 3.2 m 达到 15°。同级 `gait_seed/ramp.py` 负责前段切平面中的状态观测和双掌追踪。
3. 每次物理积分后，`LoadEstimator` 使用实际球面接触力和接触位置，求等效推进力 `F_t + M_y/R`。其中 `F_t` 沿球下方的坡面切向，`M_y` 为机器人通过接触对球心产生的促滚力矩。另按双脚法向力加权估计足下坡角。两项都只使用最近 0.76 s 的历史。这里直接读取了求解器接触、已知地形和平面身份，未模拟实体传感器和时延。
4. `grade_driver.Gate` 要求上述均值至少为 80 N 和 14.94°，持续至少 0.22 s，且名义支撑位置已超过坡度过渡终点 75 mm。满足后锁定接下来的整步相位。门槛包含位置先验，禁止把触发时刻归因于单一推力信号。名义轨迹实测 24.196 s 发出靠近命令，步态相位 32 开始收近。
5. `grade_driver.Local` 将实测状态投影到末段惯性切平面，给独立逆动力学模型使用。该投影只影响求解器的输入。物理模型的根、球和重力保持原样。`PacedApproach` 通过骨盆横向位置和速度误差修正摆脚落点。`bridge_ref.Approach` 在四个步态周期内渐变身球距离、前倾、步长和掌位置，手臂继续交替辅助。
6. `bridge_wbc.BridgeController` 沿用全身逆动力学二次规划。58 个变量包含 35 个机器人广义加速度、双足六维力、双手三维力、球的两项滚动加速度和胸垫三维力。最近胶囊间隙小于 0.05 mm 后，才在 0.42 s 内提高规划胸部载荷权重。规划值只是约束和参考。物理世界仅由原 29 个位置伺服器和实际碰撞产生运动。
7. `transfer_check.py` 用同一 XML 独立逐步重播原始关节命令，检查球的线动量与角动量平衡、实际接触力、零外加力、关节限制和意外接触。`transfer_clearance.py` 仅作几何检查，额外放回一个禁用碰撞的原头部网格，不积分这一虚拟探针。该网格重叠不等于实装模型穿模。
8. `compare_transfer.py` 验证两组 XML 字节相同和触发前状态、速度、输入、法向力相同。主比较取 28.52–34.60 s 的八个完整周期，另按共同起点分别走满 0.80 m、从触发点走满 1.40 m 和完整回合统计。不同模式通过同一减速程序，因身球间距变化，全程和交接过程并非同速。只有第一项锁定相同稳态时长与步相。

## 文件和指标

| 后缀或字段 | 物理含义 |
|---|---|
| `.json` | 场景、掌垫、坡面、切换阈值、步态与控制参数，另有筛选摘要 |
| `.xml` | 实际前向动力学模型，未包含反事实头部探针 |
| `.npz` 中 `qpos, qvel, ctrl, tau` | 每 2 ms 一行的 43 维位置、41 维速度、29 维位置命令及实际伺服力矩。`qpos[36:39]` 为球心，`qpos[7:36]` 为关节角 |
| `N` | 左掌、右掌、胸垫、左足、右足、球地、非目标接触的法向力，单位 N |
| `reading` | 瞬时等效推力、一周期均值、瞬时脚下坡角、一周期均值、球下坡角、总足力。第一个完整周期前均值未就绪 |
| `active, alpha, chest_ref` | 是否转入上段控制、胸部目标载荷渐变系数、规划胸力。实际主载必须用 `N` 和独立审计数据判断 |
| `_check.json` | 独立接触和动力学审计。巡航窗口由触胸后 0.55 s 至减速中心前 0.25 s，因窗口不同与严格八周期对照有小差异 |
| `_check.npz` | 两掌各九元法向载荷、接触点、分布、滑移与球上接触合力矩。`local` 依次为左掌、右掌、胸垫、地面对球的受力，前三列为力、后三列为对球心力矩 |
| `_clearance.json` | 不同部位在整段轨迹中的最小有符号距离、时刻和部件名。负值表示几何重叠 |
| `shared_work_15.json` | 各比较窗口的功、力矩、滑移、关节与几何余量。`_joints.csv` 为逐组和逐轴展开 |

正机械功的主值按 `sum_j sum_i dt * max(0, τᵢⱼ (ωᵢⱼ + ωᵢ₊₁,ⱼ)/2)` 计算，避免不同轴的正负功互相抵消。还保留步首或步末速度积分值。组内峰值是该组各轴绝对力矩的最大值。组内 RMS 是各轴力矩平方和的时间均值开平方。法向承载份额与等效推进份额分别报告，后者计入滑动产生的阻滚力矩。滑速在实际接触点计算，按法向冲量加权。

## 灵敏度与失败复算

```powershell
& $py -B -X utf8 grade_pair_run.py grade_m31 --mass 31
& $py -B -X utf8 grade_pair_check.py grade_m31
& $py -B -X utf8 grade_pair_run.py grade_mu24 --mu .24
& $py -B -X utf8 grade_pair_check.py grade_mu24
& $py -B -X utf8 grade_pair_run.py grade_155 --angle 15.5
& $py -B -X utf8 grade_pair_run.py grade_m32 --mass 32
& $py -B -X utf8 grade_sensitivity.py grade_end16 --grade 16
& $py -B -X utf8 grade_sensitivity.py grade_threshold84 --push 84
```

场景质量和摩擦参数对控制器可见。灵敏度检验不等价于对未知负载的适应试验。某组在靠近触发前失败时，两条控制分支仍会给出相同输入，因此只记录共同前缀的失败。`grade_pair_check.py` 对任一侧未完成的回合不生成可比性能结论。每次用相同前缀重新运行会覆盖相应的生成物，另用新前缀可以保留原始试验。
