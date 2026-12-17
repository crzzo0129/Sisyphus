# 推石上坡时，机器人如何决定是否换胸

在同一条最高 18° 的坡上，两次都使用 choose18 第 750 次更新的网络。初始位置与速度逐项相同，场景参数只改变球重。网络每秒生成 50 次全身关节目标修正。重力、地形、机器人、球的碰撞模型和控制器设置保持不变。球重和球的实际位置与速度只用于仿真和评价。

| 核验量 | [29 kg](experiments/choice/p18light.json) | [31 kg](experiments/choice/p18firm.json) |
|---|---:|---:|
| 决策时的肩部负荷 | 53.77% | 55.36% |
| 选择 | 保持双掌 | 胸掌配合 |
| 胸垫承载超过 10 N | 0 s | 7.406 s |
| 上坡躯干前倾中位数 | 30.47° | 41.95° |
| 最大回滚 | 1.29 mm | 4.41 mm |
| 沿坡球心净推进 | 12.551 m | 12.558 m |
| 球心抬升 | 2.420 m | 2.420 m |
| 本体记录重算的控制目标 | 4,505 次全相同 | 4,505 次全相同 |

第 15.20 秒只做一次决定。对两肩的六根轴各取前 76 次力矩读数的均方根，除以该轴上限，取六者最大值。读数取每 20 ms 控制区间的最后一个物理步。小于 55% 选手推，达到 55% 选胸掌配合。55% 是在开发中选择的规则。它不代表电机的热限制。两条动作参考有相同前缀，选择发生在预览能看到动作分歧之前。物理状态从未因为选择而改写。

网络用机器人姿态、角速度、关节角和角速度、参考动作、足部运动估计以及已知时钟。上述选择器另用肩轴力矩。两种参考动作的具体时序由控制器设计者提供。结果只能说明本体反馈能让同一个低层网络执行不同的推法。时机、路线和接下来是否应该转背仍然是开放问题。

## 总是手推能否达成目标

把两种反事实都从零重算，按同一球重、滚阻、地形、初态和检查点配对。下面是开发阶段的数据。每个检查点测 15 个工况，相邻检查点来自同一训练过程，不能解释为独立训练次数。最后一列允许事后知道哪个动作成功，只给出了可达到的上界。

| 组别 | 固定换胸 | 固定手推 | 55% 规则 | 至少有一种成功 |
|---|---:|---:|---:|---:|
| [全状态，9 个检查点](experiments/choice/full_grid.csv) | 111/135 | 118/135 | 119/135 | 125/135 |
| [本体控制，3 个检查点](experiments/choice/sensor_grid.csv) | 33/45 | 37/45 | 35/45 | 39/45 |

全状态组原有的 50% 规则会在 135 对里全部选胸推。55% 规则在全状态组比固定手推只多 1 次，在本体组少 2 次。两组覆盖的重量区间也有区别。现有证据不足以支持自适应有稳定优势。两段示范不属于独立成功率验证。

[统一的任务判定](push_metrics.py)要求送上平台、松手与站稳、回滚小于 20 mm、横向偏移小于 100 mm、关节在范围内、膝角超过 0.15 rad、无异常承载、地形法向误差小于 2°、双脚合计和球地载荷分别大于 10 N。稳定性按最后一秒计算。路线上每个时刻都用力、胸部负荷是否足够以及是否触及力矩限值另行报告。逐步密检还会独立重算动力学、原网格间隙和功的平衡。

此前另一次 19° 试跑的第 50.388 秒只有一个无接触采样点。最近的掌垫距球面约 0.68 微米，球仍在上滚。在四个起点重放同一组关节命令，步长改用 1、0.5、0.25、0.125 ms 后都没有脱离。这是局部敏感性检查。[20 次重放记录](experiments/choice/gap.json) · [复算程序](contact_gap.py)

## 复算

在根目录按 README 准备依赖和资产。公开目录提供小型结果、训练配置和验证程序。重新训练的数值轨迹可能因硬件和接触求解细节而异。

~~~text
python -m stone.check_choice
python -m stone.test_branch
python -m stone.recipe choose18 --parents
~~~

启用 GPU 复训时给最后一条命令加 --run。以 29 kg 为例计算一条完整轨迹。换成 31 kg 时，给输出换一个名字。控制器输入保持相同。

~~~text
python -m stone.evaluate runs/choose18/iter00750.pt --out results/light --mass 29 --seconds 90.1 --shell --dt .002 --sole-tau .006 --ball-tau .016 --rolling-mm 15 --reserve .025 --hull 192 --shoulder-gate .55
python -m stone.quality results/light.npz
python -m stone.summit_audit results/light.npz
python -m stone.mesh_audit results/light.npz
python -m stone.proprio runs/choose18/iter00750.pt results/light.npz results/checks/light.npz --reserve .025
~~~

## 冻结后的独立测试

[配对脚本](holdout_delivery.py)在开发网格内部生成 48 组连续分层样本。每组分别测试单凸网格、圆柱拼接、单凸网格加变化的鞋地摩擦。在同一组内始终保持两种动作的初始条件和物理参数相同。不同地形组复用同一组质量和滚阻，分开汇报。前六个样本同时执行在线规则，并核对整条轨迹是否逐位等于对应的固定分支。其余样本根据相同历史上的负荷取对应分支。第一目标为完成推送。肩部力矩平方积分与正机械功只在两种动作都成功的工况比较。

~~~text
python -m stone.holdout_delivery results/heldout runs/choose18/iter00750.pt --group hull friction arc --threshold .55 --reserve .025 --threads 2
python -m stone.holdout_delivery results/heldout_full runs/twoway18/iter03000.pt --group hull friction arc --threshold .55 --reserve .025 --threads 2
~~~
