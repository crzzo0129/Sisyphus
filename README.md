# Sisyphus

A floating-base G1 pushes a 1.44 m sphere uphill. Both bodies have free joints. The only control input is a vector of 29 position targets. Gravity is fixed throughout every rollout. A variable-grade course uses the upper envelope of adjacent incline planes in the lower slope frame.

[Stage 3 results and controls (中文)](stone/CHOICE.md) · [19° matched comparison](gait_seed/crest/PALM19.md) · [Loaded turn and encoder bias](brace/pivot/BIAS.md)

## Reproduce a result without a GPU

Commands below use PowerShell from the repository root. The CPU experiments used Python 3.12.1. The asset manifest refers to public G1 files from [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Review the upstream licenses for those assets. The fetcher checks each file against a SHA-256 digest and leaves conflicting files untouched. You can also point it at a local copy and omit `--fetch`.

```powershell
python -m pip install -r gait_seed/requirements.txt
python -m stone.assets ./assets --fetch
$env:G1_ASSETS=(Resolve-Path ./assets).Path
$env:SISYPHUS_ASSETS=$env:G1_ASSETS
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B hand_reach/replay_grade.py ramp_chest_15b
python -B hand_reach/transfer_check.py rerun_ramp_chest_15b
python -B -m stone.quality hand_reach/outputs/transfer/rerun_ramp_chest_15b.npz
```

On Linux set `G1_ASSETS` and `SISYPHUS_ASSETS` to the same absolute asset directory and export the three thread variables before running the Python commands. Keep the generated XML, JSON and NPZ together. Generated outputs may include absolute local mesh paths. The small, portable input recipe lives in [hand_reach/recipes](hand_reach/recipes).

This reconstructs a 37.8 s closed-loop 12° to 15° ascent. A rule based on known terrain, measured loads and gait phase triggers a hand-to-chest approach. At the nominal 30 kg, the sphere rises 1.69 m over approximately 7 m. A second pass integrates the logged commands from the initial state, including 18,900 physics steps. Inspect `results/checks/rerun_ramp_chest_15b.json` and the corresponding files under `hand_reach/outputs/transfer`. Small numerical differences across machines can change contacts.

To continue with an arm-only counterfactual, run the following with the same environment.

```powershell
python -B hand_reach/grade_controls.py rerun_ramp_chest_15b rerun_grade_hands_15
python -B hand_reach/transfer_check.py rerun_grade_hands_15 --paired rerun_ramp_chest_15b
python -B hand_reach/transfer_clearance.py rerun_ramp_chest_15b rerun_grade_hands_15
python -B hand_reach/compare_transfer.py rerun_ramp_chest_15b rerun_grade_hands_15 rerun_shared_work_15
```

The two branches have the same state, actions and forces through the decision. On the upper incline, eight gait cycles at closely matched speed show lower peak shoulder torque with chest support (23.44 to 10.41 N·m) and higher total positive work per meter (698.6 to 726.7 J/m). This comparison does not demonstrate lower battery use or prove the need to change posture.

## Other controllers

| Trial | Command | Further checks |
| --- | --- | --- |
| Two palms, intact head, 12° to 15° | From the root run `python -m gait_seed ramp_run1` | [Recipe and audit](gait_seed/REPRODUCE.md) |
| Two palms, intact head, 12° to 18° | Inside `gait_seed` run `python steep.py aim18 run18 --indices 1 --workers 1` followed by `python validate_steep.py run18_01` | [Raw meshes, ablations and support](gait_seed/STEEP_RESULTS.md) |
| Chest/hand, 40 kg and 45 kg | Inside `brace` run `python reproduce.py chest14 chest15` | [Control references](brace/REPRODUCE.md) |
| Back support | Inside `brace` run `python reproduce.py back12 back14 back22 back22soft back22preload back22precision back22hold20` | [Contact models](brace/BACK22.md) and [numerical sensitivity](brace/NUMERICS.md) |

The head is removed before the start of the chest-support and steep back-support tasks. The aggregate trunk inertia is retained. Back support begins with the robot facing downhill. The 22° rollouts use a 22 kg sphere and selected cases change contact compliance, preload and friction impedance. The simulated stone has a specified mass and solid-ball inertia. Its texture is decorative. No strength, friction or durability claim is made for the physical hardware.

## Render a replay

Install FFmpeg, ModernGL and Pillow, then use an OpenGL 3.3 context. Headless systems with EGL can set `STONE_GL_BACKEND=egl`. For the on-screen labels set `STONE_FONT_CN` to a CJK font file and `STONE_FONT` to a Latin font file, or use the system defaults for Windows or Linux. Use `--raw` for an unlabelled frame.

```powershell
python -m pip install moderngl==5.13.0 Pillow==13.0.0
python -m stone.movie hand_reach/outputs/transfer/rerun_ramp_chest_15b.npz replay.mp4 --source wbc --cam lead
```

Use `--frames 1 27.8 33` to save still frames. The renderer draws saved joint positions and sphere orientation, with no pose interpolation. Only camera motion is smoothed. The default replay speed is 1×. For plate forces add `--pads --audit results/checks/rerun_ramp_chest_15b.npz`.

## Residual reinforcement learning

PPO trains a single 50 Hz actor with all 29 joint outputs. The training scenes use MuJoCo Warp. Native replay uses a shell model with a 2 ms simulation step. The real-time whole-body feedback controller above is a separate comparator and can generate a prior. A transfer prior contains joint targets, nominal postures, velocities and contact targets at 20 ms intervals. At test time the reference does not write to the physics state after initialization. It supplies the timing of the transition.

Training has been run using Python 3.11, PyTorch 2.11.0+cu128, NumPy 2.4.4, MuJoCo and MuJoCo Warp 4.1.0, and Warp 1.20.1. Install the matching GPU builds in a separate environment. With the assets set as above, this example trains on the 12° hand-to-chest reference on **one** visible CUDA GPU.

```bash
python -m stone.train --out runs/transfer12 --mode transfer --motion transfer12 --torso-mesh --matched \
  --slope 12 --mass 30 --speed .2 --period .76 --moving .82 --mu .28 --body-mu .18 \
  --pad-shape tile --pad-tau .018644495991675683 --sole-tau .006 --ball-tau .016 \
  --shear-tau .15 --body-tau .018 --dt .002 --horizon 850 --load-weight 1.20 \
  --contact-slip 5 --smooth .25 --scale .42 --risk .85 --sigma .185 --end-sigma .03 \
  --drive 1.0 --epochs 3 --lr .00025 --minlr .000004 --maxlr .00059 --seed 301 --noise .0035 \
  --worlds 2048 --mb 8192 --steps 98304000
python -m stone.evaluate runs/transfer12/iter00750.pt --seconds 17 --dt .002 --shell --out results/handoff
python -m stone.quality results/handoff.npz
python -m stone.validate runs/transfer12/iter00750.pt results/tests/starts --threads 3 --n 65 \
  --seed 995371 --seconds 17 --dt .002 --shell --goal 2.6 --ylim .1 --rollback .03
```

The trajectory screen checks duration, final displacement, lateral drift and rollback. A physical audit should always follow a passing screen. The nominal actor sees the simulated ball state. `--inputs robot` withholds ball observations and `--inputs inertial` additionally withholds global translation and base linear velocity. Both retain the clock and previews. `python -m stone.test_course --gpu 64` compares sensor loads and short dynamics between native and Warp backends on a fixed ramp. A CPU-only diagnostic can omit `--gpu 64`.

Learned-policy checkpoints, videos, proprietary assets and machine-specific logs are excluded from this repository. A seed and a training recipe do not guarantee identical learned weights across hardware.

## Paired policies and 500 Hz validation

[Training configurations](stone/recipes.json) use repository-relative paths. The recipe command prints the full training command. Add `--run` to start one process. The intermediate checkpoints are essential, because fine tuning from the final policy would be a different experiment. The following three lines train the ancestor and both descendants. Each run has 2,048 worlds, 32 policy steps per update and ten physics steps per policy step. Training can be resumed from the same output directory.

```bash
python -m stone.recipe base --run
python -m stone.recipe randomize --run
python -m stone.recipe paired16 --run
```

| Recipe | Parent and iteration | Question |
|---|---|---|
| base | random initialization | Can one actor follow an exchange from palms to chest on a fixed grade? |
| randomize, robot, inertial, pressure | base at 750 | How much does the input mask matter with the same mass and slope randomization? |
| paired16, robot16 | randomize or robot at 750 | Can one set of weights follow either reference as a 12° slope rises to 16°? |
| pause18 | paired16 at 250 | Can the palms stop and restart the ball on 18°? The head and its collision shape are retained. |
| assurance | randomize at 750 | What changes when substep load, stop speed and the first servo effort enter the reward? |
| newtouch | inertial at 2000 | Do pressure inputs help when their initial network columns are zero? |

Inertial observations keep ideal root orientation, angular velocity, joint state, action history, clock and the fixed reference. Robot observations also retain absolute lateral position, height and linear velocity. The pressure option uses the inertial set and adds readings from the last complete control interval and a low-pass filter. None of these three actors is given the measured ball pose. The assessor and training reward use simulation state.

```bash
python -m stone.test_course --name pause18
python -m stone.test_branch
python -m stone.test_assurance
python -m stone.screen --test
python -m stone.screen runs/randomize/iter00250.pt results/tests/check --threads 3
python -m stone.screen runs/paired16/iter00250.pt results/tests/choice --threads 3 --rows 1 --slope 11 12 13 --mass 26 28 30 32 34 --branch -1 0 1 --goal 5.8
python -m stone.evaluate runs/paired16/iter00250.pt --out results/choice --seconds 36.5 --dt .002 --shell --sole-tau .006 --ball-tau .016 --shoulder-gate .5
python -m stone.quality results/choice.npz
```

Branch 0 gives the palm-to-chest reference, 1 keeps the palms, and −1 decides once at 14.80 s from the largest shoulder-axis RMS torque divided by its actuator limit, sampled at 50 Hz over the previous 1.52 s. This hand-designed rule commits before the previews diverge. It does not communicate mass or slope. The low-level actor can still have privileged observations. The rule has no claim of optimality.

The native screen distinguishes path success, uninterrupted support from the first physical sample and continuous support following an initial catch within 50 ms. The last score only exempts an initial air gap between palms and ball. Neither the ground contacts nor the rest of the episode are given a grace period. After capture the full support, end-speed, joint, collision and contact-mode checks apply. Torque saturation is a separate column. Five test rows reuse one nominal state and four perturbations at every mass/grade pair. A grid is a paired stress test, not 125 independent draws from a deployment distribution.

### Leg odometry

The kinematic option estimates position and velocity offsets from the prescribed stance and measured leg kinematics. Six joint rotations and fixed link transforms give the sole center relative to the pelvis. Planned foot loads weight the left and right stance estimates. The previous estimate is integrated in the lateral direction. Support slip, incorrect timing and attitude drift can bias it. It uses an ideal attitude expressed in the starting ramp frame.

Run `python -m stone.test_leg` to compare the leg calculation with native MuJoCo. Add `--leg-odometry` to the evaluation or screen of a robot-input actor to estimate translation with no further training. The recipes `kin16` and `robot16plus` fine tune from the same robot16 checkpoint using the same settings except for estimation. The actor and the assessor are separate. Neither estimation nor the policy is a hardware validation.

## Additional whole-body feedback experiments

Run the following commands in their indicated directories. They regenerate continuous dynamic trajectories from initial conditions and then audit the commands. Choose a fresh output prefix for the stepping tests.

```bash
cd brace/pivot
python run_controls.py upper180 upper180low palm90
python run_steps.py twofeet
python run_chain.py --centered-control
cd ../../gait_seed
python restart.py release pause_trial --index 2
python validate_steep.py pause_trial
python pause_analysis.py pause_trial
python pause_dataset.py pause_trial
python rolling_balance.py pause_trial
python hand_margin.py margin_trial --floor 36 --stress --compound
python stress_review.py margin_trial_load margin_trial_compound
```

[Continuous palm, feet, torso and back transfer](brace/pivot/CHAIN.md) starts with the feet pointing uphill. Repeat the control with the sphere centered to test sensitivity to its initial lateral offset. [Chest, shoulder and back](brace/pivot/README.md) and [moving both feet](brace/pivot/STEPS.md) document different episodes with a freely moving sphere. The steep pause uses the original head geometry. The upper-body rotation uses an initially headless collision model throughout.

## 中文入口

[变坡手胸交接和同速对照](hand_reach/TRANSFER.md) · [上陡坡与消融](gait_seed/STEEP_RESULTS.md)

九块曲面掌垫分别计算接触。报告中的二维承压比例按法向冲量加权，不能折算成真实皮肤接触面积。按步积分与重放可以发现不合理外力、关节超限或接触误差，但无法证明真机可靠性。
