# Sisyphus G1 closed-loop pushing references

The examples below use a free 29-joint G1 and a free solid sphere of radius 0.72 m. The solver sees the full simulated state of both bodies. Each condition uses its own optimized reference, feedback gains and timing. These are simulated control baselines. They do not establish a learned policy, automatic mode choice, material calibration or hardware feasibility.

| Case | G1 configuration | Incline | Mass | Recorded displacement |
| --- | --- | ---: | ---: | ---: |
| chest14 | Head geometry removed, visible padded chest and two curved nine-contact palms | 14° | 40 kg | 3.297 m |
| back14 | Head geometry removed, original upper back shell | 14° | 40 kg | 3.195 m |
| back12 | Head retained, original rear cover mesh named logo_link | 12° | 30 kg | 3.357 m |

## Run

Use Python 3.12. Dependencies are pinned to the versions used in the original simulations. Supply the original G1 assets separately. Set the environment variable `G1_ASSETS` to a directory containing both `playground_g1/xmls/g1_mjx_feetonly.xml` and `unitree_g1/assets/` with its unmodified mesh files. The adjacent project assets directory is detected when present. This code package contains no upstream XML or mesh files.

From this directory run

```text
python -m pip install -r requirements.txt
python reproduce.py --list
python reproduce.py chest14 back14 back12
```

Each JSON case contains a seed posture, nine optimized samples of a half gait, two short support transitions, feedback weights and numerical checks. The program reconstructs the reference, linearizes the plant, solves a time-varying LQR and runs MuJoCo from zero velocity. It then replays the recorded commands at 2 ms intervals and independently checks triangle distances every 40 ms. Extracted references and regenerated traces go under `outputs/`. A replay alone can be run with `python drive.py --replay run_chest14` after a successful run.

The controller writes only 29 actuator position targets every 20 ms. There are no kinematic base constraints, state restores between phases, ball velocity commands or applied forces. Earlier inverse dynamics calculations estimate necessary contact forces when designing the gait. MuJoCo recomputes all contact forces in forward simulation. The trace files include `t`, `qpos`, `qvel`, `ctrl`, normal contact forces `fn`, ground reactions `grf` and sole pressure endpoints `ends`. State arrays include an extra terminal sample with the preceding command duplicated.

## Checks and limits

The original combined torso inertia is retained when removing head geometry. The additional contact pads have no independent mass. The feet retain the original boxes. Shoe and sphere sliding friction against the ground are 0.85 and 0.80, rolling resistance is 0.015 m, torso friction is 0.18 and palm friction is 0.28. Contact parameters describe simulation assumptions. No load capacity is inferred for the back cover. Changing only the head geometry on an optimized headless pose can cause severe interference. The intact case uses an independently solved pose.

Every plan starts from zero velocity, accelerates, alternates steps, brakes and holds for 3.2 s under load. Small residual motion is expected. `*_contacts.json` reports actual contact coverage and transient unloading at each physics step. `*_geometry.json` reports a separate sampled distance audit including head clearance. Negative head clearance in a headless case is the counterfactual result of restoring the head mesh at that pose. The selective self-collision model and sampled distance checks cannot certify exhaustive collision freedom.

`*_verification.json` reports expected and observed scalar measures, command replay errors and SHA-256 comparisons of the generated state arrays. Exact hashes can differ across machine architectures, simulation builds or numerical libraries. Inspect trajectory length, displacement, joint margins, residual drift and replay error together. The published numerical references make it possible to recompute the entire closed-loop rollout without distributing raw recorded motions.


## Additional conditions

See [the 22 degree comparison](BACK22.md) and [extended holding and heavier pushing](NUMERICS.md) for six additional controller references.
