# A smaller startup observer

The phase controller in PHASE.md already has a one-scalar ablation. Here we keep the same controller, the same scalar-to-command conversion and the same 24 physical initial conditions. Only the inputs to the load estimator change. The full-state feedback tracker remains active.

## Results

| Startup estimate | Completed out of 24 | Passed | Also passed 6 mm on the ten sampled pairs |
| --- | ---: | ---: | ---: |
| One scalar from the left elbow | 23 | 20 | 14 |
| One scalar from the left elbow and wrist roll | 23 | 21 | 15 |
| One scalar from all 29 joints | 23 | 22 | 17 |
| Separate mass and incline estimates from all 29 joints | 23 | 23 | 17 |

The sparse variants were evaluated on the same previously reported cases. The elbow-only estimator gains one case and loses three against the all-channel scalar. Adding the wrist reduces the losses to two. All four variants terminate early under the heaviest combined disturbance. A larger set or a sensor transfer experiment is needed before drawing broad conclusions.

## What the estimator reads

The feature selection procedure uses only the 24 calibration episodes in OBSERVER.md. For each temporal filter and subset of joints it evaluates leave-one-out regression error with a penalty for expected measurement noise. The selected filters subtract means from different time windows, suppressing per-channel constant encoder offsets. The regression uses angles in milliradians relative to the same nominal trace.

* With only left elbow pitch available, subtract the mean of readings 1–4 from the mean of readings 17–32. Multiply this contrast by 1.0623 to predict the effective load offset in kg.
* With left elbow pitch and left wrist roll, subtract the mean of readings 1–8 from readings 17–32 for each channel. Multiply the two contrasts by 0.9083 and 0.4363 and add the results.

The weight and slope offsets used by the phase map are the effective-load estimate times the fixed factors 0.28180 kg and 0.15281° per unit. The response is calibrated to this controller, contact geometry and startup pose. The elbow reading alone does not uniquely identify mass or incline.

On the 53 identification conditions, the two temporal estimators have mean absolute errors of 0.0844 and 0.0442 equivalent kg. Adding independent Gaussian noise of 0.1 mrad per reading raises these to 0.0929 and 0.0494. A constant per-channel Gaussian bias with standard deviation 0.5 mrad changes the estimates by less than 10⁻¹² kg. These perturbations affect only the startup estimate. The compensation and pose tracker were evaluated with ideal simulated feedback. The runtime implementation reproduces the full target increment table on five checks using only the selected encoder channels.

## Different conditions at the same load index

An extra test fixes the empirical index Δmass + 4.7 × Δincline at −0.90, 0 or +0.90. At each level the four mass offsets are −0.94, −0.47, +0.47 and +0.94 kg. Inclines follow from the index equation, with no transverse offset. This keeps the controller's design index fixed within each group. It does not enforce equal gravitational forces.

With access to all 29 joint angles the one-scalar approach passes 11 of 12 and the separate estimates pass 12 of 12. All 24 trajectories finish. In the sole failed screen, the combined foot support briefly drops to 19 N against a 20 N threshold. Both variants reach 6 mm clearance on the ten sampled pairs in eight cases. The small difference limits what this test shows about separating the parameters.

## Reproduction

Install the phase-controller files first. Run the nominal case, observer identification and phase-map build as in PHASE.md. The following commands regenerate these checks.

~~~text
python sparse_check.py --motion
python matched_load.py
python score_sparse.py
~~~

The final command reads the included cases. To check newly generated outputs, first run python run_phase.py --group test scalar and then python score_sparse.py --folder outputs.

The small NumPy runtime needs selected angles in radians. A value of one or two selects the saved calibration file. The map and reference tracker are otherwise unchanged.

~~~python
from phase_response import PhaseMap, step_targets
from sparse_runtime import SparseStartup

sensor = SparseStartup.load("outputs/sparse_2.npz")
maps = PhaseMap.load("outputs/phase_map.npz")
u = step_targets(s.u)

def feedforward(i, selected_angles):
    return u[i] + sensor.compensation(selected_angles, i, maps)
~~~

Add the normal full-state feedback and clip as in PHASE.md. The selected angle vector is ordered as left elbow, then left wrist roll for the two-channel version. The one-channel version needs only the elbow vector. Tick zero resets the sensor. Read encoder responses at the next 32 ticks, spaced 20 ms apart.
