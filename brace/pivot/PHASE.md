# Load-dependent feedforward through a push, a turn and backward walking

## Question

Can the same 32 encoder samples compensate for a heavier sphere and a steeper ramp when both change together? The baseline is rolling30guard in ROLLING.md. It still requires full simulated state to track the motion. The startup estimator in OBSERVER.md alone is limited to the 29 joint angles. All motion tests run a floating-base robot and a free sphere from rest with joint position targets at 50 Hz. The integration interval is 2 ms.

The three controllers use identical position references, feedback gains and initial states. All include a 0.03 rad increment on the right hip yaw target for two ticks starting at 44.90 s. This reduces the load-transfer excursion of the right ankle. The earlier 31- and 16-condition results in OBSERVER.md have the original hip command and should be compared separately.

| Controller | Change after the 640 ms observation window |
| --- | --- |
| fixed | No load correction |
| static | Joint target changes from the nominal sphere wrench and support allocation in OBSERVER.md |
| phase | A dynamic response during walking, a support response during rotation and small arm corrections for clearance |

## Paired results

The 32-case stress test changes mass, incline and initial transverse offset together. The order and offsets are identical across controllers.

| Controller | Completed all 69.50 s | Passed the screen | Also reached 6 mm on the ten sampled pairs |
| --- | ---: | ---: | ---: |
| Fixed tracker | 20 | 13 | 9 |
| Static balance | 26 | 21 | 11 |
| Phase-dependent response | 31 | 30 | 21 |

All 21 static passes remain passes with the phase-dependent response. Nine additional motions pass. Of the two remaining failures, one loses tracking after 35.86 s. The second completes but exceeds a joint bound by 0.22 mrad. Several passed cases have smaller self-clearances than the selected 6 mm margin, so the success count should not be used as the number of audited motions. The stress group was already used to characterize the earlier method.

The separate 24-case test includes a simpler observer. Its single estimate uses the effective-load projection of the original regression. The 24 calibration examples determine a fixed least-squares split of each unit of effective load into 0.28180 kg and 0.15281°. The remaining phase-dependent control law is unchanged.

| Controller | Completed all 69.50 s | Passed the screen | Also reached 6 mm on the ten sampled pairs |
| --- | ---: | ---: | ---: |
| Fixed tracker | 16 | 9 | 6 |
| Static balance | 22 | 20 | 14 |
| Phase-dependent, one load scalar | 23 | 22 | 17 |
| Phase-dependent, separate mass and incline | 23 | 23 | 17 |

Both phase-dependent variants lose tracking at the heaviest combined challenge of +0.892 kg and +0.140°. The scalar-only correction also loses foot support in one lighter case. Separating mass from slope improves the main screen by one case, with no increase in the count reaching 6 mm on the ten sampled pairs. These data support a useful simpler baseline and give limited evidence about the need for separate estimates.

In the separate mixed example at 12.10°, 30.50 kg and −2 mm of initial transverse offset, the three runs have identical initial-state and first 640 ms command hashes. The fixed and static controllers lose tracking at 34.98 and 40.34 s. The two corrected controllers infer the same offsets of +0.4912 kg, +0.10237° and −1.9945 mm. The phase-dependent controller completes with at least 10.56 N of robot–sphere support. The difference comes from the choice of corrections after identification.

| Full replay | Progress | Rollback | Minimum self-gap | Minimum ground force on sphere | Loaded shoulder samples touching original triangles |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12.10°, 30.50 kg, −2 mm | 3.62093 m | 17.28 mm | 6.372 mm | 273.56 N | 1,798 / 1,798 |
| 12.00°, 31.00 kg | 3.62092 m | 17.39 mm | 6.356 mm | 277.72 N | 1,800 / 1,800 |
| 12.25°, 30.00 kg | 3.62074 m | 17.60 mm | 6.718 mm | 268.68 N | 1,795 / 1,795 |

Each of these three trajectories passes the full 1,582-pair audit at all 34,750 integration steps. Replaying the motor commands on the reference build reproduces positions, velocities and forces with zero recorded error. The examples were selected during development. They show feasibility in this model and do not estimate a population success rate.

## Rolling and mechanical work

The rolling check transforms sphere angular velocity to the slope frame. It compares the center's tangential velocity to [Rωy, −Rωx]. The mixed episode gains 3,620.93 mm uphill, while the integral of Rωy gives 3,616.83 mm. The time integral of the full tangential speed discrepancy is 4.725 mm over a 3,874 mm center path. Its 95th percentile is 0.327 mm/s. The other two examples have 4.668 and 4.743 mm of accumulated slip. This is a kinematic rolling test at the nominal sphere radius.

An additional motor replay reproduces generalized actuator torques exactly. In the mixed trajectory the sum of torque times joint displacement gives 953 J of net motor work, compared with 939 J using the average endpoint joint velocities. Sphere and robot gravitational potential increase by 227 J and 236 J. The remaining energy difference includes contact loss, friction and integration effects. The three joint groups contribute approximately 1,184 J from the legs, 128 J from the waist and 166 J from the arms to the sum of positive joint work. These are mechanical quantities. Electrical losses and the energy cost of holding torque are outside this check.

## Reproduction

Use the same MuJoCo, NumPy and SciPy build and the same Playground G1 assets as rolling30guard. Start in the turn directory. The nominal trajectory and a calibrated observer are the only prerequisites. The scripts regenerate the offline matrices.

~~~text
python run_rolling.py rolling30guard
python run_observed.py identify
python run_phase.py build
python phase_episode.py mixed --paired
python phase_episode.py heavier incline
python phase_mechanics.py
python run_phase.py --group stress fixed static phase
python run_phase.py --group test fixed static phase scalar
python run_phase.py --group dev phase
python score_phase.py --folder outputs
python plot_phase.py --folder outputs
~~~

Running python score_phase.py alone checks the published compact records. The optional plot_phase.py script requires Matplotlib. It draws the paired outcomes as SVG and PNG files. The build command stores the nominal transition derivatives in outputs/disturbance_linearization.npz. This intermediate file is several hundred MB. It can be discarded once outputs/phase_map.npz has been written. Keep the latter file and outputs/observer_coefficients.npz for online estimation.

## Online use

Feed the actual encoder angles in radians at the beginning of each 20 ms interval. The first call resets the estimator. At 640 ms the 32 samples determine one fixed parameter estimate. Computing the full correction table at that instant uses only the stored maps, the estimated mass and incline offsets and a fixed time grid.

~~~python
import numpy as np
from phase_response import PhaseRuntime, step_targets

runtime = PhaseRuntime.load(
    "outputs/observer_coefficients.npz", "outputs/phase_map.npz"
)
nominal = step_targets(s.u)

def targets(i, qpos, state_error):
    inc = runtime.compensation(qpos[7:36], i)
    feedback = s.feed[i] - s.K[i] @ state_error
    return np.clip(nominal[i] + inc + feedback, s.low, s.high)
~~~

The estimate is available as runtime.sensor.estimate. Its units are kg, degrees and mm. The lateral estimate is fitted jointly to reduce crosstalk and does not directly command the uphill support force. The current controller assumes fixed disturbances throughout an episode. Calibration does not identify sphere mass or slope online after the startup window.

## Dynamic response

Let x be a deviation in position and velocity tangent coordinates and u a change in motor targets. At each nominal control interval the approximate dynamics are

~~~text
x_next = A x + B u + D p
p      = [mass change in kg, slope change in degrees]
~~~

The script approximates A and B by repeating one midpoint substep linearization ten times. It evaluates the two columns of D by centered finite differences across independent perturbed plants, all starting at the same nominal state and using the same held motor command. The steps are 0.08 kg and 0.017°. Saturated actuator columns with more than 0.002 rad of excess request are removed from the local model.

The discounted Riccati recursion uses a quadratic tracking cost, extra weight near joint limits, and foot and sphere position terms. P is the state cost matrix for the next interval and h is its state–parameter cross term. The discount is 0.996.

~~~text
V = discount P
H = R + transpose(B) V B
L = solve(H, transpose(B) V A)
c = V D + discount h
g = solve(H, transpose(B) c)
F = A - B L
P_previous = Q + transpose(F) V F + transpose(L) R L
h_previous = transpose(F) c
~~~

A forward sweep starts with the zero response matrix X at tick 32, so it neglects the small state deviation already present at startup. The sweep computes U = −L X − g and X_next = A X + B U + D. The existing feedback controller will already supply −K X. To preserve that controller, the offline feedforward table stores U + K X. The approximate linearized system is only used to design the command. All test trajectories are evaluated by the original nonlinear simulator.

The dynamic response ramps in over 13 ticks. A 0.72 s blend beginning at 10.85 s switches to the support response. A 0.68 s blend beginning at 43.12 s returns to the dynamic response. The transition uses the earlier opposing foot-force maps with additional windows at 33.71 and 36.92 s. A transverse tracking adjustment uses the existing gain column for the sphere's lateral coordinate. The effective load estimate is the mass offset plus 4.7 times the slope offset in degrees. This coefficient and the window gains reflect the development cases.

At higher estimated loads, the right shoulder roll target is adjusted by up to 0.012 rad around 37.62 s to keep the original triangle mesh against the sphere. After 47.96 s the left arm opens by up to 0.022 rad to clear the moving left hip. These are motor targets. The contact shapes, collision rules, joint limits and recorded states do not change.

An optional profiles argument in load_jacobian.design multiplies the corresponding columns of D by a prescribed [kg, degrees] schedule before the backward sweep. A known future incline is an extra assumption. The fixed-disturbance evaluations never use it.

## Evaluation design

The development group contains 12 selected challenges, including combined disturbances. The 32-case stress group reuses the wide offsets from OBSERVER.md for paired controller comparisons. A separate 24-case test uses independent permutations of 24 equal bins on each axis and a uniformly drawn value inside each bin. The axis ranges are ±0.90 kg, ±0.19° and ±3.5 mm and the random seed is 190217. All variants see the same ordered physical initial conditions.

A screen checks every 2 ms for support, actuator and joint limits, sphere–floor continuity and contact with the original positively loaded shoulder triangles. It checks ten self-distance pairs at 20 ms intervals. A completed motion must still pass the progress, rollback, stop and orientation criteria in OBSERVER.md. The additional count for a 6 mm gap applies only to the ten sampled pairs. The selected episodes separately replay every motor command and inspect 1,582 self-distance pairs at every integration step. A screen does not certify a trajectory. None of the results demonstrates hardware transfer.
