# Higher combined mass and incline

## What changed

The 640 ms observer, 50 Hz feedback gains, free-body model and joint bounds in PHASE.md are unchanged. For this experiment only the schedule of motor position targets changes. The measured input to the extra observer is a sequence of 32 samples of 29 joint angles. Full simulated state is still required by the underlying motion tracker. This is a fixed motion with adaptive feedforward in simulation.

The estimate is summarized for gating by h = Δmass + 4.7 Δincline, with the mass in kg and incline in degrees. For h at or below 1.20 the targets are exactly those of the previous phase controller. For h above 1.20 the following changes increase smoothly. The turn adjustments reach full strength at 1.40 and the rear-step adjustments at 1.30.

1. Keep 28% of the dynamic response during the first two foot pivots, fading in and out between 10.34 and 23.80 s. A purely static correction can lead to a different foot placement at the next transfer.
2. During chest and shoulder support, use two nominal stance redistribution pulses and bias the longitudinal tracking target by up to −4 mm. The redistribution maps are projected onto the nominal motor targets. No contact force or ground reaction is directly applied.
3. When the robot steps around in back support, ramp the dynamic response up by 22%, use up to +4.8 mm longitudinal and −4.5 mm transverse target bias and add 0.016 rad on the right hip yaw target at 44.90–44.94 s. A −2.4 mm pulse centered at 45.24 s reduces transient back unloading during the left swing. These biases enter only through the precomputed motor gains. The actual sphere coordinates and velocities are never overwritten during integration.

These adjustments came from six previously inspected failures. The new schedule fixes the five combined cases in that group. The single-axis +0.50° case at nominal mass still fails, losing tracking at 30.36 s. Those six development cases are kept separate from the following test.

## Paired mixed-load challenge

The two controllers started from the same plant and read the same estimates. A new Latin hypercube of 24 cases uses seed 268185, mass offsets from +0.35 to +1.00 kg, tilt offsets from +0.11 to +0.19° and initial lateral offset from −3.5 to +3.5 mm. These are deliberately positive changes in both load dimensions. The nominal 12° ramp and 30 kg sphere are the center of calibration. The independent test concerns a local neighborhood of that task.

| Controller | Completed 69.50 s | Passed the screen | Also reached 6 mm on the ten sampled geometry pairs |
| --- | ---: | ---: | ---: |
| Phase controller in PHASE.md | 14 | 11 | 11 |
| Extended response | 24 | 23 | 23 |

There were 12 gains, zero losses, 11 joint passes and one shared failure. Five cases fell below the 1.20 gate. The checker verifies that their logged physical outcomes are identical. The one failed extended trajectory (zero-based case 8) completed but momentarily lost sphere support and exceeded a joint bound by 1.12 mrad. Every pass satisfies the pressure, floor, torque, retreat, terminal pose and approach checks in PHASE.md. Ten separation pairs are sampled at 20 ms during screening. This screening cannot establish the full 1,582-pair clearance criterion.

## Selected dense motor replays

Each pair has matching initial-state, initial-command and startup encoder hashes. The three extended runs passed the 2 ms geometry and force audit at all 34,750 samples. Replaying commands gave zero recorded error for positions, velocities, sphere pressure and motor torques. The first two cases were used in development. The third is the first row of the new mixed challenge.

| Key | Mass, incline, lateral offset | Previous loss of tracking | Advance | Max rollback | Minimum pair gap | Minimum robot–sphere load | Shoulder triangle matches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| load | 31.000 kg, 12.150°, −1.000 mm | 36.36 s | 3.62084 m | 17.54 mm | 6.776 mm | 14.62 N | 1,793 / 1,793 |
| edge | 30.892 kg, 12.140°, −0.688 mm | 35.44 s | 3.62088 m | 17.02 mm | 6.591 mm | 15.14 N | 1,787 / 1,787 |
| case0 | 30.869 kg, 12.175°, +1.918 mm | 36.70 s | 3.62082 m | 17.46 mm | 6.785 mm | 17.54 N | 1,790 / 1,790 |

The 31 kg example advances 455.20 mm in the two-hand approach. The sphere–floor reaction stays above 276.30 N, the sum of foot reactions stays above 72.30 N and the final speed is 1.79 mm/s. The absolute integrated rolling discrepancy is 4.52 mm. Estimated net mechanical motor work is 966 J and the sphere gains 232 J of potential energy. The torque ratio peaks at 0.7734 and actual joint positions stay at least 4.15 mrad from a bound. One or more target commands reach a limit during 20.9% of samples. The model includes compliant contacts. Maximum sphere compression on a shoulder is about 1.43 mm and at the pads about 2.03 mm in this case. A positive bearing signal is checked against the original shoulder triangles. The clearance statistic concerns nonadjacent robot parts.

## Reproduction

Install the PHASE.md prerequisites and rebuild the nominal motion, calibration and response maps as described there. Run these commands from the turn directory. No released archive of motion arrays is needed.

~~~text
python run_extended.py phase extended
python run_extended.py --group review extended
python extended_episode.py load edge case0 --paired
python score_extended.py
python score_extended.py --folder outputs
python -c "from phase_mechanics import measure,dump,OUT; dump(OUT/'extended_mechanics.json',[measure('high_'+k+'_extended') for k in ('load','edge','case0')])"
~~~

The default score uses the compact published records. The outputs version checks fresh screens. The paired episode script independently verifies full local trajectory hashes against cases/extended_episodes.json and checks for identical startup information. In the early failing controls the replay stops when the tracking threshold is violated. The reference directories retain the earlier test results without rewriting their scores.

## Streaming use

~~~python
import numpy as np
from online_load import StartupLoad
from phase_response import PhaseMap, step_targets
from extended_response import ExtendedTargets, ExtendedRuntime

sensor = StartupLoad.from_file("outputs/observer_coefficients.npz")
maps = PhaseMap.load("outputs/phase_map.npz")
policy = ExtendedTargets(step_targets(s.u), s.K, maps)
runtime = ExtendedRuntime(sensor, policy)

def command(i, qpos, state_error):
    target = runtime.command(qpos[7:36], i)
    feedback = s.feed[i] - s.K[i] @ state_error
    return np.clip(target + feedback, s.low, s.high)
~~~

Use the nominal controller and its original unadjusted s.u when constructing the policy. The shared hip command is applied once by step_targets. The measured load is held after the 32nd encoder sample. An abrupt change of incline or payload after that point would require a separate estimator.
