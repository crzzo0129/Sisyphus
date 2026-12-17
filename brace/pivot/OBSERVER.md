# Estimating an unknown load during the first 640 ms

## Scope

The base controller still tracks the entire simulated state at 50 Hz. The additional estimator sees only 29 joint angles sampled after each of the first 32 control intervals. It never reads the true ball mass, gravity vector, initial transverse ball offset, contact force or foot load inside an evaluation episode. The 24 calibration episodes and nominal force linearization are offline steps.

A heavier ball and a steeper ramp can require very similar uphill forces. The ramp also changes gravity on every robot link. An initial lateral displacement produces an asymmetric load across the palms. We fit these three responses together and keep the lateral estimate out of the uphill-load gain.

## Reproduction

Install the rolling30guard case and use the same assets. Run these commands from the turn directory.

~~~text
python run_rolling.py rolling30guard
python run_observed.py identify
python runtime_check.py
python load_episode.py
python run_observed.py fixed adaptive
python run_observed.py fixed-mixed adaptive-mixed noise
python run_observed.py fixed-stress adaptive-stress
python score_observed.py --folder outputs
~~~

The first command creates the nominal contact trace. The second computes the separate encoder-response regression and the force-to-target maps. It saves observer_coefficients.npz and response40.npz in the outputs directory. The third tests a NumPy-only runtime implementation. The fourth audits a single extra-mass comparison. The remaining commands reproduce and score the paired screens. Each full comparison starts its own floating robot and free sphere at rest. No diagnostic branch state is used. Running python score_observed.py alone checks the bundled JSON results without running physics.

## Results and limits

With 0.25 kg added to the sphere, the unchanged tracker loses the motion at 37.64 s. The augmented controller estimates 0.24949 kg and completes all 69.50 s, gaining 455.67 mm during the opening and 3.62138 m overall. Peak rollback is 17.84 mm. Both runs start from the same saved pose and give identical motor commands through 640 ms. Replay of the saved commands reproduces the states and forces exactly on the reference build. The successful run has a minimum sphere–floor load of 272.84 N and a robot–sphere load of at least 23.90 N. An audit of 1,582 self-distance pairs every 2 ms gives a minimum gap of 6.249 mm. All 1,810 positively loaded shoulder samples have contact on the original triangles. The file cases/extra_mass_summary.json includes hashes of both trajectories.

The 31-condition development grid covers the nominal case plus ten values per axis. The fixed tracker passes 20. The correction passes 26, rescuing seven and losing one. At −1 mm lateral displacement the correction produces a small joint limit violation. At +1 kg, +0.25° and +0.50° the corrected robot loses tracking. At −0.50° the rollback exceeds the 20 mm threshold.

After choosing the gains, we drew 16 new simultaneous perturbations uniformly in ±0.48 kg, ±0.095° and ±3.5 mm with seed 20261217. The fixed tracker passes 12 and the correction passes all 16. The corrected runs have at least 267.15 N of ball–ground support and at most 18.14 mm of rollback. Several self-clearances in the screens fall below the 6 mm requirement used in the individual audit. These are small deterministic samples from one simulator. They do not establish a safety probability.

## Runtime

The controller sends joint position targets. Load the two small arrays once, then read the actual joint angles at the start of each 20 ms control interval.

~~~python
import numpy as np
from online_load import StartupLoad

observer = StartupLoad.from_file("outputs/observer_coefficients.npz")
with np.load("outputs/response40.npz") as f:
    force, balance = f["force"], f["balance"]

def motor_targets(s, i, qpos, state_error):
    delta = observer.compensation(qpos[7:36], i, force, balance)
    corrected = s.u[i] + delta
    feedback = s.feed[i] - s.K[i] @ state_error
    return np.clip(corrected + feedback, s.low, s.high)
~~~

The nominal controller must use the rolling30guard reference including its shoulder target correction. The integer index i starts at zero. The estimator resets once at that index and reads the angles at i = 1 through 32. All increments are zero during the observation window. At i = 32 the estimate is available in observer.estimate, in kg, degrees and mm. The estimate is held fixed through the episode. No change to the reference state or robot geometry is required.

## Identification test

The estimator uses ridge regression on the 928 deviations from a nominal encoder trace, scaled to milliradians. Its regularization is 0.1. The calibration set contains 24 known disturbances. The diagnostic set has 23 single-axis or nominal conditions and 30 separate mixtures. With exact simulated angles, the mean absolute errors on those 53 conditions are 0.0145 kg, 0.00363° and 0.0111 mm. The respective maxima are 0.0652 kg, 0.0211° and 0.0945 mm. These are simulation diagnostics on one robot, one reference and one contact model.

The sensitivity to fixed encoder errors is much larger. A per-joint, independent random bias with a standard deviation of 1 mrad held through the window gives predicted output standard deviations of 1.26 kg, 0.324° and 1.09 mm for the linear map. Bias, velocity noise and a changed contact model could all matter in hardware.

A separate regression subtracts each joint's temporal mean before fitting. Its weights sum to zero over the 32 samples for each joint. A 0.5 mrad constant bias test gives mean errors of 0.487 kg, 0.126° and 0.493 mm with the original coefficients, reduced to 0.0267 kg, 0.00582° and 0.0273 mm by the centered fit. For independent 0.1 mrad sample noise the centered fit is worse. Mass error increases from 0.0308 to 0.0604 kg. The centered fit is a sensitivity study, excluded from the paired motion tests.

The noise screen adds independent 0.1 mrad Gaussian errors to the observer inputs alone. Its random seed is 345 plus the condition index. The base tracker still receives exact simulated states. Fifteen of the sixteen mixed cases pass. One violates a joint limit. The wider stress screen uses another 32 simultaneous perturbations within ±0.85 kg, ±0.185° and ±3.5 mm from seed 192701.

On the wider screen the unchanged tracker completes 20 trajectories and passes 12. With compensation it completes 26 trajectories and passes 19. There are eight gains and one regression. This larger range reveals remaining failures, especially during the load transfer and first backward steps. Thirteen corrected runs violate joint limits. Six of those terminate early. Only nine of the 19 passes also maintain at least 6 mm on the ten sampled self-distance pairs. A strict all-pair audit is required before treating any of these as an individually certified motion.

## Compensation

The offline calculation replays the nominal trace. It projects the measured robot–sphere wrench and the robot gravity derivative through the corresponding Jacobians. The two supporting foot wrenches close the floating-base demand with a weighted least-squares solve. Dividing the remaining motor torques by their position gains produces target increments. A second map uses equal and opposite foot force changes with cancelling moments during the chest transfer. Both maps are applied exclusively through joint targets.

The effective load is the estimated mass difference plus 4.7 times the estimated slope difference in degrees. The main gain is 1.0 for positive load and 0.67 otherwise. For positive load the force redistribution is scaled by 8 and 10 N per equivalent kg along its two basis directions and by a squared-cosine window at 30.90 ± 1.47 s. The 4.7 factor and these gains are tuned engineering choices. The single-axis grid was used during design.

## Acceptance

Each 2 ms step checks the sphere–floor normal load and gap, original shoulder triangle surfaces under positive load, robot–sphere pressure, foot support, joint bounds, torque limits, unplanned contact and applied external loads. Ten named pairs are checked for self-intersection at 20 ms intervals. The nominal reports separately cover 1,582 pairs at every integration step.

A pass also requires at least 400 mm in the opening and both palms over 5 N in at least 99% of opening samples, at least 3.5 m net progress, peak-to-trough decline below 20 mm, both feet turned at least 170°, torso within 6° of a half-turn and final sphere speed at most 5 mm/s. A completed trajectory that exceeded a joint limit is counted as a failure.
