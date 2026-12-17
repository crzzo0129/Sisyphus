# Keeping the sphere on the ramp

## What the test separates

The original long30 controller always loaded the sphere through the hands, torso, shoulder or back. That criterion alone missed a different contact. When the original sphere–floor pair was replayed, its normal force fell below 10 N in 994 of 34,750 integration intervals. The largest positive gap was 6.001 μm. Of those intervals, 939 occurred after 47.96 s in the rear-facing walking segment. The trajectory was sensitive to the rolling-contact solver.

The new check measures the summed normal force of the explicit sphere–floor pair for each integration step. It treats a missing contact as zero force and separately evaluates the signed bottom gap at all states, including the final one. It requires at least 10 N on every interval and no positive bottom gap above a numerical tolerance of 10⁻¹² m. The robot–sphere pressure check remains separate. The files ending in _ground.npz contain the contact-frame wrench, signed gap, slope-frame bottom velocity and integration interval.

## Recommended run

Run **python run_rolling.py rolling30guard** from the same directory as run_long.py. It uses a 40 μm impedance transition width. The single controller change adds 0.09 rad times a squared-cosine window to the right shoulder roll target. The window is centered at 38.30 s and falls to zero at ±0.29 s. This avoids the second shoulder-yaw contact while the shoulder-roll shell carries the load. No force is imposed on either body.

At 2 ms the sphere advances 455.767 mm during eight opening steps and 3.621387 m overall. Its largest decline is 17.743 mm and final speed is 1.224 mm/s. The ground normal force is 270.70–319.54 N. The minimum robot–sphere normal force is 24.57 N. The minimum ground support under the robot is 82.35 N. Maximum joint torque reaches 74.83% of the modeled limit, with a minimum joint-angle margin of 0.00417 rad.

The independent replay compares all 34,750 integration steps. Each original shoulder surface reaches the sphere whenever its convex hull bears positive normal load. The 1,818 loaded link samples span 0.017–1.423 mm of geometric overlap under the compliant solver. The smallest separation among the 1,582 screened robot geometry pairs is 6.244 mm. The overlap is finite. These tests establish contact consistency in the simulated model and cannot establish hardware safety or shoulder material properties.

## Integration-interval check

Run **python run_rolling.py rolling30guard rolling30guardhalf rolling30guardfine** to regenerate these three full physical trajectories. Each starts from exactly the same resting pose. The 50 Hz commands are computed from the live state in each rollout. The feedback gains, trajectory references, shoulder correction and ground model are shared.

| Integration interval | Physics steps | Opening | Net ascent | Maximum decline | Minimum ground force | Minimum joint margin | Loaded shoulder samples with positive STL gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 ms | 34,750 | 455.767 mm | 3.621387 m | 17.743 mm | 270.70 N | 0.00417 rad | 0 / 1,818 |
| 1 ms | 69,500 | 455.725 mm | 3.621317 m | 17.664 mm | 270.71 N | 0.00134 rad | 0 / 3,625 |
| 0.5 ms | 139,000 | 455.699 mm | 3.621347 m | 17.376 mm | 270.48 N | 0.00529 rad | 0 / 7,246 |

The range in final ascent is 0.071 mm. No sphere–floor interval drops below 10 N. Every recorded state and applied command replays with zero measured error in position, velocity and robot–sphere contact pressure at its corresponding step size. The safest interpretation is numerical consistency for this one nominal task. The steps test numerical resolution and do not sample uncertain physical parameters. The narrowest shoulder overlap is 2.46 μm in the 0.5 ms run. The small joint and mesh margins call for separate uncertainty tests.

## Controlled changes

All cases start from the long30 state with a free base, free sphere, original feet, original mass properties and no head geometry. The 50 Hz full-state feedback matrices and reference states are frozen. The integration interval can change without resampling the target trajectory. The pair uses its original six-dimensional friction parameters of 0.8, 0.8, 0.005, 0.015 and 0.015. No sphere pose or velocity is prescribed. The physical changes are limited to the explicit sphere–floor pair's time constant, impedance curve and, where stated, integration interval. Only the guard cases use the shoulder target correction.

Setting only the normal time constant to 12 or 16 ms while explicitly preserving the 6 ms friction reference reduced the low-load count to 714 or 641. Both configurations still lost ground contact. Letting friction inherit those 12 or 16 ms settings caused the support exchange to fail. The 18 ms configuration changes the impedance curve from 0.94–0.99 over 700 μm to 0.94–0.98 over a shorter interval. The friction reference inherits this pair setting. The transition width sets the penetration depth over which the solver changes impedance. The simulated values do not establish material properties or pad thickness.

## Nominal comparison

Run **python run_rolling.py rolling30** to reproduce the 50 μm case at 2 ms. It retains every original controller target. Progress during the dual-palm approach is 455.739 mm and the largest peak-to-trough decline is 17.088 mm. The sphere moves 3.621391 m uphill, drifts 41.67 mm sideways and finishes at 1.220 mm/s. Ground force stays between 270.61 and 319.85 N. Bottom compression spans 8.31–65.69 μm and the integrated magnitude of bottom-point slip is 4.98 mm. Minimum robot support is 82.31 N, minimum push is 24.57 N and peak torque is 74.89% of the modeled limit.

The original triangles touch the sphere in all 1,874 loaded shoulder-link samples. One margin is just 0.224 μm. The smallest screened self-gap across 1,582 link pairs is 6.245 mm. The smallest joint-angle margin is 0.00163 rad. A nominal mesh pass this close to zero can change with the integration interval.

## Distinguishing surface contact from a convex-hull hit

The diagnostic cases keep the nominal commands unchanged. The shoulder-roll link stays loaded near 38.30 s. A second brief shoulder-yaw contact begins there. A small patch on its convex hull can reach the sphere an integration step before the original triangular surface. The measured false-positive distance at 2 ms is 20.08 μm for a 40 μm width, with 10.11 N attributed to the yaw hull. The shoulder-roll link provides real support throughout the event. The discrepancy still fails the strict all-loaded-triangles test. These diagnostic runs carry their failure flags into the JSON reports.

Run **python run_rolling.py rolling30raw rolling30rawhalf rolling30rawfine** for the 40 μm width or **python run_rolling.py rolling30rawwide rolling30rawwidehalf rolling30rawwidefine** for the 110 μm width. The cases use 2, 1 and 0.5 ms respectively. Run **python rolling_scan.py** for the neighboring solver-parameter screen. The screen records all forces, gap extrema, tracking failures and limit violations without the cost of triangle or self-clearance audits. Screening results are engineering diagnostics on the same deterministic scenario used during tuning.
