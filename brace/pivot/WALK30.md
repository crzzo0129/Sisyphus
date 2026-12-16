# Palm support, a loaded turn and uphill walking at 12° with 30 kg

Use the pinned Python environment and original G1 assets described in the parent reproduction guide. From this directory run

```text
python run_steep_turn.py walk30
```

The case contains optimized motion references, feedback weights, actuator corrections and a reference trace digest. The program reconstructs the closed-loop inputs and starts MuJoCo from rest. Its output includes a full trajectory, measured contact loads, a replay check, nonadjacent geometry distances and a mesh check of the loaded shoulder. The simulation uses a floating 29-actuator G1 and a free sphere of radius 0.72 m. The head geometry has been removed. The torso retains its original lumped inertia. Both feet are original, the palms use nine discrete cells each, and the same chest and back pads and shoulder hulls stay active for the full run.

## One continuous 53.28 s run

| Time in seconds | Contact and footwork |
| --- | --- |
| 0 to 9.84 | Starting from rest, the left palm braces the sphere as the left and then right foot lift about 38 and 37 mm and rotate toward 62° and 66°. |
| 9.84 to 16.10 | Load transfers to the chest. Both the left palm and chest carry over 5 N for 656 ms. |
| 16.10 to 27.40 | The original right shoulder receives the load before the back pad. The respective dual-load intervals are 246 and 368 ms. |
| 27.40 to 31.74 | With the back loaded, the right and left foot lift about 34 and 40 mm and turn toward 151° and 179°. |
| 31.74 to 53.28 | Forty-one additional lifts drive the sphere uphill before the robot settles. Final foot headings are 180.17° and 179.77°. |

There is no joint or ball reset between phases. The closed-loop controller reads the full simulated state and sends 29 actuator position targets at 50 Hz. The ball has no motor or prescribed velocity. Neither body receives applied external support. This is a designed sequence with precomputed timing and local feedback. The reference relies on the nominal environment.

## Nominal measurements

| Measure | Value |
| --- | ---: |
| Sphere displacement in the slope frame over the full run | +3.16685 m uphill, −40.12 mm across |
| Uphill displacement after 27.40 s | +3.17688 m |
| Largest backward excursion after 27.40 s | 6.31 mm |
| Final ball speed | 1.28 mm/s |
| Ball position span in the last 0.5 s, uphill and across | 0.064 and 0.514 mm |
| Robot–sphere normal force, minimum / mean / maximum | 24.90 / 64.63 / 122.64 N |
| Back pad force after 27.40 s, minimum / mean / maximum | 25.20 / 68.27 / 122.64 N |
| Minimum combined foot load after 27.40 s | 64.29 N |
| Minimum modeled joint margin | 0.00782 rad |
| Peak torque as a fraction of the modeled limit | 0.727 |
| Fraction of samples with at least one target at its limit | 11.45% |
| Minimum clearance across 1,582 screened nonadjacent pairs | 6.172 mm |
| Largest loaded sole-center displacement in a stance interval, left / right | 4.52 / 7.34 mm |

The 22 left and 23 right lifts each require at least 20 ms with under 1 N load and over 4 mm sole-center height. Stance drift uses uninterrupted intervals of 20 N or more. In the back-supported segment, for samples above 60 N per foot, heel and forefoot each carry over 8% of their foot load in 96.25% of left and 98.28% of right samples. Median loaded knee flexions are 66.9° and 64.5°. The ratio of integrated uphill rolling displacement to translation is 0.99982. The 95th percentile of tangential contact-point speed at the sphere bottom is 1.08 mm/s when the uphill speed magnitude exceeds 0.03 m/s.

Replaying all 26,640 physics steps at 2 ms each with the recorded commands reproduces sampled positions, velocities and forces. At all 1,840 loaded shoulder-link samples the sphere also intersects the original triangle surface of the corresponding link. The clearance and load checks are simulation diagnostics. They establish neither allowable hardware pressure nor sustained equilibrium beyond the finite stopping window. Separate perturbation tests of the shorter transfer cannot certify the full ascent.
