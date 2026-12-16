# Eight forward steps into a loaded turn

Run **python run_long.py long30** from this directory with the same G1 assets and dependencies as the other turn cases. The output directory receives the per-step trajectory and a separate validation report.

The experiment asks whether the robot can walk uphill under a moving two-hand load, let go with one hand, turn on individually lifted feet, transfer the load across its torso, continue walking uphill with its back, and brake. A 30 kg sphere with a 0.72 m radius rolls on a 12° slope. The headless robot keeps the original lumped inertia and foot geometry. Its nine compliant cells on each palm, fixed chest and back pads, and original shoulder meshes stay in place throughout the episode.

The controller uses a schedule, full simulated state feedback, reference poses, and fixed position-target corrections. Only the 29 joint commands reach the simulated robot. The corrections anticipate the last two foot landings, the hand release and the shoulder roll. The starting velocity is zero. The plant advances every 2 ms across all controller changes. There is no repositioning, applied wrench or prescribed ball motion. The reference trimming utility retains every tick in this case.

## Nominal motion

These times refer to control phases. Actual load overlaps are reported separately in the generated output.

| Time in seconds | Motion | Net uphill gain |
| --- | --- | ---: |
| 0 to 10.76 | Eight uphill steps on both palms | +455.67 mm |
| 10.76 to 16.22 | Settle, release right hand | −0.92 mm |
| 16.22 to 26.06 | Two pivot steps under left-hand support | −7.77 mm |
| 26.06 to 32.32 | Hand to chest | −1.55 mm |
| 32.32 to 43.62 | Chest to right shoulder to back | +1.84 mm |
| 43.62 to 47.96 | Turn the feet under back load | +145.43 mm |
| 47.96 to 69.50 | Continue uphill and brake | +3,028.75 mm |

Both palms carry more than 5 N in all 5,380 opening samples. The minimum loads are 29.25 N left and 6.93 N right. All nine cells exceed 0.25 N in 5,370 samples on the left and 5,047 on the right. The right palm briefly concentrates load onto one cell. The cell counts describe a discrete contact model and cannot establish a continuous area of pressure.

The largest drop from any preceding uphill maximum is **17.122 mm** between 9.392 and 36.222 s. The largest drop within the first eight steps is 1.543 mm. The final 25.88 s under back load contribute 3.17418 m. The robot ends with the feet pointing about 180° from their starting directions.

| Measure | Result |
| --- | ---: |
| Net uphill gain | 3.62145 m |
| Cross-slope displacement | −41.57 mm |
| Final ball speed | 1.275 mm/s |
| Final half-second excursion uphill and laterally | 0.064 and 0.513 mm |
| Total robot–sphere normal force | 24.41 to 122.43 N |
| Peak modeled torque divided by its limit | 0.748 |
| Samples with any position target at its bound | 9.06% |
| Minimum joint-angle margin | 0.00625 rad |
| Nearest screened self-pair | Chest pad to left shoulder yaw link, 6.222 mm |

For the back-loaded segment, the left and right feet have appreciable heel and toe loading for 96.46% and 98.48% of their loaded samples. A loaded foot exceeds 60 N, and each half must carry over 8% of that foot's load. Median loaded knee flexion is 66.88° left and 64.56° right. Force-weighted tangential foot speeds are 1.20 and 1.00 mm/s. The integrated rolling ratio of the sphere is 0.99983.

The full replay checks 34,750 physical steps and 1,582 nonadjacent pairs per step. It matches the recorded positions, velocities and normal loads. The original shoulder triangles intersect the sphere in all 1,872 loaded shoulder-link samples. The closest margin at the loaded original shoulder surface is only a few hundredths of a millimeter. This is a deterministic simulation feasibility result. Hardware behavior, sensing limits, generalization and independent discovery of transitions remain open.
