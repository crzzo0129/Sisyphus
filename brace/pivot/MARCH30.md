# A moving start for the 12° loaded turn

Run the following command from this directory with the same dependencies and G1 assets as the other turn cases.

~~~
python run_dual_entry.py march30
~~~

The initial stance uses two palms against the sphere. Two short uphill steps precede the right-hand release. The remaining phases follow the hand, chest, right shoulder and back sequence of the **walk30** case. The headless model, original feet, nine contact cells per palm and contact coefficients are fixed. The feedback controller sees the full simulated state. It uses scheduled references, fixed joint-target corrections and translations of subsequent references. Only 29 bounded joint commands reach the free plant. The whole episode starts at rest and advances in 2 ms steps without repositioning the robot or ball.

## One nominal 30 kg run

| Interval | Motion | Net uphill progress |
| --- | --- | ---: |
| 0 to 5.28 s | Left and right forward steps | +90.77 mm |
| 5.28 to 10.74 s | Settle and withdraw right hand | −7.43 mm |
| 10.74 to 20.58 s | Two pivot steps on left palm support | −10.51 mm |
| 20.58 to 26.84 s | Chest exchange | −1.64 mm |
| 26.84 to 38.14 s | Right shoulder to back | −1.76 mm |
| 38.14 to 42.48 s | Rear pivot steps under load | +138.60 mm |
| 42.48 to 64.02 s | Push uphill with the back and brake | +3,038.62 mm |

The opening steps lift the feet about 31 and 29 mm. Both palms exceed 5 N simultaneously for 87.16% of that interval. The left palm stays above 35.5 N and activates all nine cells above 0.25 N in 2,551 of 2,640 samples. The right palm activates all nine in 1,864 samples and intermittently unloads. The left shoulder pitch actuator reaches its modeled 25 N·m limit for 60 ms. The approach has a maximum decline of 8.88 mm from its running peak. The **largest decline anywhere in the episode is 44.91 mm**, including the turn. Phase totals alone conceal that motion.

| Full-episode check | Observed |
| --- | ---: |
| Net uphill and lateral displacement | +3.24667 m and −40.66 mm |
| Final speed | 1.277 mm/s |
| Robot–sphere normal load | 24.19 to 124.87 N |
| Minimum combined foot support | 146.49 N |
| Palm–chest, chest–shoulder and shoulder–back overlap above 5 N each | 644, 212 and 360 ms |
| Minimum joint margin | 0.00772 rad |
| Samples with any position target at its limit | 10.22% |
| Closest screened pair | Chest pad to left shoulder yaw link, 6.024 mm |
| Final absolute foot headings | 180.2° and 179.8° |

A separate replay matches position, velocity and contact-force samples exactly. The four trajectory digests also match a fresh execution of the public case on the reference setup. The nominal scan checks 1,582 nonadjacent pairs at each of 32,010 physics steps. The original shoulder triangles reach the sphere in all 1,825 loaded shoulder-link samples. Contact cells approximate load distribution. The results do not establish a continuous pressure field, a robust controller or hardware performance.
