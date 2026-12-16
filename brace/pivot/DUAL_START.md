# Two-hand hold, release and loaded turn

From this directory run

```text
python run_dual_entry.py dualstart
```

This case adds a two-palm hold and right-hand release ahead of the `walk30` trajectory at 12° with a 30 kg ball. Both hands start in contact. The left palm is close to the ball's centerline, with the right palm farther to the right. The right arm withdraws while the left hand remains loaded. The first 5.46 s use a standing stance. Neither foot takes a forward step before the release.

The controller uses the full simulated state and a scheduled sequence of references. A fixed 0.8 mm downslope translation of the subsequent reference compensates for the small displacement during release. The program never translates the simulated robot or sphere during the episode. The original feet, contact parameters, 29 joint servos and headless model retain the same configuration for the whole trial.

## Results from a single 58.74 s run

| Measure | Observed |
| --- | ---: |
| Time both hands exceed 5 N each | 1.674 s |
| Smallest left palm load during release | 38.19 N |
| Left palm samples with all nine cells above 0.25 N during release | 2,730 / 2,730 |
| Net ball displacement during the initial hold and release | −0.745 mm uphill, −0.014 mm across |
| Largest backward excursion during release | 0.946 mm |
| Palm–chest, chest–shoulder and shoulder–back overlaps above 5 N | 638, 212 and 416 ms |
| Full net uphill travel | 3.16609 m |
| Cross-slope drift | −40.12 mm |
| Final ball speed | 1.28 mm/s |
| Total robot–sphere normal force, min to max | 23.93 to 122.57 N |
| Minimum joint margin | 0.00685 rad |
| Peak modeled torque fraction | 0.748 |
| At least one command at its limit | 10.42% of samples |
| Minimum screened self-clearance | 6.234 mm |

Each trajectory begins at rest and advances in MuJoCo at 2 ms. The target commands update every 20 ms. An independent replay reproduces the original position, velocity and force samples, and all four trajectory digests agree. The nominal geometry scan covers 1,582 nonadjacent pairs per sample. The original triangle surfaces intersect the sphere at every one of the 1,844 loaded shoulder-link samples. These checks do not establish a continuous contact area, surface pressure on hardware or tolerance to perturbations during the initial release.
