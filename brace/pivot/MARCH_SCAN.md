# Frozen policy with a moving two-hand start

Run **python run_entry_scan.py march30** from this directory. This adds the start with two real uphill steps to the 12°/30 kg experiment. Each test uses the same scheduled references, controller and simulated state feedback. Each begins from rest and perturbs one variable. The initial sphere position along the cross slope is about +2.282 mm before any perturbation.

| Physical quantity | Nonzero magnitudes tested in both directions | Passing nonzero offsets | Passes including nominal |
| --- | --- | --- | ---: |
| Initial sphere y, mm | 0.25, 0.5, 1, 2, 4 | −0.25, +0.25, +0.5, +1 | 5/11 |
| Sphere mass, kg | 0.05, 0.10, 0.25, 0.50, 1 | −0.25, −0.10, −0.05, +0.05 | 5/11 |
| Slope, degrees | 0.025, 0.05, 0.10, 0.25, 0.50 | −0.05, −0.025 | 3/11 |

This gives **11 successes among 31 distinct conditions**, including one shared nominal. The grid is deterministic and asymmetric in outcome. No extrapolation to success rates is justified. Four failures still reached the final tick. Three exceeded joint limits and one lost contact briefly in addition to a joint violation. Sixteen ended early after large tracking errors.

The screen checks load, support, torque, limits, external forces and unplanned impulses every 2 ms. It checks ten selected clearances every 20 ms. A pass requires at least 5 N of robot–sphere normal load, 20 N combined foot support, no observed overlap in the ten selected pairs, 0.35 s of simultaneous hand support above 5 N each, 75 mm initial uphill progress, 3 m total, feet above 170° absolute heading, torso near 180°, and final speed at most 5 mm/s. The ten-pair screen does not repeat the 1,582-pair audit, original-mesh validation or independent replay used for the nominal trajectory.

The full table is in **cases/march30_entry_scan.json**. The reproduction command writes the new table to **outputs/march30_entry_scan.json**.
