# Sensitivity of the eight-step turn and ascent

Run **python run_long_scan.py long30** with the nominal turn dependencies. The script rebuilds the scheduled controller once. Each test changes only one physical quantity from its 12°/30 kg setup and starts from rest. It receives the same state feedback and follows the same reference and gains.

| Perturbation | Magnitudes tried with both signs | Passing offsets excluding zero | Passes including zero |
| --- | --- | --- | ---: |
| Initial ball y, mm | 0.25, 0.5, 1, 2, 4 | All ten | 11/11 |
| Mass, kg | 0.05, 0.10, 0.25, 0.50, 1 | −0.50, −0.25, −0.10, −0.05, +0.05, +0.10 | 7/11 |
| Slope, degrees | 0.025, 0.05, 0.10, 0.25, 0.50 | −0.10, −0.05, −0.025, +0.025 | 5/11 |

There are **21 passes among 31 distinct conditions**. All three groups share the same nominal trial. The grid is deterministic and does not estimate an unconditional success probability.

Every start progressed 442–466 mm during the two-palm approach. Both hands exceeded 5 N in at least 99.92% of that interval in every test. The primary weakness appeared later. A mass increase of 0.25 kg gave 454.55 mm of opening progress, then support first fell below 5 N at 39.18 s near the shoulder–back exchange. With an extra 0.05° of slope, load first fell below 5 N at 35.584 s near the chest–shoulder exchange. Eight trials lost tracking early. Two other trials reached the last tick but exceeded joint limits.

The screen measures pressure, support, commanded torque response, joint range, unintended impulses and external loads every 2 ms. It tests ten selected clearances every 20 ms. A pass requires 5 N robot–sphere load, 20 N combined ground support, nonnegative sampled clearances, at least 400 mm of opening travel, simultaneous two-hand load for 99% of the opening, 3.5 m total travel, less than 20 mm peak-to-trough rollback, both feet turned at least 170°, torso within 6° of 180° and final speed no higher than 5 mm/s. The full geometry and independent replay checks remain separate nominal-case tests.

The reference grid is **cases/long30_long_scan.json**. New measurements go to **outputs/long30_long_scan.json**.
