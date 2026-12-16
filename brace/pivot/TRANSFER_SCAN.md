# Local sensitivity of the loaded turn

This test varies one physical setting at a time while keeping each initial reference, feedback schedule and collision model fixed. From the directory containing this note run

```text
python run_turn_scan.py loadedturn payload30soft approach14
```

The script writes three JSON files under `outputs/`. The corresponding reference measurements are included under `cases/`. Each case starts from rest. The left hand supports the sphere while both feet step. Contact progresses from the palm to the chest, then the right shoulder, then the back. The test ends with the feet still oblique. It measures the transfer before any uphill walking.

## Outcomes

The offsets below are relative to the initial sphere center or nominal plant, with all other factors fixed. Each one-factor sweep includes the nominal point. Across the three sweeps there are 33 evaluations and 31 distinct conditions per case. The three nominal executions agree exactly. Counting each nominal once, 19, 18 and 4 of the 30 nonzero perturbations passed for the respective cases.

| Case | Angle and mass | Initial sphere y | Initial y tests | Mass tests | Slope tests | Unique passes incl. nominal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| loadedturn | 12° 25 kg | −7.3 mm | 5/11 | 9/11 | 8/11 | 20/31 |
| payload30soft | 12° 30 kg | −6.0 mm | 6/11 | 8/11 | 7/11 | 19/31 |
| approach14 | 14° 25 kg | −2.0 mm | 2/11 | 2/11 | 3/11 | 5/31 |

| Case | Passing nonzero y offsets in mm | Passing mass offsets in kg | Passing incline offsets in degrees |
| --- | --- | --- | --- |
| loadedturn | −0.25, +0.25, +0.5, +1 | ±0.05, ±0.1, ±0.25, −0.5, −1 | ±0.025, ±0.05, −0.1, −0.25, −0.5 |
| payload30soft | −0.25, +0.25, +0.5, +1, +2 | ±0.05, ±0.1, −0.25, −0.5, −1 | ±0.025, −0.05, −0.1, −0.25, −0.5 |
| approach14 | +0.5 | +0.05 | ±0.025 |

Each row tests both signs of 0.25, 0.5, 1, 2 and 4 mm, both signs of 0.05, 0.1, 0.25, 0.5 and 1 kg, and both signs of 0.025, 0.05, 0.1, 0.25 and 0.5°. These are selected tests. The counts depend on the grid and do not estimate deployment success probabilities. The passing points are asymmetric. For approach14 a +0.25 mm offset fails while +0.5 mm passes. Interpolation would be misleading.

## Criteria and interpretation

A pass requires completing the scheduled transfer, at least 5 N total robot–sphere normal load and 20 N combined foot load at every 2 ms step, and no applied support, unintended contact impulse over 10⁻⁷ N·s, joint range violation or torque violation. Five selected self-clearances are sampled every 20 ms. Final torso yaw must be 174° through 186°, the magnitude of each wrapped foot yaw must reach 55°, both net in-plane displacement components must be within 65 mm, and final ball speed must be at most 5 mm/s. The stricter 1,582-pair and loaded shoulder triangle audits cover nominal examples separately.

Of the 30 nonzero perturbations per controller, 7, 7 and 20 respectively fell below the load threshold. Other failure criteria may overlap. For approach14 the first low-load sample fell between 22.9 and 23.2 s in 12 of those 20 trials, near the shoulder-to-back transfer. This identifies where to improve the controller. It does not isolate a causal mechanism. The three controllers have different motion references and starting states, so the differences between rows cannot be attributed to incline or mass alone.
