# Sensitivity of the full 12° and 30 kg uphill sequence

With the same assets and dependencies as for `walk30`, run

```text
python run_ascent_scan.py walk30
```

The script writes `outputs/walk30_ascent_scan.json`. This release includes the reference observations under `cases/`. It uses the same offsets and fixed-feedback protocol as the transfer-only tests in `TRANSFER_SCAN.md`. All trials start from rest in the same model with the same controller. In the full rollout the 27.40 s support transfer continues directly into the back-supported pivot, uphill walk and braking.

A full pass requires the complete 53.28 s rollout, 3 m or more of uphill displacement, both feet within 10° of facing downhill and final ball speed at or below 5 mm/s. The transfer-only displacement and intermediate speed gates do not apply here. The full run retains the same force, support, joint limit and contact gates at 2 ms and five selected geometry checks at 20 ms. The dense nominal mesh audit was performed separately.

| Perturbed parameter | Nominal | Passes including nominal | Passing nonzero offsets |
| --- | ---: | ---: | --- |
| Initial cross-slope position | −6 mm | 7/11 | ±0.25, ±0.5, +1 and +2 mm |
| Sphere mass | 30 kg | 7/11 | ±0.05, ±0.1, −0.25 and −0.5 kg |
| Incline | 12° | 6/11 | ±0.025, ±0.05 and −0.1° |

Of 30 nonzero perturbations, 17 pass. Counting the nominal state once gives 18/31 distinct conditions. Among the 17 successful perturbations, net progress ranges from 3.16655 to 3.16746 m, terminal speed from 1.26 to 1.30 mm/s and peak normal load from 121.63 to 165.01 N. The smallest joint margin is only 0.00035 rad.

The two tests disagree at five of the 30 altered settings. At −0.5 mm initial y and +0.05° slope the sphere misses the intermediate speed criterion yet the full run completes. At −1 kg and at −0.25° and −0.5° the shorter transfer passes but the full sequence violates a joint limit. Across all 13 failed full runs the limit check fails, sometimes after tracking has already broken down. This co-occurrence cannot identify the initiating failure. These deterministic one-factor tests do not establish simultaneous tolerance to multiple perturbations.
