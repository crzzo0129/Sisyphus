# Fixed offsets in the startup joint measurements

## Scope

All three simulations use the motor correction in EXTENSION.md. The test adds errors to the extra startup observer alone. The underlying 50 Hz tracker continues to see the simulated full state. These checks measure robustness of the estimated load and its effect on the motion. They do not test sensor noise in the feedback controller.

For each of 29 encoder channels, one Gaussian offset with standard deviation 0.5 mrad is held over the 640 ms window. Independent Gaussian sample noise with standard deviation 0.1 mrad is added at the 32 sampling times. The original and centered observers see identical corrupted data. The clean reference uses the original observer and detects the same physical joint motion before any adjustment.

## Temporal centering

Collect the nominal-subtracted 32 samples per channel in X. Subtract each channel mean over the window before the ridge fit and project its weight column onto the same zero-mean temporal subspace. Equivalently apply the matrix (I − 11ᵀ / 32) separately to each channel. Every fixed per-channel offset now has zero dot product with the corresponding weights. This modifies the offline calibration using exactly the original 24 examples with ridge 0.1. The online computation remains one multiplication by a 928 by 3 matrix at the end of startup.

## Identification checks

On 53 diagnostic windows independent of the simulation screens, the effective load is the combined offset Δmass + 4.7 Δincline. All entries in the table are mean absolute errors.

| Observer and input | Mass, kg | Incline, degrees | Lateral offset, mm | Effective load, kg |
| --- | ---: | ---: | ---: | ---: |
| Original, clean | 0.0145 | 0.00363 | 0.0111 | 0.00783 |
| Centered, clean | 0.0267 | 0.00582 | 0.0273 | 0.00832 |
| Original, offsets and noise | 0.4845 | 0.11095 | 0.4426 | 0.21856 |
| Centered, offsets and noise | 0.0666 | 0.01567 | 0.0527 | 0.01673 |

With a constant offset alone, the maximum absolute changes in the centered estimates were below 1.2 × 10⁻¹⁴ on all three outputs. There is a tradeoff. Under white noise alone the standard-deviation gain of effective load increases from 0.124 to 0.236 kg per mrad. Centering also slightly increases the estimation error on clean inputs.

## Paired motion screens

A fresh 24-row set uses two independent 12-row Latin strata under seed 62333. The first has offsets within ±0.90 kg, ±0.19° and ±3.5 mm. The second increases both mass and incline in the same ranges as EXTENSION.md. Measurement draws use seed 32699 plus the zero-based row number. Every row records hashes of the raw and observer input windows. The checker requires the same physical startup trace in all three trajectories and identical corrupted samples for the two tested observers.

| Observer | Completed 69.50 s | Passed in the mixed stratum | Passed in the high-load stratum | Total passes | Also reached 6 mm on the ten sampled pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, clean | 24 | 12 | 11 | 23 | 20 |
| Original, offsets and noise | 20 | 8 | 8 | 16 | 13 |
| Centered, offsets and noise | 24 | 11 | 9 | 20 | 17 |

Centering recovered six previously failed noisy motions and lost two previous passes. The same 24 physical starts and noise arrays gave a mean absolute effective-load error of 0.1983 kg with the original estimator and 0.0218 kg with the centered estimator. Checking just whether the 69.50 s trajectory ended would miss the four failures under centering. Three include a joint excursion and one a shoulder mesh mismatch. The samples in this experiment use exactly the screening criteria of PHASE.md. They have no full 1,582-pair replay audit here.

## Reproduction

Run the prerequisites for EXTENSION.md first. Use the calibration archive with its examples and labels to fit the centered weights.

~~~text
python encoder_bias.py diagnostic clean original centered
python score_bias.py
python score_bias.py --folder outputs
~~~

The default score reads the public compact records. The outputs option reads a fresh simulation. For use with the streaming motor policy, fit and save once and load the saved weights in later runs.

~~~python
from online_load import StartupLoad
from extended_response import ExtendedRuntime

sensor = StartupLoad.from_file("outputs/obs40.npz", centered=True, ridge=.1)
sensor.dump("outputs/centered_weights.npz")
runtime = ExtendedRuntime(
    StartupLoad.from_file("outputs/centered_weights.npz"), policy
)
~~~

The object policy is the ExtendedTargets instance constructed in EXTENSION.md. The estimation window observes joint angles only. The estimate stays fixed until the next episode.
