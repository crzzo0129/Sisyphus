# Full turn and uphill exit at 14° with 25 kg

Use the same G1 asset directory and Python environment as for the short approach. From this directory run

```text
python run_approach.py hill14
```

The initial 27.58 s duplicate the physical trajectory of `approach14`. The full case starts from rest with left palm contact. The left and right feet change heading in the air under that load. The chest, the original right shoulder and the back guard take the load in succession. The robot then lifts each foot again while keeping the back in contact. The right and left foot reach 33.0 and 40.6 mm of clearance at the sole center. Forty-one subsequent lifts produce the main uphill travel and braking. All 53.46 s use one floating G1, one free sphere of radius 0.72 m, the original feet and the same contact model. Each 20 ms control interval updates 29 joint targets. There are no applied support forces or state corrections.

## Nominal diagnostics

| Measure | Observed |
| --- | ---: |
| Entire run, net uphill travel and cross-slope travel | +3.16963 m and −68.18 mm |
| Uphill travel after 27.58 s | +3.18920 m |
| Largest backward excursion after 27.58 s | 6.13 mm |
| Final sphere speed | 1.63 mm/s |
| Total robot–sphere normal force, min / mean / max | 17.25 / 62.04 / 124.33 N |
| Back load after 27.58 s, min / mean / max | 20.29 / 65.67 / 124.33 N |
| Combined foot load after 27.58 s, min / max | 104.66 / 605.02 N |
| Left and right final foot headings | 180.98° and 180.24° |
| Largest sole-center drift within a loaded stance, left and right | 5.00 and 12.83 mm |
| Peak torque as a fraction of the modeled limit | 0.776 |
| Fraction of samples with a command at its limit | 10.59% |
| Minimum joint margin | 0.000595 rad |
| Minimum separation of screened nonadjacent pairs | 6.674 mm |

During back-supported walking, when the foot carries over 60 N, heel and forefoot each carry over 8% of that foot load in 95.87% of left and 98.88% of right samples. Median loaded knee flexions are 67.6° and 65.7°. The ratio between integrated rolling displacement and translation is 0.99987. The 95th percentile of tangential speed at the bottom of the sphere is 1.29 mm/s when the uphill speed magnitude exceeds 0.03 m/s.

A separate forward replay of all 26,730 physics steps reproduced the joint and free-body states and the contact loads. Nonadjacent geometry was screened at every 2 ms step across 1,582 pairs. The original triangle surface also intersects the sphere at each of the 2,122 loaded shoulder-link samples.

## Limitation

The smallest joint margin during the back-supported pivot is about 0.034°. This is numerically positive with little practical reserve. The 14° transfer alone was highly sensitive to starting conditions in the frozen-control tests in `TRANSFER_SCAN.md`. This full-state controller demonstrates a nominal motion in the specified simulation. It supplies no evidence of safe hardware limits, independent mode selection or robust operation away from that trajectory.
