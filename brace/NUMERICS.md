# Additional simulation conditions

Use these three references with the same `reproduce.py` entry point and G1 assets as the initial examples.

```text
python reproduce.py back22precision back22hold20 chest15
```

| Case | Model | Test | Result |
| --- | --- | --- | --- |
| back22precision | Unmodified upper back shell with compliant properties, head geometry removed | 22° and 22 kg, 26 gait cycles, 3.2 s hold | 3.321 m uphill, 1.06 mm peak displacement during hold |
| back22hold20 | Same configuration, recomputed finite-horizon feedback | 22° and 22 kg, 26 gait cycles, 20 s hold | 3.323 m uphill, 1.08 mm peak displacement during hold |
| chest15 | Chest guard, curved palms and lowered hands, head geometry removed | 15° and 45 kg, 43 gait cycles, 3.2 s hold | 3.279 m uphill, 1.36 mm peak displacement during hold |

The two 22° cases apply the same 0.95 mm initial loading offset and acceleration biases as `back22preload`. They keep the MuJoCo elliptic friction impedance ratio `impratio` constant at 10 during forward execution and command replay. The model coefficients of friction, floor geometry, contact region, dwell timing and controller design model for the 3.2 s case are unchanged. The higher ratio reduces the simulated creeping of a loaded foot. It does not constrain foot pose or turn off slip. This solver setting affects the numerical result. It was not identified from hardware data.

At a 2 ms simulation step and a 20 ms control interval, the 20 s experiment retained more than 16 N of back force at every simulated step, and the short 3.2 s case retained more than 15 N. Repeating a shorter 6-cycle run with a 20 s hold and the same controller design gave poor long-term behavior at the original impedance ratio of 1. That run lost stability during the hold. The explicit parameter and paired cases are included so numerical sensitivity remains visible.

The 15° chest case retains the default impedance ratio. A lower palm placement redistributes some of the load to both arms. The mean measured normal loads over the ascent and hold are 101.7 N at the chest and 22.1 N and 21.9 N at the palms. The chest remained above 10 N for 98.9% of physics steps. Intermittent unloading lasted up to 4 ms. Active palms consist of 3 by 3 pressure samples with compliant contacts, with no inferred continuous skin area. The simulated body-to-sphere friction parameters have not been tested against a physical robot.

The hold metric is the maximum Euclidean displacement of the center of the sphere from its position at the first hold state, using every 2 ms sample. Small differences from the endpoint drift metric in each generated `*_segments.json` are expected.
