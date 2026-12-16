# From a forward-facing start to back support at 14°

Run the following command from this directory, in the same Python 3.12 environment used for the angled torso turn. The original G1 assets are supplied separately.

```text
python run_approach.py
```

The 25 kg solid sphere has a radius of 0.72 m. The physical model and contact parameters match the angled-start experiment. The head geometry is removed, the torso inertia is retained, and the original foot boxes are unchanged. This experiment starts with the feet facing uphill. The G1 takes two loaded turning steps while keeping the left palm on the sphere. It then transfers support to the chest, the right shoulder, and the back. The torso turns 179.3° in total. The two feet finish facing 63.2° and 65.2° from uphill. The endpoint is a back brace in a staggered stance, before any uphill walking.

The program synthesizes a separate feedback law for each stage, using the simulated pose and velocity of both bodies. The phase schedule is fixed. It runs one unbroken forward simulation from zero velocity. Only the 29 position commands are written every 20 ms. The floating base and sphere keep their true states across stage boundaries. MuJoCo computes contact forces at each 2 ms physics step.

The arm and waist target corrections increase clearance and keep the wrist away from the sphere. The leg corrections use the Jacobians of the nominal swing and stance legs. The stance calculation converts a pair of opposing 33 N reference loads into motor position offsets through the foot Jacobians and actuator gains. Those numbers are used in controller design only. They do not apply forces to a foot or to the sphere. For the last 1.4 s the controller retains the feedback gain from a stationary support posture to prevent the final finite-horizon command from releasing the hold prematurely.

## Nominal results

| Quantity | Measured result |
| --- | --- |
| Episode length | 27.58 s, 13,790 physics steps |
| Left and right peak lifted foot height | 37.6 and 38.7 mm |
| Nine palm cells each above 0.25 N during both turning steps | 99.86% of the first 9.84 s, minimum six cells |
| Simultaneous loads over 5 N each, palm to chest, chest to shoulder, shoulder to back | 504, 186, 186 ms |
| Total normal sphere load, min / mean / max | 17.25 / 58.63 / 123.00 N |
| Net uphill and cross-slope displacement | −19.58 and −20.77 mm |
| Sphere speed at the end | 2.34 mm/s |
| Minimum combined ground reaction normal | 107.27 N |
| Peak measured actuator torque relative to limit | 77.64% |
| Smallest joint range margin | 0.00743 rad |
| Minimum nonadjacent clearance | 6.67 mm between the chest guard and left palm |

The program replays all commands and recomputes foot contacts, 1,582 nonadjacent geometric pair checks, original mesh contact support, and state digests. Position, velocity and sphere normal-force replay errors were zero in the reference environment. The original right shoulder roll and yaw surfaces touched the sphere at all 1,619 and 503 loaded samples, respectively. This check addresses contact location. It does not establish that a real shoulder housing can sustain these loads.

After the two turning steps, the left and right feet spent a cumulative 2 and 20 ms below 1 N respectively. The longest individual interval was 4 ms. The right foot drifted up to 12.6 mm during a loaded interval. At least one ankle roll position target reached the command limit in 11.4% of control intervals. Actual simulated joint positions remained within their limits. Small residual sphere motion remains after the transfer. No extra ball contacts or other collision impulses were observed in this rollout. These data describe the measured simulation, without a guarantee of robustness to contact uncertainty or a hardware claim.
