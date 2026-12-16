# Load transfer at 12° and 30 kg

Use the same G1 assets and Python environment as for the angled torso turn. From the directory containing this note run

```text
python run_steep_turn.py payload30soft
python run_steep_turn.py payload30
```

The first command is the preferred nominal demonstration. Both experiments use the same headless, floating G1 model, original feet, nine palm cells per hand, chest guard, shoulder hulls and back guard. The same gravity, sphere mass, friction laws and solver settings apply throughout the two 27.40 s rollouts. The difference lies in the feedforward actuator commands during torso rotation, including the right shoulder and wrist commands. The controller also sees the full simulated state. This is a designed feedback sequence.

Starting from rest, the left hand braces the sphere alone while the left foot and then the right foot turn in the air. The chest takes over, then the original right shoulder and finally the back guard. The 9.84 s palm-supported approach, 6.26 s exchange and 11.30 s torso turn are consecutive in each physics run. The model has no change of mass or geometry at the transition. There is no direct control of either free body and no state reset.

| Measure, 2 ms physics steps | payload30soft | payload30 |
| --- | ---: | ---: |
| Total normal force, min to max | 24.90 to 117.80 N | 10.00 to 190.65 N |
| Simultaneous palm and chest load above 5 N each | 656 ms | 656 ms |
| Simultaneous chest and shoulder load above 5 N each | 246 ms | 270 ms |
| Simultaneous shoulder and back load above 5 N each | 368 ms | 422 ms |
| Minimum combined ground reaction normal | 249.72 N | 251.65 N |
| Right foot below 1 N after the two steps, cumulative | 10 ms | 12 ms |
| Final torso yaw | 182.3° | 182.2° |
| Net uphill displacement | −10.03 mm | −12.99 mm |
| Final sphere speed | 3.93 mm/s | 3.75 mm/s |
| Minimum modeled joint margin | 0.0114 rad | 0.0174 rad |
| Minimum clearance across screened nonadjacent geometry pairs | 6.17 mm | 6.17 mm |

In both trials the two lifts reach about 37.8 and 37.4 mm. The final feet point about 62° and 66° from uphill. All nine left palm samples each carry more than 0.25 N for 4,919 of the 4,920 physics samples in the approach. At the remaining sample six are loaded. This count describes compliant contact patches, with no inferred continuous skin area. The net displacement and residual velocity describe a near-stationary support transfer. The experiments stop before the first uphill back-supported step. They do not establish a complete 180° turn of the feet, an indefinite hold, or a general controller for arbitrary initial states.

An independent replay of all 13,700 physics steps with the recorded actuator commands reproduced every sampled position, velocity and sphere contact force in both cases. No external loads or extra collision impulses were detected. For the preferred case the original triangle surfaces intersect the sphere at every loaded right shoulder sample, including 1,623 roll-link and 217 yaw-link samples. This check addresses geometric support for the simulated shoulder hulls. It does not validate contact compliance or allowable pressure on the hardware. Changes to the controller, integration step or contact solver can alter the result.
