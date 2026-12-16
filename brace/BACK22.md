# Upper-back contact at 22 degrees

Run `python reproduce.py back22 back22soft back22preload` from the same directory as the other references. Each case uses a 22 kg sphere of radius 0.72 m, a 22° slope and the original G1 back shell. Head geometry is removed while the combined trunk inertia remains unchanged. No run uses state restoration during the trajectory, prescribed roll speed, external force or a welded base.

The base controller is time-varying state feedback. The added 11 scalar coefficients in `acceleration_bias` specify smooth position-target adjustments over the first 3.03 seconds. These were optimized in forward simulation to keep the ball off the upper neck mounting surface. The resulting commands are provided to the same 29 joint actuators. The trajectory and measured loads are regenerated from these compact references.

| Case | Contact model | Behavior |
| --- | --- | --- |
| back22 | Original rigid-shell contact analogue | Pressure is intermittent during rolling. This is the baseline for the comparison. |
| back22soft | More compliant material response over the same back geometry | Initial contact closes within 4 ms. Pressure then stays above 10 N through braking and the hold. |
| back22preload | An independently tuned compliant contact starting under load | The ball is initially placed 0.95 mm closer along the slope to represent liner compression. All 11,530 simulated steps show more than 10 N of normal force. |

The compliant variants change the explicit torso-to-sphere normal and friction reference parameters. No extra geometric thickness or mass is inserted. This is a sensitivity study in MuJoCo. The parameters do not represent a measured material. The rolling contact and foot-floor parameters, reference gait, 26 cycles, acceleration adjustments and feedback gains are identical. All start from a zero-velocity stance and include a 3.2 second hold under load. The hold has a finite horizon and does not demonstrate indefinite static balance.

Use the generated `*_contacts.json` to inspect all load-bearing contact coordinates in the torso frame, pressure extrema, unloading and actuator saturation. The separate `*_geometry.json` samples original STL triangles at 40 ms intervals. An unchanged posture with the head restored geometrically would collide strongly with the sphere. These examples do not demonstrate an intact-head ascent at 22°.
