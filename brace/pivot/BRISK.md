# Less waiting during the loaded turn

Run **python run_long.py brisk30** after installing the long-turn case. This execution keeps the same 12° slope, 30 kg ball and robot model. It drops stationary reference ticks and adjusts right-arm targets near the shoulder exchange. The simulator still takes a physical step every 2 ms. No recorded frames are removed from the rendered motion.

| Measure | Original long30 | brisk30 |
| --- | ---: | ---: |
| Total elapsed time | 69.50 s | 62.56 s |
| First continuous back load above 5 N | 38.774 s | 33.902 s |
| Opening during eight steps | 455.67 mm | 455.78 mm |
| Net progress | 3.62145 m | 3.62148 m |
| Largest decline from an earlier maximum | 17.122 mm | 17.965 mm |
| Final ball speed | 1.275 mm/s | 1.283 mm/s |
| Minimum robot–sphere normal force | 24.41 N | 20.81 N |
| Minimum screened self-clearance | 6.222 mm | 6.178 mm |

In the shorter case both hands remain above 5 N throughout the 10.40 s opening and until 11.84 s. The right palm finally unloads at 12.00 s. The left palm continues until 25.96 s. Chest contact first exceeds 5 N at 24.92 s, shoulder contact at 31.066 s and back contact at 33.902 s. The back stays loaded through the stop. The overlapping hand–chest, chest–shoulder and shoulder–back windows total 640, 206 and 418 ms respectively.

The 31,280-step run passes the full nominal geometric and replay tests. Its four trajectory digests agree after independent reconstruction. The shoulder triangle surfaces reach the sphere in all 1,879 loaded samples. Peak torque is 74.75% of the modeled limit. The joint-angle margin is 0.00728 rad. The 31-condition scan for long30 applies only to the original schedule.
