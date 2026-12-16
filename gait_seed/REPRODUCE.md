# Fixed-gravity 12°–15° ramp demo

## Run the reference case

Use a Python environment with the packages in `gait_seed/requirements.txt`. The recorded run used Python 3.12.1 on a Windows CPU. No accelerator, training checkpoint, pretrained walking policy or downloaded trajectory is needed.

Set `SISYPHUS_ASSETS` to a local directory containing the following files from the original G1 asset tree.

- `playground_g1/xmls/g1_mjx_feetonly.xml`
- `unitree_g1/assets/` with the corresponding STL files

The default is `../../Sisyphus/assets` relative to this directory. Launch from the repository root.

```powershell
python -m pip install -r gait_seed/requirements.txt
python -m gait_seed ramp_run1
```

The direct equivalent inside this folder is `python demo.py ramp_run1`. A complete run writes the full control log, scene XML, contact diagnostics, an independent continuous replay and a 50 Hz imitation dataset to `gait_seed/outputs/`. Existing traces are protected from replacement. Use `python -m gait_seed ramp_run1 --replay-only` to audit an existing log or `python -m gait_seed ramp_run2 --compare ramp_run1` to repeat and compare the full position history. Exact numeric identity is sensitive to software versions and floating-point backend.

For the original standalone imports put the `gait_seed` folder on `PYTHONPATH` before importing. For instance, inside `gait_seed` a program can use

```python
from demo import recipe
from ramp import Runner
from terrain import Grade, Surface, make_ramp

plan, grade = recipe()
sim = Runner(plan, grade)
data = sim.run()
meta = sim.save("local_demo", data)
```

For a saved trace, `from ramp_review import model_for` followed by `m, scene, surface, meta = model_for("local_demo")` reconstructs the full collision model. The primary setup uses `Grade(kind="planes", chords=16)`. The earlier `boxes` terrain remains available for reproducing a failure at internal geometry boundaries. Under compression its vertical side faces can exert horizontal impulses against a sole.

## Physical scope

Both robot and boulder have free roots. Starting from one IK pose with light contact preload and zero velocity, only 29 servo position commands are updated at 500 Hz. Simulation timestep is 2 ms. The lower incline fixes the coordinate axes, with +x uphill, +z normal and gravity `[-9.81 sin(12°), 0, -9.81 cos(12°)]` throughout. A local tangent frame is used only inside the controller. Neither gravity nor root state is rewritten in the physical simulator. Full state, boulder location, the known surface and nominal physical parameters are available to the controller. The periodic ordering of hands and feet is scheduled.

The sphere has radius 0.72 m, mass 30 kg and inertia 0.4mR². Foot, palm and boulder-ground sliding coefficients are 0.85, 0.28 and 0.80 respectively. Ground rolling resistance length is 15 mm. Sole geometry is inherited from the supplied XML. The normal pressure model uses nine independently contacting box facets per palm. Their envelope is about 110 by 85 mm. These are discrete contact elements and do not yield a continuous pressure field in pascals.

The lower plane changes grade at arc coordinate 2.15 m. The 3.2 m transition uses the angle function `12° + 3° (3u² − 2u³)` with normalized arc coordinate u. The physical surface is the upper envelope of two planar ends and 16 chord planes. Convexity of the grade profile allows the planes to extend through the interior, eliminating the side faces of finite boxes. The visible tiles have finite extents. Adjacent planes may both carry compressive load near a seam. The largest vertical difference from the smooth profile is 0.123 mm or less.

## Confirmed trajectory

The saved run was named `ramp_g_01`. The same case generated independently with `demo.py` had an identical SHA-256 hash over its float64 qpos array.

```text
8a239d3367782d544b1a6d251570bba5e68a11be9ea3070cc9558bc069e52eef
```

| Metric | Value |
| --- | ---: |
| Realized duration | 35.73 s |
| Travel of center along its offset curve | 7.06617 m |
| Vertical rise of center | 1.71051 m |
| Time to 6 m | 27.210 s |
| Largest absolute lateral deviation of sphere | 26.58 mm |
| Largest backward displacement along initial x | 0.753 mm |
| Maximum absolute x speed in final 0.5 s | 1.48 mm/s |
| Greater of the two palm normal loads, minimum over time | 13.88 N |
| Peak single-palm normal load | 114.64 N |
| Minimum combined sole normal load | 151.9 N |
| Minimum boulder-ground normal load | 253.62 N |
| Minimum joint position limit margin | 0.04753 rad |
| Peak actuator torque as fraction of cap | 0.94 |

In the moving window from 1.06 to 32.42 s, 83 changes of dominant uphill hand load occurred. All 83 had a transition interval with each palm above 10 N. A palm qualifies as supporting load over an area when at least three elements each carry 10% or more of its load and the smaller RMS footprint radius is at least 6 mm. Such contacts accounted for 99.769% of the total palm normal impulse. Force-weighted slip was 28.77 mm/s at the hands and 11.20 mm/s at the soles. The nominal palm recovery interval accounted for 4.69% of measured normal impulse. The boulder continued slowly forward by 4.58 mm during the last 2.5 s. This trial does not demonstrate perfect sticking, indefinite static balance, operation from proprioception alone or hardware transfer.

## Verification files

Each basename continues with the following suffixes.

| Suffix | Contents |
| --- | --- |
| `.json`, `.npz` | Full scene, plan and gains, physical states and commands |
| `_scene.xml` | Compiled-input XML with paths to the current asset tree |
| `_audit.json`, `_contact.npz` | Per-step contact recomputation, pressure footprints, energy, rates and rolling |
| `_replay.json`, `_replay.npz` | Sequential integration using the recorded commands from the initial state only, plus per-plane normal loads |
| `_seams.json` | Consistency of every ground-contact normal with its local support face |
| `_clearance.json` | Convex collision geometry separation for non-adjacent moving regions |
| `_traction.json` | Pressure-weighted slip and movement of the sole site through loaded stance intervals |
| `_windows.json` | Walking and stop metrics separated from the full run |
| `_reference_50hz.json`, `_reference_50hz.npz` | Recorded states, local tangent frame coordinates, gait phase, contact loads, command means and the underlying 500 Hz command blocks |

The 50 Hz data contain 1,786 complete 20 ms windows. The last five physical steps are excluded from that export only. Replacing the online controller by downsampled averages has not been validated. The source trajectory is always retained at 500 Hz.

The reference case passed 17,865 sequential steps without any root-state reset and with zero maximum qpos and qvel difference on the test machine. All 18 physical surfaces were loaded by both robot and sphere. Every one of 132,927 ground contacts had a consistent surface normal. Both external force arrays stayed zero.

A separate free-rolling seam probe is available with `python terrain_probe.py --kind planes --tag probe_run1 --chords 10 16 24` from this folder. Equivalent closed-loop runs using 10, 16 and 24 transition chords reached 7.06617, 7.06617 and 7.06613 m respectively. These three cases test geometric sensitivity only.
