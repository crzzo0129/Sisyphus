# Accelerating the loaded turn

Run **python run_rapid.py rapid30** with the brisk30 and long30 dependencies installed. This case keeps the same G1 and 30 kg sphere on the 12° plane. It resamples the chest transfer at 1.5 times its previous reference speed and the early and late parts of the shoulder transfer at up to 1.25 times. The mid-turn exchange keeps the slower reference speed. The physical integration interval remains 2 ms and joint commands update every 20 ms.

| Measure | long30 | brisk30 | rapid30 |
| --- | ---: | ---: | ---: |
| Physical duration | 69.50 s | 62.56 s | 59.94 s |
| First continuous back load above 5 N | 38.774 s | 33.902 s | 31.846 s |
| Eight-step dual-palm approach | 455.67 mm | 455.78 mm | 455.78 mm |
| Net ascent | 3.62145 m | 3.62148 m | 3.62144 m |
| Largest decline from any preceding maximum | 17.122 mm | 17.965 mm | 18.595 mm |
| Minimum total normal load against the sphere | 24.41 N | 20.81 N | 25.52 N |
| Minimum screened self-clearance | 6.222 mm | 6.178 mm | 6.178 mm |
| Minimum distance to a joint-angle bound | 0.00625 rad | 0.00728 rad | 0.00244 rad |

Both palms exceed 5 N during all 5,200 opening samples. All nine pad elements on one hand exceed 0.25 N simultaneously in 5,190 samples on the left and 4,867 on the right. The left palm remains loaded through 25.06 s. The chest, right shoulder and back first exceed 5 N at 24.356, 29.022 and 31.846 s. The three successive load overlaps total 462, 176 and 414 ms. The back stays loaded through the stop. Final ball speed is 1.277 mm/s and cross-slope drift is −41.57 mm.

All 29,970 physics steps replay exactly from the initial state and logged joint commands. The four trajectory hashes also match after reconstruction. The 1,582-pair self-clearance screen runs every 2 ms. The original shoulder triangle surfaces reach the sphere in all 1,863 loaded link samples, including one with just 0.007 mm overlap. The smallest joint margin and this shallow shoulder contact deserve attention. Peak absolute joint torque reaches 74.75% of the model limit. At least one command clips in 10.68% of control ticks.

This result is a single deterministic nominal simulation with a scheduled full-state controller. The disturbance scan for long30 applies only to the longer reference.
