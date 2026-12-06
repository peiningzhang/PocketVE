# CrossDocked baseline generated SDFs

These are the grouped generated poses used as inputs for the CrossDocked baseline Valid3D comparison. The comparison uses the GenBench3D-published CrossDocked training-ligand reference with `minimum_pattern_values=50`.

Download [crossdocked-baseline-generated-sdfs.zip](crossdocked-baseline-generated-sdfs.zip) and extract it. Each method has a `<method>/sdfs_grouped/` directory with one `*_generated.sdf` file per available pocket. The archive contains 1,096 SDF files, with their original coordinates and records.

| Method | Pocket SDFs | SDF records |
|---|---:|---:|
| ALiDiff | 100 | 9,232 |
| AR | 97 | 9,295 |
| BindDM | 100 | 9,155 |
| DecompDiff | 99 | 7,196 |
| IPDiff | 100 | 9,010 |
| PAFlow | 100 | 8,113 |
| Pocket2Mol | 100 | 9,831 |
| PocketXMol | 100 | 10,000 |
| SeFMol | 100 | 9,829 |
| TAGMol | 100 | 9,203 |
| TargetDiff | 100 | 9,036 |

The archived AR and DecompDiff batches omit these pockets:

- AR — `ATS5_HUMAN_262_480_0_3hy9_B_rec_3hyg_099_lig_tt_min_0`
- AR — `BACE2_HUMAN_76_460_0_4bel_A_rec_2ewy_dbo_lig_tt_min_0`
- AR — `PAK4_HUMAN_291_591_ATP_0_5i0b_A_rec_5vef_m77_lig_tt_min_0`
- DecompDiff — `NPD_THEMA_1_246_0_3pdh_A_rec_4buz_ocz_lig_tt_min_0`

SDF records count the molecules present in the files before GenBench3D preprocessing.

Archive SHA-256 `aea567ec5efa8298a06271deeb6ba5752c9a9d10fdc662b69006f56121cd0774`
