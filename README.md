# PocketVE

**PocketVE: Stable and Property-Guided Structure-Based Drug Design with Variance-Exploding Diffusion**

Peining Zhang and Jinbo Bi · NeurIPS 2026

[Paper](https://arxiv.org/abs/2609.08101) · [Pretrained weights](samples/model_artifacts/training_cfg_muon_release/checkpoints/last.pt) · [Reproduction guide](REPRODUCIBILITY.md)

PocketVE generates 3D ligands conditioned on a protein pocket. It combines variance-exploding coordinate diffusion, property guidance at sampling time, and adaptive protein-pocket perturbation during training.

## Environment Setup

From the repository root, create the Linux environment based on the TAGMol dependency stack. It uses Python 3.8, PyTorch 1.13.1, CUDA 11.6, and PyG 2.2.0.

```bash
conda env create -f environment.yml
conda activate pocketve
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
```

## Data and Checkpoints

The [benchmark data setup](REPRODUCIBILITY.md#data-setup) links to the public CrossDocked2020 pocket10 LMDB, matching split, and reference structures. The [training data requirements](REPRODUCIBILITY.md#training) list the separately prepared data with property labels.

[`last.pt`](samples/model_artifacts/training_cfg_muon_release/checkpoints/last.pt) is the model checkpoint used for the main paper results. Use it with the accompanying [sampling configuration](samples/model_artifacts/training_cfg_muon_release/sampling.yml).

SHA-256 `8b3213357eceef849e0b2e730a14f7651ddafdaf579d1ca5df8a4da278b1ddd7`

## Training

After preparing the data, train from scratch with the [Muon training config](code/configs/training_cfg_muon.yml) and the included [condition-bin specification](samples/model_artifacts/training_cfg_muon_release/condition_bins.yml).

```bash
python code/scripts/train_diffusion.py code/configs/training_cfg_muon.yml --no_wandb
```

Logs and checkpoints are saved under `logs_diffusion/` by default. See the [training notes](REPRODUCIBILITY.md#training) for using a different split.

## Sampling

### `quick_evaluate.py`

[`quick_evaluate.py`](code/scripts/quick_evaluate.py) samples ligands and evaluates the generated molecules by default. Each sampled pocket has a `result_*.pt` file under `tmp_eval/quick_eval_*/`.

- Use `--sample_only` to write the sampling outputs and stop before evaluation. Pass the output directory to [the standalone evaluator](#evaluate-existing-sampling-outputs) later.
- Use `--export_grouped_sdf` to run evaluation and write one SDF per pocket under `sdfs_grouped/`. Use `--docking_mode none` to skip docking.
- For `--pocket_pdb` input, use the sampling or SDF export workflow. Benchmark docking and GenBench3D use the CrossDocked2020 reference structures.

### Sample one pocket

From the repository root, set `--pocket_pdb` to a PDB cropped to the binding pocket. This example samples ten ligands and exports the reconstructed molecules without requiring a benchmark dataset. Use `--device cpu` for a CPU run.

```bash
model_dir=samples/model_artifacts/training_cfg_muon_release

python code/scripts/quick_evaluate.py \
  --config "$model_dir/sampling.yml" \
  --checkpoint "$model_dir/checkpoints/last.pt" \
  --pocket_pdb /path/to/pocket.pdb \
  --num_proteins 1 \
  --num_ligands_per_protein 10 \
  --num_steps 100 \
  --time_scheduler gen_arcsin \
  --cfg_scale 5.0 \
  --docking_mode none \
  --export_grouped_sdf
```

The run writes sampling results under `tmp_eval/quick_eval_*/` and reconstructed molecules under its `sdfs_grouped/` subdirectory. See the [included sample outputs](samples/quick_evaluate_release/sdfs_grouped) for examples.

### Sample the CrossDocked2020 test set

After [data setup](REPRODUCIBILITY.md#data-setup), pass `--config data/sampling_benchmark.yml` and omit `--pocket_pdb` to sample from the test split. Use `--start_protein_idx` and `--num_proteins` to select a range of pockets.

## Evaluation

### Run the main benchmark

The [main benchmark command](REPRODUCIBILITY.md#main-benchmark) uses `quick_evaluate.py` to sample 100 ligands per pocket across all 100 test pockets at CFG scale 5, run Vina docking, and export grouped SDFs.

### Evaluate existing sampling outputs

Use [`evaluate_diffusion.py`](code/scripts/evaluate_diffusion.py) to evaluate a directory of `result_*.pt` files.

```bash
python code/scripts/evaluate_diffusion.py /path/to/sampling_results \
  --docking_mode vina_dock \
  --protein_root data/test_set
```

This reports Vina scores, QED, SA, and diversity. Use `--docking_mode none` to skip docking.

### Evaluate 3D geometry

The [GenBench3D reproduction guide](REPRODUCIBILITY.md#genbench3d-geometry-metrics) gives **79.4771% Valid3D** on the released CFG scale 5 poses using the GenBench3D-published CrossDocked training reference.

The [baseline generated SDF archive](samples/baselines/README.md) contains the grouped poses for the 11 CrossDocked baseline methods.

## Results

The main CrossDocked2020 benchmark samples 100 ligands per pocket across 100 test pockets. The CFG scale 5 and baseline rows come from Table 1. The CFG scale 1 row comes from the same-checkpoint guidance sweep in Table 5. A dash marks a value that the sweep does not report. [Paper, Table 1](https://arxiv.org/html/2609.08101v3#S4) · [Paper, Appendix F](https://arxiv.org/html/2609.08101v3#A6)

### Docking and molecular properties

Vina columns show mean / median. QED, SA, and diversity are medians. High Affinity measures how often the generated ligand matches or improves on the reference ligand's Vina Dock score. Joint-Ref applies that criterion jointly to Vina Dock, QED, and SA.

| Method | Vina Score ↓ | Vina Min ↓ | Vina Dock ↓ | High Affinity (%) ↑ | Joint-Ref (%) ↑ | QED ↑ | SA ↑ | Diversity ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TargetDiff | −5.47 / −6.30 | −6.64 / −6.83 | −7.80 / −7.91 | 57.6 | 5.7 | 0.48 | 0.58 | 0.71 |
| TAGMol (guided) | −7.02 / −7.77 | −7.95 / −8.07 | −8.59 / −8.69 | 68.6 | 7.1 | 0.56 | 0.56 | 0.70 |
| **PocketVE (CFG scale 1)** | — / −7.20 | — | — | — | — | 0.60 | 0.70 | — |
| **PocketVE (CFG scale 5)** | −7.44 / −7.89 | −7.93 / −8.19 | −8.72 / −8.89 | 73.9 | 26.4 | 0.64 | 0.71 | 0.71 |

### 3D geometry

The table below records the paper values. The [evaluation of the released poses](REPRODUCIBILITY.md#genbench3d-geometry-metrics) uses the published training reference and reports 79.4771% for PocketVE at CFG scale 5.

| Method | Valid₃ᴅ (%) ↑ | Strain ↓ | Clash-free (%) ↑ | Centroid distance (Å) ↓ |
| --- | ---: | ---: | ---: | ---: |
| TargetDiff | 78.4 | 306.0 | 86.41 | 1.49 |
| TAGMol (guided) | 58.6 | 457.4 | 93.21 | 1.54 |
| **PocketVE (CFG scale 1)** | 77.99 | 127.4 | 90.74 | 1.25 |
| **PocketVE (CFG scale 5)** | 80.6 | 127.9 | 94.02 | 1.26 |

## Citation

```bibtex
@inproceedings{zhang2026pocketve,
  title     = {PocketVE: Stable and Property-Guided Structure-Based Drug Design with Variance-Exploding Diffusion},
  author    = {Zhang, Peining and Bi, Jinbo},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2609.08101}
}
```

## Acknowledgements

The implementation builds on [TAGMol](https://github.com/MoleculeAI/TAGMol) and [TargetDiff](https://github.com/guanjq/targetdiff). The 3D benchmark uses [GenBench3D](https://github.com/bbaillif/genbench3d).

## License

See [LICENSE](LICENSE) and the [third-party notices](THIRD_PARTY.md) for code licensing and attribution.
