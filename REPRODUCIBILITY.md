# Reproducing PocketVE

Use the environment and `PYTHONPATH` from the [environment setup](README.md#environment-setup). Run the commands from the repository root.

## Data setup

For sampling and evaluation with `last.pt`, download the standard CrossDocked2020 pocket10 LMDB, its paired split, and the test reference structures from the [LandFlow data mirror](https://huggingface.co/datasets/NYCU-MLLab/Physics-Inspired-Landscape-Learning-and-Flow-Matching-data/tree/8394343d0a38690d83d7dfb850790d1896763c2c/data). The 100 test entries match PocketVE's original benchmark in order and model inputs. The receptor PDBs and reference ligand SDFs also match byte for byte.

```bash
mkdir -p data
(
  set -e
  cd data
  source_url=https://huggingface.co/datasets/NYCU-MLLab/Physics-Inspired-Landscape-Learning-and-Flow-Matching-data/resolve/8394343d0a38690d83d7dfb850790d1896763c2c/data
  curl -fLO "$source_url/crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb"
  curl -fLO "$source_url/crossdocked_pocket10_pose_split.pt"
  curl -fLO "$source_url/test_set.tar.gz"
  sha256sum -c <<'EOF'
90e3399529420f2ecb74bc47744f10291e27fc20a325545180d7f9ba52fec68f  crossdocked_v1.1_rmsd1.0_pocket10_processed_final.lmdb
fc2e32512985e1f01f70b95ca58c0f5abf1ab0a6a7985cabcfedd969ac730bc4  crossdocked_pocket10_pose_split.pt
c93289d4b1522f168872d53cd927bf3982e721a93cd5978bdb574a845ae3d71b  test_set.tar.gz
EOF
  tar -xzf test_set.tar.gz --wildcards 'test_set/*/*_rec.pdb' 'test_set/*/*.sdf'
)
```

Generate a sampling config that selects the standard LMDB loader and its matching split. The rest of the released sampling configuration is carried forward.

```bash
python - <<'PY'
from pathlib import Path
import yaml

source = Path("samples/model_artifacts/training_cfg_muon_release/sampling.yml")
config = yaml.safe_load(source.read_text())
config["data"]["name"] = "pl"
config["data"]["split"] = "data/crossdocked_pocket10_pose_split.pt"
Path("data/sampling_benchmark.yml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
```

Keep the LMDB and split paired because the split indices follow the LMDB's key order. See the [CrossDocked2020 data license](https://bits.csb.pitt.edu/files/crossdock2020/LICENSE).

## Main benchmark

The main paper setting uses the released checkpoint, 100 test pockets, 100 samples per pocket, 100 denoising steps, the generalized-arcsine schedule, and constant CFG at scale 5. Use `vina_dock` to collect Vina Score, Vina Min, and Vina Dock.

```bash
model_dir=samples/model_artifacts/training_cfg_muon_release

python code/scripts/quick_evaluate.py \
  --config data/sampling_benchmark.yml \
  --checkpoint "$model_dir/checkpoints/last.pt" \
  --num_proteins 100 \
  --num_ligands_per_protein 100 \
  --batch_size 10 \
  --num_steps 100 \
  --time_scheduler gen_arcsin \
  --cfg_scale 5.0 \
  --docking_mode vina_dock \
  --protein_root data/test_set \
  --export_grouped_sdf \
  --sdf_grouped_dir outputs/pocketve/sdfs_grouped
```

See [Section 4 and the appendices](https://arxiv.org/html/2609.08101v3) for the full comparison and aggregation protocol.

### GenBench3D geometry metrics

The released PocketVE batch (`s=5`, 100 test pockets, 100 generation attempts per pocket) gives **79.4771% Valid3D** using the GenBench3D-published CrossDocked training-ligand reference. GenBench3D scored 9,455 conformers across all 100 pockets, of which 7,521 passed. The reported result is the arithmetic mean of the 100 pocket-level fractions, weighted equally by pocket.

#### Inputs and environment

- Run the commands from the repository root. The generated poses are the `*_generated.sdf` files in `samples/quick_evaluate_release/sdfs_grouped/`, one per pocket. Use the original coordinates.
- Download `genbench3D_data.zip` from the [GenBench3D data release](https://figshare.com/articles/dataset/Data_for_Benchmarking_structure-based_3D_generative_models_with_GenBench3D/26139496) (Figshare file ID `47347855`). Extract the exact member `genbench3D/crossdocked_ligands_train.sdf`, which contains 100,000 training ligands.
- Install [GenBench3D](https://github.com/bbaillif/genbench3d) at commit `0926bc6614509aa10ccf6f69da0405d4be6af6b3` using its environment. The reproduction used RDKit 2023.09.2 and scikit-learn 0.24.2. Set `GENBENCH_PYTHON` to that environment’s Python executable.

Extract and verify the reference file from the repository root.

```bash
unzip genbench3D_data.zip genbench3D/crossdocked_ligands_train.sdf
echo '811da850dafbbccebd5204bbe76b4cb48bf275fa5681b3d8b02f31f9613a7cc0  genbench3D/crossdocked_ligands_train.sdf' | sha256sum -c
```

The reference is the training SDF distributed by GenBench3D. The CrossDocked test ligands and the historical example-SDF cache give different reference geometries. Use a dedicated cache directory for this protocol, since GenBench3D loads existing pickles by source name.

#### Run Valid3D

The reference is read with `removeHs=True`, `minimum_pattern_values=50`, and `use_generalized_patterns=False`. The pinned evaluator uses bond and angle KDE bandwidths of 0.01 and 1.0. Valid3D uses a q-value threshold of 0.001, a steric-clash safety ratio of 0.75, and a maximum ring-plane distance of 0.1 Å. Torsions and hydrogen atoms are excluded from the validity decision. Vina is unnecessary for this calculation. To score newly generated poses from the main benchmark command, set `POSES_DIR` to `outputs/pocketve/sdfs_grouped`.

```bash
POSES_DIR=samples/quick_evaluate_release/sdfs_grouped
"$GENBENCH_PYTHON" - "$POSES_DIR" <<'PY'
import csv
import sys
from pathlib import Path
from statistics import mean

from rdkit import Chem
from genbench3d.conf_ensemble import GeneratedCEL
from genbench3d.data.source import SDFSource
from genbench3d.geometry import ReferenceGeometry
from genbench3d.metrics.conf3d.validity3d import Validity3D
from genbench3d.utils import preprocess_mols

poses = Path(sys.argv[1])
files = sorted(poses.glob("*_generated.sdf"))
if len(files) != 100:
    raise ValueError(f"Expected 100 released pocket SDFs, found {len(files)}")

output = Path("valid3d_genbench_crossdocked_train_min50")
cache = output / "reference_cache"
cache.mkdir(parents=True, exist_ok=True)
reference = ReferenceGeometry(
    source=SDFSource(
        "genbench3D/crossdocked_ligands_train.sdf",
        name="CrossDocked_GenBench3D_archive",
        removeHs=True,
    ),
    root=str(cache),
    minimum_pattern_values=50,
    use_generalized_patterns=False,
)

rows = []
for sdf in files:
    supplier = Chem.SDMolSupplier(str(sdf), removeHs=False)
    mols = [Chem.AddHs(mol, addCoords=True) for mol in preprocess_mols(supplier)]
    if not mols:
        raise ValueError(f"No evaluable conformers in {sdf}")
    ensemble = GeneratedCEL.from_mol_list(mol_list=mols, n_total_mols=len(supplier))
    metric = Validity3D(
        reference_geometry=reference,
        q_value_threshold=0.001,
        steric_clash_safety_ratio=0.75,
        maximum_ring_plane_distance=0.1,
        include_torsions=False,
        consider_hydrogens=False,
    )
    value = metric.get(ensemble)
    rows.append({
        "pocket": sdf.stem.removesuffix("_generated"),
        "sdf_records": len(supplier),
        "tested": ensemble.n_total_confs,
        "valid": metric.n_valid_confs,
        "valid3d": value,
    })

with (output / "valid3d_per_pocket.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

tested = sum(row["tested"] for row in rows)
valid = sum(row["valid"] for row in rows)
score = 100 * mean(row["valid3d"] for row in rows)
print(f"Valid3D: {score:.6f}% | {len(rows)} pockets | {valid}/{tested} conformers valid")
PY
```

The first run fits the reference distributions and writes the geometry-value and KDE pickles. Repeating the same protocol can reuse these two files. The expected output on the released batch is `79.477144%`, with 100 pockets and 7,521 of 9,455 conformers valid. Pooling all conformers would instead give 79.545214%. When comparing other batches, report the number of scored pockets and conformers with the pocket-mean result.

The 80.6% figure in Table 1 was obtained from an earlier 100 × 10 batch using a reference cache built from an example SDF. The 79.4771% figure above uses the released 100 × 100 batch and the published training reference.

## Training

Training from scratch requires Vina, QED, and SA labels. The [Muon training config](code/configs/training_cfg_muon.yml) expects the following paired files under `data/`:

- `crossdocked_v1.1_rmsd1.0_pocket10_processed_dock_guide_final.lmdb`
- `crossdocked_pocket10_pose_split_dock_guide.pt`

The public benchmark download above supports sampling and evaluation with the pretrained checkpoint. The property-annotated training LMDB and its split are separate assets and do not currently have a public download link. The training config points to the included [bin specification](samples/model_artifacts/training_cfg_muon_release/condition_bins.yml). To use a different training split, generate a matching specification with `code/scripts/data_preparation/build_condition_bins.py` and update `data.transform.condition_bins_path`.

```bash
python code/scripts/train_diffusion.py code/configs/training_cfg_muon.yml --no_wandb
```

Training logs and checkpoints are written under `logs_diffusion/` by default.
