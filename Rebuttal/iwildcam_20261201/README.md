# Training source selection on iWildCam

Each trial fits a classifier using three of fifteen source sites. The two-batch
policy uses the validation losses from 15 trials to choose ten further trials.
All policies select the best measured validation loss among their own fits.
Site 66 is the pilot. Sites 143, 171 and 320 form the evaluation group.
The held-out images come from disjoint burst sequences at these sites in the
official out-of-distribution validation split. The official test split is unused.

## Check the archived results

Run these commands from this directory with Python 3.12. The summary check
uses the standard library. It checks the source inventory, station manifests,
selection locks, fitted coefficients, outcomes and timings in a temporary copy.

```sh
set -eu
scratch=$(mktemp -d)
cp -R results "$scratch/results"
python3 -B summarize.py --results "$scratch/results" --features "$scratch/results/artifacts"
cmp results/decision.json "$scratch/results/decision.json"
cmp results/Summary.md "$scratch/results/Summary.md"
```

[Summary.md](results/Summary.md) reports the pilot separately. The main
comparison holds the first 15 trials fixed and varies the rule for the
remaining ten. The timing tables count fits on cached features. The shared
feature extraction time is recorded in [extraction_profile.json](results/artifacts/extraction_profile.json).

## Replay and plot the cross-dataset comparisons

The [analysis scripts](../submission/paper/icme2027/analysis/) also read
the archived DomainNet and Optdigits runs. Use the versions in
`analysis/requirements.txt`. Run in a temporary directory to keep any
existing figures, tables and numeric snapshot unchanged.

```sh
set -eu
scratch=$(mktemp -d)
cp -R ../submission/paper/icme2027/analysis "$scratch/analysis"
python3 -B "$scratch/analysis/extract.py" "$PWD/.."
python3 -B "$scratch/analysis/replay.py"
python3 -B "$scratch/analysis/figures.py"
```

The replay checks the uncompressed SHA-256 digest of the 60 main configurations
and 90 ridge configurations before computing any metrics. The compressed
snapshot also supports replay without the extraction step.

## Run from images in a separate directory

Use a POSIX environment with Python 3.12, NumPy, SciPy, scikit-learn,
threadpoolctl, Pillow, PyTorch and torchvision. Versions recorded during the
run include NumPy 2.5.5, scikit-learn 1.7.1, PyTorch 2.7.0 and torchvision 0.22.0.
The scripts import the adjacent `fresh_20261117` and `linear_bai_20261117`
modules. Set `IWILDCAM_ARCHIVE` to a local copy of the labeled WILDS
iWildCam v2.0 tarball. The expected archive digest and release URL are in
[prepare.py](prepare.py). The archive, source images and feature arrays are
external to this repository.

```sh
set -eu
work=$(mktemp -d)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -B prepare.py stage --archive "${IWILDCAM_ARCHIVE:?Set IWILDCAM_ARCHIVE}" --data "$work/data" --out "$work/artifacts"
python3 -B prepare.py extract --data "$work/data" --out "$work/artifacts" --device cpu --workers 1 --batch-size 16
for unit in pilot confirm01 confirm02 confirm03; do
  python3 -B evaluate.py select --unit "$work/artifacts/units/$unit" --out "$work/results/$unit"
done
for unit in pilot confirm01 confirm02 confirm03; do
  python3 -B evaluate.py audit --unit "$work/artifacts/units/$unit" --out "$work/results/$unit"
  python3 -B evaluate.py timing --unit "$work/artifacts/units/$unit" --out "$work/results/$unit" --workers 2 --repeats 3
done
python3 -B summarize.py --results "$work/results" --features "$work/artifacts"
```

All four stations finish selection before the first held-out audit. Hardware,
numerical libraries and CPU load can change execution times.
