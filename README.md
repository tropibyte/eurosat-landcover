# EuroSAT Land Use and Land Cover Classification

**Author:** Tarie Nosworthy  
**Repository:** https://github.com/tropibyte/eurosat-landcover

**Project 4 — Deep Learning Systems.** A convolutional neural network classifies
Sentinel-2 satellite image patches into 10 land use / land cover classes, with a
controlled experiment isolating the effect of dropout regularization.

## Submission contents

| File | What it is |
|---|---|
| `deep_learning.ipynb` | Full notebook, executed top-to-bottom with all outputs |
| `Deep_Learning_Systems_Analysis_Report.pdf` | 9-page analysis report with citations |
| `requirements.txt` | Generated with `pip freeze > requirements.txt` |
| `module_summary.pdf` / `module_summary.md` | Module summary (same content as the report) |
| `README.md` | Dataset access instructions (this file) |

## Headline results

Held-out test set of 4,050 images, never used for training or model selection:

| Model | Test accuracy | Test macro-F1 | Generalization gap |
|---|---:|---:|---:|
| Baseline (dropout p = 0.0) | 90.69% | 0.9045 | 0.0493 |
| Experiment (dropout p = 0.5) | **91.85%** | **0.9164** | **0.0176** |
| Difference | +1.16 pp | +0.0118 | −0.0317 |

Dropout improved held-out performance *and* cut the generalization gap by roughly
two-thirds — the favourable case, where regularization trades training-set fit for
genuine generalization.

## Data access

**The dataset is not committed to this repository.** It is ~90 MB zipped and unpacks to
27,000 images, which is impractical to version and would push against GitHub file
limits. Reproduce it locally with the instructions below.

### Primary path (verified working)

```bash
python -c "import torchvision; torchvision.datasets.EuroSAT(root='data', download=True)"
```

This pulls the RGB variant and unpacks it into an `ImageFolder` tree at
`data/eurosat/2750/<class>/`. Verified 2026-08-17: downloaded and extracted in ~72
seconds with no SSL or certificate issues on Windows 11 / Python 3.13.5 /
torchvision 0.28.0.

### Fallbacks, in order

If the torchvision URL is dead or blocked in your environment:

1. **Zenodo** — the dataset has a DOI-backed record. Search Zenodo for "EuroSAT" and
   download the RGB archive.
2. **[phelber/EuroSAT](https://github.com/phelber/EuroSAT)** — the authors' own
   repository, which links current mirrors.

Both fallbacks produce the same `2750/<class>/` structure. Unpack manually into
`data/eurosat/`; the notebook then runs unchanged.

### Licensing

EuroSAT is MIT-licensed. The underlying Sentinel-2 imagery is free and open under the
Copernicus programme. The imagery is real satellite data — not synthetic or
AI-generated — and was not reused from any prior capstone project.

## Setup

```bash
py -3.13 -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt
```

Built and verified on Python 3.13.5. `torch` and `torchvision` are **CPU-only** builds.

### A note on runtime

Training runs on CPU. Two choices make that practical, both documented in the notebook:

- **Images are decoded once into a cached `uint8` tensor** rather than re-decoded from
  JPEG every epoch.
- **The architecture is deliberately lean.** A wider two-conv-per-block design measured
  ~2,291 s/epoch on a 4-core i7-8550U; the single-conv-per-block design used here
  measures ~43 s/epoch — a 53× reduction that makes a two-model comparison feasible at
  full 64×64 resolution. Setting `torch.set_num_threads(os.cpu_count())` matters too;
  torch was defaulting to 4 of 8 logical cores.

Full notebook execution takes roughly 25 minutes.

## Class distribution

Counts verified at load time rather than assumed:

| Class | Images |
|---|---:|
| AnnualCrop | 3,000 |
| Forest | 3,000 |
| HerbaceousVegetation | 3,000 |
| Residential | 3,000 |
| SeaLake | 3,000 |
| Highway | 2,500 |
| Industrial | 2,500 |
| PermanentCrop | 2,500 |
| River | 2,500 |
| Pasture | 2,000 |
| **Total** | **27,000** |

A 1.5:1 imbalance between the largest and smallest classes. This is why the split is
stratified and why macro-F1 is reported alongside accuracy.

## Train / validation / test split

EuroSAT ships as a single flat class-folder structure with **no train/test split of its
own**, so the split is constructed in this repository.

- **Seed: 42**
- **Ratios: 70% train / 15% validation / 15% test**
- **Stratified** by class — every split preserves the original class proportions
- Sizes: 18,899 train / 4,051 validation / 4,050 test
- Verified: every one of the 10 classes lands at exactly 15.0% test
- Indices persisted to `splits/split_seed42.json` for exact reproducibility

Normalization statistics (per-channel mean/std) are computed on the **training split
only**, so no validation or test information leaks into preprocessing.

## Experiment design

Exactly one variable changed: dropout in the classifier head, `p = 0.0` → `p = 0.5`.
Held constant — architecture, parameter count (625,034), optimizer (Adam, 1e-3), batch
size (128), epochs (15), loss, data split, normalization statistics, and **weight
initialization and batch ordering** (both runs re-seeded identically before
construction). Any divergence is therefore attributable to dropout alone.

## Layout

```
deep_learning.ipynb                        executed notebook
Deep_Learning_Systems_Analysis_Report.pdf  analysis report
requirements.txt                           pip freeze output
src/data.py                                loading, count verification, stratified split
src/metrics.py                             accuracy + macro-F1, per-class report
splits/                                    persisted split indices (committed)
figures/                                   generated plots (committed)
results/metrics.json                       all measured values, cited by the report
data/                                      dataset (gitignored — see Data access)
```

## Citation

Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel dataset and
deep learning benchmark for land use and land cover classification. *IEEE Journal of
Selected Topics in Applied Earth Observations and Remote Sensing, 12*(7), 2217–2226.

```bibtex
@article{helber2019eurosat,
  title   = {EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use
             and Land Cover Classification},
  author  = {Helber, Patrick and Bischke, Benjamin and Dengel, Andreas and
             Borth, Damian},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and
             Remote Sensing},
  volume  = {12},
  number  = {7},
  pages   = {2217--2226},
  year    = {2019}
}
```
