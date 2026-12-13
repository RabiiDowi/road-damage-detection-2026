# Dataset

## Source

**RDD2022: The multi-national Road Damage Dataset** (Arya, Maeda, Ghosh, Toshniwal, Sekimoto,
released through the Crowdsensing-based Road Damage Detection Challenge, CRDDC 2022).

* figshare: <https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547>
* Paper: D. Arya et al., *"RDD2022: A multi-national image dataset for automatic road damage
  detection"*, Geoscience Data Journal, 2024. arXiv:2209.08538.
* License: **CC BY 4.0**. Cite the paper above if you use the data.

47,420 images from Japan, India, the Czech Republic, Norway, the United States and China, with
Pascal-VOC XML bounding boxes. Only the `train` folders have public labels.

## What this project uses

| Item | Value |
|---|---|
| Countries | **Czech** (2,829 images) + **India** (7,706 images), configurable in `ml/configs/config.yaml` |
| Classes | D00 → `longitudinal_crack`, D10 → `transverse_crack`, D20 → `alligator_crack`, D40 → `pothole` |
| Dropped labels | D43/D44 (road-marking blur), D50 (manhole), D01/D11 (construction joints), typos such as `D0w0` |
| Subset | 3,000 images (2,700 with damage + 300 background), from 10,535 parsed images |
| Split | 70 / 15 / 15 train / val / test, **grouped by 25 consecutive frames** to reduce near-duplicate leakage |

Why these two countries: the full archive is 13 GB, while Czech + India together are about
780 MB. India contributes most of the potholes, Czech mostly cracks. Together they cover all four
target classes on a laptop-sized disk budget.

Why a subset: training time on the development machine (Apple M1, 8 GB). The **baseline** model
was trained on this subset.

**Deployed model's dataset (`data/processed/rdd_full640`):**
- val and test are byte-identical copies of the subset's;
- train = all subset training images + every remaining labelled image with damage + background
  up to 10%, giving 3,301 images;
- every frame within the same 25-frame group as a val/test image is excluded;
- transverse cracks are oversampled with repeat-factor sampling, via `train.txt`.

It is built by `ml/prepare_experiment_dataset.py`. Details: `ml/experiments/full640/README.md`.

Sampling: positive images are drawn with weights inversely proportional to the frequency of their
rarest class (Efraimidis–Spirakis weighted sampling, seed 42), so rare classes such as
transverse cracks are not crowded out.

## How to obtain it

### Automatic (recommended)

```bash
python ml/download_dataset.py            # countries from config (Czech, India)
ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/prepare_dataset.py   # -> data/processed/rdd_subset
python ml/prepare_experiment_dataset.py  # -> data/processed/rdd_full640 (deployed model's dataset)
ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/verify_dataset.py    # integrity checks + GT visualisations
```

`download_dataset.py` does **not** download the 13 GB archive. The figshare ZIP stores one
uncompressed ZIP per country, so the script reads the archive index with HTTP range requests and
streams only the selected country ZIPs (Czech ≈ 257 MB, India ≈ 527 MB).

### Manual (if automatic download fails)

1. Download `RDD2022_released_through_CRDDC2022.zip` from the figshare page above.
2. Run `python ml/download_dataset.py --from-zip /path/to/RDD2022_released_through_CRDDC2022.zip`
   (it extracts only the configured countries).
3. Or extract by hand so that you have `data/raw/RDD2022/<Country>/train/{images,annotations/xmls}`.

Note: the per-country links in the original GitHub README (`bigdatacup.s3...`) returned
HTTP 403 when this project was built (December 2026).

## Layout after preparation

```
data/
├── raw/RDD2022/{Czech,India}/train/{images,annotations/xmls}
└── processed/rdd_subset/
    ├── images/{train,val,test}/*.jpg
    ├── labels/{train,val,test}/*.txt      # YOLO: class cx cy w h (normalised)
    ├── data.yaml                          # Ultralytics dataset file
    ├── manifest.csv                       # one row per image: split, country, classes
    └── stats.json                         # per-split class/instance counts
└── processed/rdd_full640/                 # same layout; train listed in train.txt (with repeats)
```

## Adding classes or using the 2-class scope

Edit `dataset.class_map` and `dataset.classes` in `ml/configs/config.yaml`. For example, to use
`pothole` vs `crack` only:

```yaml
class_map: {D00: crack, D10: crack, D20: crack, D40: pothole}
classes: [crack, pothole]
```

Then re-run `prepare_dataset.py --overwrite` and retrain. Severity and recommendation rules
already contain a `crack` entry.
