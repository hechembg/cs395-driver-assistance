# Road-object classification for driver assistance (CS395 final project)

*South Mediterranean University / MedTech, Fall 2026. Field: Transportation & Urban Mobility.*

The system looks at a cropped region of a road image (a traffic sign, road user, traffic light or nothing) and:

1. **classifies** it into one of 13 classes. This is the ML part, and it is what gets benchmarked;
2. assigns a **threat level** (HIGH / MEDIUM / LOW / NONE);
3. outputs a **driving action** such as "BRAKE – pedestrian ahead".

Steps 2 and 3 are a fixed, documented rule table ([src/decision_rules.py](src/decision_rules.py)).

> ⚠️ Teaching prototype. This is **not** an autonomous-driving or certified ADAS component. See [docs/ETHICS_NOTES.md](docs/ETHICS_NOTES.md).

## Results at a glance

Full tables: [results/tables/](results/tables/). Figures: [results/figures/](results/figures/). Findings for the report: [docs/KEY_FINDINGS.md](docs/KEY_FINDINGS.md).

**Dataset.** 8,600 crops in 13 classes (360–700 per class, imbalance ratio 1.9). Split by group: GTSRB track, Udacity 30-second drive chunk, or GTSDB image.

### Benchmark (clean data)

Mean ± std over 10 outer folds (StratifiedGroupKFold(5) × 2 seeds). Tuning is nested, inside the training folds only. "Infer" includes feature extraction.

| Model [features] | Macro-F1 | ROC-AUC | ECE | Recall ped. / cyclist / stop / red | Train s | Infer ms/img |
|---|---|---|---|---|---|---|
| **Small CNN (raw pixels)** | **0.904 ± 0.013** | 0.994 | 0.020 | 0.78 / 0.65 / 0.99 / **0.96** | 169 | 0.55 |
| SVM-RBF [HOG+colour] | 0.885 ± 0.012 | 0.993 | 0.023 | 0.79 / **0.74** / 0.99 / 0.80 | 8.5 | 1.24 |
| SVM-RBF [ResNet18] | 0.872 ± 0.016 | 0.990 | 0.035 | **0.80** / 0.72 / 0.99 / 0.93 | 5.9 | 7.41 |
| LightGBM [HOG+colour] | 0.867 ± 0.013 | 0.990 | 0.085 | 0.73 / 0.75 / 0.98 / 0.78 | 26.8 | 0.93 |
| LogReg tuned [HOG+colour] | 0.860 ± 0.013 | 0.989 | 0.064 | 0.70 / 0.74 / 0.98 / 0.77 | 2.5 | 0.73 |
| LogReg tuned [ResNet18] | 0.858 ± 0.018 | 0.990 | 0.050 | 0.76 / 0.73 / 0.98 / 0.91 | 0.8 | 7.00 |
| LightGBM [ResNet18] | 0.853 ± 0.019 | 0.989 | 0.098 | 0.77 / 0.75 / 0.97 / 0.90 | 22.7 | 7.19 |
| *LogReg baseline [HOG+colour]* | 0.846 ± 0.010 | 0.988 | 0.078 | 0.69 / 0.72 / 0.98 / 0.76 | 4.1 | 0.73 |
| Random Forest [ResNet18] | 0.842 ± 0.020 | 0.988 | 0.289 | 0.73 / 0.72 / 0.96 / 0.88 | 14.5 | 7.04 |
| Random Forest [HOG+colour] | 0.840 ± 0.019 | 0.986 | 0.281 | 0.65 / 0.71 / 0.96 / 0.76 | 19.2 | 0.77 |
| k-NN + SMOTE [ResNet18] | 0.833 ± 0.017 | 0.981 | 0.028 | 0.72 / 0.71 / 0.99 / 0.87 | 0.4 | 7.03 |
| k-NN + SMOTE [HOG+colour] | 0.811 ± 0.016 | 0.965 | 0.056 | 0.45 / 0.74 / 0.98 / 0.64 | 0.8 | 0.75 |
| *Majority class* | 0.011 | 0.500 | 0.921 | – | 0 | – |

- The small CNN is best on macro-F1 and wins all 10 folds against every other model.
  - Holm-adjusted paired Wilcoxon p = 0.027, the smallest possible value with 10 pairs.
  - Holm-adjusted Nadeau–Bengio corrected t-test p ≤ 0.024.
- All columns with ± std: [benchmark_summary.md](results/tables/benchmark_summary.md).

### Robustness (contribution track D)

Corruptions are applied to the **test fold only**: low light, Gaussian noise, motion blur, fog and occlusion, each at 3 severities. The models are the ones trained and tuned on clean data.

| Rank | Model [features] | Clean F1 | Corrupted F1 (mean) | Worst condition | Corrupted pedestrian recall |
|---|---|---|---|---|---|
| 1 | SVM-RBF [HOG+colour] | 0.889 | **0.692** | 0.09 (noise) | **0.53** |
| 2 | LightGBM [HOG+colour] | 0.866 | 0.676 | 0.12 | 0.47 |
| 3 | Random Forest [HOG+colour] | 0.841 | 0.664 | 0.12 | 0.43 |
| 4 | LogReg [HOG+colour] | 0.852 | 0.661 | 0.08 | 0.44 |
| 5 | k-NN [HOG+colour] | 0.811 | 0.645 | 0.10 | 0.31 |
| 6 | Small CNN | **0.907** | 0.640 | 0.13 (fog) | 0.45 |
| 7 | SVM-RBF [ResNet18] | 0.875 | 0.634 | 0.24 | 0.46 |
| 8 | LogReg [ResNet18] | 0.857 | 0.627 | **0.27** | 0.43 |
| 9–11 | LightGBM / RF / k-NN [ResNet18] | 0.83–0.86 | 0.60–0.62 | 0.23–0.26 | 0.41–0.47 |
| *post-hoc* | *SVM [HOG+colour] + CNN average* | *0.931* | *0.724* | *0.16* | *0.49* |

Macro-F1 at the worst severity:

| Features | Low light | Noise | Motion blur | Fog | 40% occlusion |
|---|---|---|---|---|---|
| HOG+colour (SVM) | **0.87** | 0.09 | 0.75 | **0.87** | 0.18 |
| ResNet18 (SVM) | 0.55 | 0.33 | 0.63 | 0.55 | 0.24 |
| Small CNN | 0.59 | **0.67** | 0.71 | 0.12 | 0.15 |

**Feature ablation** (mean of LogReg, RF and SVM; clean → mean corrupted macro-F1):

| Features | Clean → corrupted F1 |
|---|---|
| HOG only | 0.85 → 0.68 |
| Colour only | 0.42 → 0.16 |
| HOG+colour | 0.86 → 0.67 |
| ResNet18 | 0.86 → 0.62 |

**Real distribution shifts** (macro-F1, SVM [HOG+colour] / SVM [ResNet18] / small CNN):

| Shift | SVM [HOG+colour] | SVM [ResNet18] | Small CNN |
|---|---|---|---|
| Clean → crops flagged occluded in Udacity | 0.84 → 0.54 | 0.86 → 0.66 | 0.85 → 0.66 |
| Trained on near objects only → tested on far (small) ones, vs. trained on all sizes | 0.86 → 0.77 | 0.86 → 0.78 | – |
| GTSRB test signs → GTSDB signs cropped from full scenes | 0.96 → 0.99 | 0.89 → 0.93 | 0.97 → 0.97 |

Which model is safest to deploy, and why: see [docs/KEY_FINDINGS.md](docs/KEY_FINDINGS.md#which-model-is-safest-to-deploy). In short: the **SVM-RBF on HOG+colour** with the decision layer's cautious fallback. A noise or image-quality check in front of it is mandatory, because it collapses under noise where the CNN does not.


## Problem framing

- **Why it matters:**
  - Road crashes kill about 1.19 million people a year worldwide (WHO, 2023). Over half are pedestrians, cyclists and motorcyclists.
  - Since July 2022 the EU has been phasing in mandatory driver-assistance features on new cars, such as intelligent speed assistance and emergency braking for pedestrians and cyclists (General Safety Regulation 2019/2144).
  - At the core of each is a perception model that must recognise *what* is in front of the car.
- **ML formulation:**
  - Multi-class supervised classification. Input: a 64×64 RGB crop. Output: one of 13 classes (below), with a probability per class.
  - The classes are imbalanced, and errors are not equally costly: missing a pedestrian, stop sign or red light is much worse than a false alarm. So besides macro-F1 we report **recall on safety-critical classes** and **calibration** (the decision layer thresholds probabilities).

## Data

Details, licenses and citations: [docs/DATASETS_AND_LICENSES.md](docs/DATASETS_AND_LICENSES.md).

| Source | License | Classes taken |
|---|---|---|
| GTSRB (German signs, tracks of 30 frames) | no formal license; academic use with citation | stop, yield, no_entry, speed_limit_30, speed_limit_50, children_crossing |
| Udacity Self-Driving Car Dataset 2 (Autti, Mountain View CA) | MIT ("educational purposes") | car, truck, pedestrian, cyclist, traffic_light_red, traffic_light_green, background |
| GTSDB (German full road scenes) | same as GTSRB | background patches; German sign crops for a shift test |

**Features** (all models see the same 64×64 crops):

- (a) handcrafted: HOG (1,764-d) plus HSV colour histograms and statistics (56-d);
- (b) frozen ImageNet ResNet18 embeddings (512-d).

## Decision rule table

Each crop's top class is mapped to a threat level and an action. The scene action comes from the crop with the highest threat level. Ties go to the more restrictive action, so "STOP – red light" beats "SLOW DOWN – cyclist". Thresholds are set in `config.yaml` (`decision`).

| Class | Threat | Action | Why |
|---|---|---|---|
| `pedestrian` | **HIGH** | BRAKE – pedestrian ahead | Vulnerable road user; may step into the lane without warning. |
| `cyclist` | **HIGH** | SLOW DOWN – cyclist, keep 1.5 m lateral distance | Vulnerable road user; can swerve or fall. |
| `traffic_light_red` | **HIGH** | STOP – red light | Legal obligation; cross traffic has right of way. |
| `stop` | **HIGH** | STOP – full stop at the line | Legal obligation; failing to stop risks a side collision. |
| `truck` | **MEDIUM** | KEEP DISTANCE – large vehicle, avoid blind spot | Long braking distance and large blind spots. |
| `yield` | **MEDIUM** | YIELD – give way to crossing traffic | Must let priority traffic pass; stop only if needed. |
| `no_entry` | **MEDIUM** | DO NOT ENTER – reroute | Entering would mean driving against traffic. |
| `children_crossing` | **MEDIUM** | REDUCE SPEED – children may cross | Warning sign: school / playground area ahead. |
| `car` | **LOW** | KEEP DISTANCE – 2-second rule | Normal traffic; keep a safe following distance. |
| `speed_limit_30` | **LOW** | REDUCE SPEED TO 30 km/h | Speed limit; typical of residential / school zones. |
| `speed_limit_50` | **LOW** | LIMIT SPEED TO 50 km/h | Speed limit; typical urban limit. |
| `background` | **NONE** | CONTINUE | No relevant object in this region. |
| `traffic_light_green` | **NONE** | CONTINUE – proceed with caution | Right of way, but watch for late pedestrians. |
| *confidence < 0.6* | **MEDIUM** | SLOW DOWN – uncertain object | Classifier is not confident; the cautious default is to slow down. |
| *any HIGH class with P ≥ 0.25* | **HIGH** | that class's action | Safety override: a missed hazard costs more than a false alarm. |

## Setup (Windows, CPU only)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # exact tested versions: requirements-lock.txt
```

> If your project path is very long, pip can fail because Windows long paths are disabled by default. Create the venv at a short path instead, for example `python -m venv $env:USERPROFILE\.venvs\cs395`.

**Download the data.** No Kaggle, Roboflow or other credentials are needed. Total download is about 5.4 GB, plus about 6 GB once extracted.

```powershell
python data/download_data.py
```

## Reproduce every table and figure

All seeds, paths and sizes are in [config.yaml](config.yaml). One global seed policy (`src/common.py:set_seed`) sets Python, NumPy and PyTorch seeds. scikit-learn gets explicit `random_state` values derived from the same config.

| Step | Command | Output | Time (i5-10500H) |
|---|---|---|---|
| 1. Build the merged crop dataset | `python -m src.data` | `data/processed/`, `results/tables/dataset_summary.csv` | ~3 min |
| 2. EDA figures | `python -m src.eda` | `results/figures/eda_*.png` | ~1 min |
| 3. Features | `python -m src.features` | `data/processed/features.npz` | ~1.5 min |
| 4. Feature-space figures | `python -m src.eda --features` | `results/figures/features_*.png` | ~0.5 min |
| 5. Benchmark (all models × both feature sets + CNN) | `python -m src.benchmark` | `results/tables/benchmark_summary.{csv,md}`, `results/figures/bench_*.png` | ~2 h 10 min |
| 6. Imbalance ablation (class weights vs SMOTE) | `python -m src.benchmark --imbalance` | `results/tables/imbalance_ablation.md` | ~10 min |
| 7. Robustness, feature ablation, distribution shift | `python -m src.robustness` (or `--part corruptions\|ablation\|shift\|summary`) | `results/tables/robustness_*.{csv,md}`, `ablation_*`, `shift_*`, `results/figures/robust_*.png` | ~1 h 20 min |
| 7b. Post-hoc SVM+CNN ensemble (exploratory) | `python -m src.robustness --part ensemble` | `results/tables/ensemble_*` | ~11 min |
| 8. Final model + demo gallery | `python -m src.demo --train --examples` | `results/models/final_model.joblib`, `results/figures/demo_examples.png` | ~1.5 min |
| 9. Notebooks (executed) | `python notebooks/build_notebooks.py --execute` | `notebooks/0[1-4]_*.ipynb` | ~1 min |

**Smoke test:** `python -m src.data --quick`, `python -m src.features --quick`, then `python -m src.benchmark --quick`. This uses 150 crops per class, 1 repeat and short searches, and takes about 12 minutes on a laptop CPU.

**Demo:**

```powershell
python -m src.demo --image path\to\crop.png
python -m src.demo --scene path\to\road.jpg --boxes "x1,y1,x2,y2;x1,y1,x2,y2"
streamlit run src/app.py
```

`--scene` writes `results/figures/demo_scene.png`. The Streamlit app accepts a crop, or a full road image plus boxes. Its sidebar sliders change the confidence threshold and the HIGH-threat override live.

## Repository layout

```
config.yaml            all seeds, paths, sizes
data/download_data.py  downloads + extracts raw data (data/raw, data/processed are gitignored)
src/common.py          constants, class list, seed policy
src/data.py            merged dataset, group ids, shift sets
src/eda.py             EDA + feature-space figures
src/features.py        HOG + colour, ResNet18 embeddings
src/models.py          pipelines, search spaces, small CNN
src/benchmark.py       nested group CV, metrics, stats tests, summary table
src/robustness.py      corruptions, ablation, distribution shift, ranking
src/decision_rules.py  class -> threat -> action rules
src/demo.py, app.py    CLI demo and optional Streamlit app
notebooks/             01_eda, 02_features, 03_benchmark, 04_robustness
results/figures, results/tables
docs/                  licenses, ethics notes, key findings, AI-assistance statement
```
