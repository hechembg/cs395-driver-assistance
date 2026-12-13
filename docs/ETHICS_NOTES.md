# Ethics notes (material for the report)

## 1. This is not an autonomous-driving system
- The project classifies **pre-cropped** image regions. A real ADAS also needs detection (finding the regions), tracking over time, distance and speed estimation, sensor fusion (radar, lidar), map context and fail-safe hardware. None of that is here.
- The "driving action" is a fixed lookup table for teaching purposes. It is not validated against traffic law, ISO 26262 (functional safety) or ISO 21448 (SOTIF), and it must never control a vehicle.
- Every reported metric comes from curated, mostly daylight crops. Real-world performance would be lower. The robustness experiments quantify part of that gap.

## 2. Privacy
- Udacity frames contain real people (pedestrians, cyclists) and vehicles, sometimes with licence plates, recorded in public streets without individual consent. This is common practice for driving datasets, but it is still a privacy cost.
- Mitigations used:
  - crops are reduced to 64×64 px;
  - no identity labels exist or are inferred;
  - no attempt at re-identification;
  - raw images are kept out of the repository (`data/` is gitignored, and a download script is provided instead);
  - figures show only a handful of low-resolution crops.
- A deployed system would also need data-protection safeguards such as GDPR (EU) or Tunisia's Organic Law 2004-63: purpose limitation, retention limits, and blurring before storage.

## 3. Geographic and standards bias
- All signs are **German** (Vienna Convention style, German fonts and pictograms). All road users and traffic lights come from **one US city** (Mountain View, CA) and one camera.
- Tunisian signs follow the Vienna Convention too, so the shapes are similar. However, text and pictograms (Arabic/French text, different "children" and "stop" variants), traffic-light housings, vehicle fleets (more two-wheelers, louages, carts) and road-user behaviour all differ.
- The model has never seen Tunisian scenes. The "collection shift" experiment (GTSRB → GTSDB crops, both German) is a *mild* shift: accuracy did not drop (SVM on HOG+colour 0.96 → 0.99). This says nothing about a cross-country shift, which remains untested.
- The classes are not drawn from one population: signs come from GTSRB, road users from Udacity. A model could partly learn "which camera" instead of "which object". Background patches from both sources reduce this shortcut, but do not remove it.

## 4. Weather and lighting bias
- Udacity is daylight-only. GTSRB has some dusk images but no real night, rain, snow or fog.
- The robustness study uses *synthetic* corruptions (darkening, noise, blur, haze, occlusion). They are a proxy, not a substitute for real adverse-weather data.
- The models degrade sharply under some of these corruptions (see `results/tables/robustness_ranking.md`). This is exactly when drivers most need assistance.
  - Pedestrian recall falls from 0.45–0.80 on clean crops to 0.31–0.53 under corruption, depending on the model. Cyclist recall falls just as far (to 0.32–0.51).
  - The best clean model (small CNN) drops to 0.12 macro-F1 in heavy fog. The most robust model (SVM on HOG+colour) drops to 0.09 under strong sensor noise.
  - Heavily occluded objects (40% of the crop) are missed by all models (macro-F1 0.15–0.28).
  - The decision layer's low-confidence fallback only helps when the model *knows* it is unsure. The demo shows confident errors, such as a red light classified as background at 0.83 confidence.

## 5. False negatives vs false positives
- The costs are asymmetric:
  - **Missed pedestrian, cyclist, red light or stop sign (false negative):** possible injury or death.
  - **False alarm (false positive):** discomfort, unnecessary braking, and possibly a rear-end collision risk if it happens often. Frequent false alarms also lead drivers to ignore or disable the system (automation distrust).
- Therefore:
  - We report **recall on safety-critical classes** separately, not only accuracy.
  - The decision layer biases toward caution: a low-confidence prediction becomes "SLOW DOWN", and any HIGH-threat class with probability ≥ 0.25 triggers its action.
  - We also report calibration (ECE, reliability curves), because these thresholds only make sense if the probabilities are meaningful.
- Choosing the thresholds is a *value judgement*. Who decides how many false alarms are acceptable per avoided miss? Regulators, manufacturers and road users would answer differently.

## 6. Accountability and over-reliance
- A driver-assistance display that is usually right can make drivers *less* attentive (automation complacency). Any interface built on this must keep the human driver responsible and engaged.
- Responsibility for a crash involving an ADAS is legally and morally contested between driver, manufacturer and data/model provider. Traceable, rule-based decision logic (as here) at least makes the system's reasoning auditable.

## 7. Data licensing
- GTSRB and GTSDB have no formal license (citation requested), and the ImageNet weights are restricted to non-commercial use. The project is therefore fine for coursework and research, but **not** for a commercial product without clearing those rights. See `DATASETS_AND_LICENSES.md`.
