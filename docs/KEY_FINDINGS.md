# Key findings (for the report and slides)

All numbers are macro-F1, mean over the outer test folds, unless stated otherwise.
- Benchmark: 10 folds (5-fold StratifiedGroupKFold × 2 seeds).
- Robustness: the 5 folds of seed 0, using the same tuned hyper-parameters.
- Sources: `results/tables/`.

## 1. A small CNN trained from scratch beats every classical pipeline on clean data
- **Score:** 0.904 ± 0.013 on raw 48×48 pixels.
- **Runner-up:** SVM-RBF on HOG+colour, 0.885 ± 0.012.
- **Consistency:** the CNN won all 10 paired folds against every model.
  - Holm-adjusted Wilcoxon p = 0.027, the minimum possible with 10 pairs.
  - Nadeau–Bengio corrected t-test p ≤ 0.024.
- **Speed:** it is also the fastest at inference (0.55 ms/img on CPU), because it needs no feature extraction.
- **Cost:** it trains 20× slower than the SVM (169 s vs 8.5 s per fold).
- **Baselines:** every model beats the majority class (0.011). Only the SVMs, LightGBM, the tuned LogRegs and the CNN beat the untuned LogReg (0.846), by 0.7–5.8 points. Random Forest (0.840–0.842) and k-NN (0.811–0.833) fall below it.

## 2. Frozen ImageNet features are not a free win on small, low-resolution crops
- **Overall score:** ResNet18 embeddings did **not** beat HOG+colour on average (SVM: 0.872 vs 0.885). They are also about 10× more expensive to compute (7.0 ms vs 0.7 ms per crop).
- **Where they help:** red vs green traffic lights. Red-light recall is 0.93 with ResNet18 vs 0.80 with HOG+colour, which is pure colour/context information that HOG discards.
- **Feature ablation:**
  - HOG alone carries almost all the signal (0.85).
  - Colour alone reaches only 0.42.
  - Adding colour to HOG gains about 1 point.

## 3. The dominant error is cyclist ↔ pedestrian, a safety-critical confusion
- **Cyclist → pedestrian:** 12–30% of cyclists are predicted as pedestrians, depending on the model (CNN 30%, SVM on HOG+colour 22%).
- **Truck → car:** 11–18% of trucks are predicted as cars.
- **Effect on actions:** both cyclists and pedestrians are HIGH threat in the rule table, so the *action* is still a cautious one (brake or slow down).
- **Recall:** this confusion keeps cyclist recall low (0.65–0.75). Pedestrian recall is 0.45–0.80, while stop-sign recall is 0.96–0.99.

## 4. Calibration matters for the decision layer, and Random Forest is badly under-confident
- **Well calibrated:** the CNN, SVM (Platt scaling) and k-NN have ECE 0.02–0.06.
- **Under-confident:** Random Forest has ECE about 0.28, with probabilities squashed towards uniform.
- **Effect on the decision layer:** with the 0.6 confidence threshold, a Random Forest model would trigger the "SLOW DOWN – uncertain object" fallback far too often.
- **Takeaway:** comparing models on accuracy alone would hide this.

## 5. Robustness reverses the clean-data ranking: no single model is safe under all conditions
Ranked by mean corrupted macro-F1 (5 corruptions × 3 severities):

| Rank | Model | Clean | Corrupted |
|---|---|---|---|
| 1 | SVM [HOG+colour] | 0.889 | **0.692** |
| 6 | Small CNN | 0.907 | 0.640 |

The two families fail in **complementary** ways (macro-F1 at the worst severity):

| Condition | HOG+colour models | Small CNN | ResNet18 models |
|---|---|---|---|
| Low light | 0.80–0.87 | 0.59 | 0.44–0.56 |
| Fog | 0.80–0.87 | **0.12** | 0.49–0.55 |
| Noise | **0.08–0.12** | 0.67 | 0.32–0.35 |
| Motion blur | 0.65–0.75 | 0.71 | 0.59–0.64 |
| 40% occlusion | 0.15–0.28 | 0.15 | 0.23–0.27 |

- **HOG:** block normalisation makes it almost invariant to global brightness and contrast, which explains night and fog. But pixel noise creates false gradients.
- **Small CNN:** it never saw low-contrast images during training and collapses in fog.
- **ResNet18 features:** they have the **best worst case** (0.23–0.27) but lower averages.

## 6. Pedestrians and cyclists are the most fragile classes
- **Under corruption:** averaged over all corruptions, recall drops to **0.31–0.53** for pedestrians (0.45–0.80 on clean data) and 0.32–0.51 for cyclists (0.64–0.76 on clean data).
- **Real occlusion:** on crops Udacity annotators flagged as occluded, macro-F1 falls from 0.84 to 0.54 for SVM [HOG+colour]. ResNet18 and the CNN degrade less (to 0.66).
- **Distance shift:** training only on near (large) objects and testing on far ones costs 3–9 points, depending on the model.
- **Sign shift:** GTSRB-trained sign classifiers transfer to GTSDB scene crops without loss (0.96 → 0.99).

## 7. Exploratory: averaging the two complementary models fixes most failure modes
- **Status:** chosen *after* seeing finding 5, so it is reported separately and is not part of the pre-planned benchmark.
- **Method:** average the probabilities of SVM [HOG+colour] and the small CNN, with equal weights and nothing tuned.
- **Clean data:** 0.929 ± 0.010, better than the CNN in all 10 folds (+0.025; Wilcoxon p = 0.002, unadjusted).
- **Corruptions:** 0.724, the best of all models. Worst-severity fog 0.43 and noise 0.60, so neither collapses completely.
- **Caveats:**
  - Calibration worsens (ECE 0.056), because averaging makes the predictions less confident.
  - It needs a fresh, pre-planned evaluation before any claim is made.

## 8. Imbalance handling barely matters at a 1.9× ratio
For LogReg, none / class weights / SMOTE are statistically indistinguishable (0.857–0.860). Class weights are kept as the default: they are marginally best on the worst class and on safety recall, cost nothing, and avoid synthetic samples.

---

## Which model is safest to deploy?

**Recommendation:** SVM-RBF on HOG+colour, behind the rule-based decision layer, with an image-quality gate.

**Why this model:**
- **Robustness:** it ranks first on mean robustness (0.692) and keeps 0.87 macro-F1 at night and in fog, two common real degradations.
- **Accuracy:** it is second on clean data (0.885), only 2 points behind the CNN.
- **Safety recall and calibration:** it has the best corrupted pedestrian recall of all models (0.53), a clean pedestrian recall slightly above the CNN's (0.79 vs 0.78), and good calibration (ECE 0.023). Good calibration is what makes the 0.6 confidence fallback meaningful.
- **Simplicity:** it is cheap (1.2 ms/img on CPU), deterministic and easy to audit.

**Why not the others:**
- **Small CNN:** best on clean data, but a fog failure (0.12) is unacceptable for a safety system.
- **ResNet18 models:** a better worst case, but 0.06 lower on average and 6× slower.

**Mandatory mitigations:**
1. **Noise gate:** the failure specific to this model is sensor noise (0.09 at σ = 0.16). Estimate noise per frame and switch to the CNN, or force the cautious fallback, when noise is high.
2. **Occlusion:** heavily occluded objects are missed by *every* model. The system must not be used as the only safety layer.
3. **Confident errors:** the demo gallery shows a red light classified as background with 0.75–0.83 confidence. Thresholds catch uncertain errors, not confident ones.
4. **Next step:** the post-hoc SVM+CNN ensemble (finding 7). Evaluate it properly before deployment.

## Limitations to state in the report
- **Synthetic corruptions:** they are only proxies for real weather, night and sensor noise.
- **Data coverage:** the data comes from two countries (Germany and the USA), in daylight and good weather.
- **Label noise:** some Udacity "red" lights look amber.
- **Input:** classification uses pre-cropped boxes, not end-to-end detection.
- **Repeats:** 10 folds give limited statistical power. With 10 pairs, the Wilcoxon test cannot give p below 0.002.
