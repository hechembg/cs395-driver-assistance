Post-hoc ensemble on the benchmark folds (cached out-of-fold probabilities).

| model            | macro_f1      | accuracy      | ece           | recall_pedestrian   | recall_cyclist   | recall_stop   | recall_traffic_light_red   | recall_children_crossing   |
|:-----------------|:--------------|:--------------|:--------------|:--------------------|:-----------------|:--------------|:---------------------------|:---------------------------|
| Ensemble SVM+CNN | 0.929 ± 0.01  | 0.925 ± 0.01  | 0.056 ± 0.01  | 0.833 ± 0.044       | 0.743 ± 0.063    | 0.993 ± 0.011 | 0.956 ± 0.025              | 0.985 ± 0.02               |
| SVM [HOG+color]  | 0.885 ± 0.012 | 0.879 ± 0.013 | 0.023 ± 0.006 | 0.786 ± 0.036       | 0.743 ± 0.054    | 0.986 ± 0.022 | 0.8 ± 0.047                | 0.986 ± 0.021              |
| Small CNN        | 0.904 ± 0.013 | 0.902 ± 0.011 | 0.02 ± 0.004  | 0.777 ± 0.08        | 0.647 ± 0.098    | 0.994 ± 0.01  | 0.958 ± 0.027              | 0.892 ± 0.146              |

Paired Wilcoxon, ensemble vs small CNN on macro-F1 (10 folds, unadjusted, exploratory): p = 0.00195, mean difference = +0.025.
