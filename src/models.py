"""Model zoo: baselines, 5 tuned classical models and a small CNN.

Every classical model uses the *same* preprocessing pipeline:
    StandardScaler -> PCA(128)  [-> SMOTE for k-NN only] -> classifier
All of it is fitted inside the training fold only (sklearn / imblearn Pipeline).

Class imbalance: class_weight='balanced' wherever the estimator supports it.
k-NN has no class-weight option, so it is the only model that gets SMOTE
(interpolation in the 128-d PCA space, inside the pipeline, training data only).
"""
from __future__ import annotations

import copy
import time

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .common import CFG

N_PCA = CFG["features"]["pca_components"]

PRETTY = {
    "majority": "Majority class",
    "logreg_baseline": "LogReg baseline (untuned)",
    "logreg": "LogReg (L2, tuned)",
    "knn": "k-NN (+SMOTE)",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
    "svm_rbf": "SVM (RBF)",
    "small_cnn": "Small CNN (raw pixels)",
    "ensemble_svm_cnn": "Ensemble SVM+CNN (post-hoc)",
}


def _pre(seed):
    return [("scale", StandardScaler()),
            ("pca", PCA(n_components=N_PCA, svd_solver="randomized", random_state=seed))]


def make_model(name: str, seed: int):
    """Return (pipeline, param_distributions). Empty distributions = no tuning."""
    if name == "majority":
        return Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]), {}
    if name == "logreg_baseline":
        return Pipeline(_pre(seed) + [("clf", LogisticRegression(max_iter=3000))]), {}
    if name == "logreg":
        return (Pipeline(_pre(seed) + [("clf", LogisticRegression(class_weight="balanced", max_iter=3000))]),
                {"clf__C": loguniform(1e-3, 1e2)})
    if name == "knn":
        return (ImbPipeline(_pre(seed) + [("smote", SMOTE(random_state=seed)), ("clf", KNeighborsClassifier())]),
                {"clf__n_neighbors": randint(1, 31), "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]})
    if name == "random_forest":
        return (Pipeline(_pre(seed) + [("clf", RandomForestClassifier(class_weight="balanced_subsample",
                                                                       random_state=seed, n_jobs=1))]),
                {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 20, 40],
                 "clf__max_features": ["sqrt", 0.1, 0.25], "clf__min_samples_leaf": [1, 2, 4]})
    if name == "lightgbm":
        return (Pipeline(_pre(seed) + [("clf", LGBMClassifier(class_weight="balanced", random_state=seed,
                                                              n_jobs=1, verbose=-1, subsample_freq=1))]),
                {"clf__n_estimators": [150, 300], "clf__learning_rate": loguniform(0.03, 0.2),
                 "clf__num_leaves": [15, 31, 63], "clf__colsample_bytree": [0.5, 0.8, 1.0],
                 "clf__subsample": [0.7, 1.0], "clf__min_child_samples": [10, 20, 40]})
    if name == "svm_rbf":
        # tuned without Platt scaling (5x cheaper); probability=True is switched on for the refit
        return (Pipeline(_pre(seed) + [("clf", SVC(kernel="rbf", class_weight="balanced", random_state=seed))]),
                {"clf__C": loguniform(0.1, 100), "clf__gamma": loguniform(1e-4, 3e-2)})
    raise KeyError(name)


CLASSICAL = ["majority", "logreg_baseline", "logreg", "knn", "random_forest", "lightgbm", "svm_rbf"]


def finalize(name: str, est):
    """Model-specific step after tuning: SVM needs Platt scaling for probabilities."""
    if name == "svm_rbf":
        est = copy.deepcopy(est)
        est.set_params(clf__probability=True)
    return est


# --------------------------------------------------------------------------- small CNN
class SmallCNNClassifier:
    """3 conv blocks on 48x48 RGB, class-weighted cross-entropy, early stopping on a
    group-held-out 15 % of the *training* fold. Only augmentation: random +-4 px shift
    (no colour/brightness jitter, so robustness results stay comparable)."""

    def __init__(self, n_classes: int, seed: int, epochs: int, batch_size: int, lr: float, size: int):
        self.n_classes, self.seed, self.epochs = n_classes, seed, epochs
        self.batch_size, self.lr, self.size = batch_size, lr, size

    def _net(self):
        import torch.nn as nn

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        return nn.Sequential(block(3, 16), block(16, 32), block(32, 64),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, self.n_classes))

    def _tensor(self, X):
        import torch
        import torch.nn.functional as F
        t = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255
        t = F.interpolate(t, size=self.size, mode="area")
        return (t - 0.5) / 0.25

    def fit(self, X, y, groups):
        import torch
        import torch.nn.functional as F
        from sklearn.metrics import f1_score
        from sklearn.model_selection import GroupShuffleSplit

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=self.seed).split(X, y, groups))
        Xt, Xv = self._tensor(X[tr]), self._tensor(X[va])
        yt = torch.from_numpy(y[tr]).long()
        counts = np.bincount(y[tr], minlength=self.n_classes).astype(float)
        w = torch.tensor(len(tr) / (self.n_classes * np.maximum(counts, 1)), dtype=torch.float32)
        self.net = self._net()
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs *
                                                    int(np.ceil(len(tr) / self.batch_size)))
        best, best_state, self.history = -1, None, []
        t0 = time.perf_counter()
        for ep in range(self.epochs):
            self.net.train()
            perm = rng.permutation(len(tr))
            for i in range(0, len(tr), self.batch_size):
                idx = perm[i:i + self.batch_size]
                xb = Xt[idx]
                xb = F.pad(xb, (4, 4, 4, 4), mode="reflect")
                dx, dy = rng.integers(0, 9, 2)
                xb = xb[:, :, dy:dy + self.size, dx:dx + self.size]
                loss = F.cross_entropy(self.net(xb), yt[idx], weight=w)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
            f1 = f1_score(y[va], self._proba(Xv).argmax(1), average="macro")
            self.history.append(f1)
            if f1 > best:
                best, best_state = f1, copy.deepcopy(self.net.state_dict())
        self.net.load_state_dict(best_state)
        self.train_time_ = time.perf_counter() - t0
        return self

    def _proba(self, t):
        import torch
        self.net.eval()
        out = []
        with torch.inference_mode():
            for i in range(0, len(t), 512):
                out.append(torch.softmax(self.net(t[i:i + 512]), 1).numpy())
        return np.concatenate(out)

    def predict_proba(self, X):
        return self._proba(self._tensor(X))

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
