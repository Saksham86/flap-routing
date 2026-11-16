"""Paired (downgrade-loss) estimators.

The routing decision between the unpruned model v0 and a cheaper variant k depends on the DIFFERENCE between them on
this query, not on how hard the query is in general (both variants tend to fail on the same queries). So instead of
estimating each variant's success separately, these estimators predict, for every variant k,

    d_k(q) = s_0(q) - s_k(q)        (d_0 = 0)

where s_v(q) is the probability variant v assigns to the gold option under the task's primary normalisation (a soft,
much less noisy version of the 0/1 outcome on 2-4-option tasks), or the 0/1 outcome where no soft score exists
(generation). The router then scores variant k by  -d_hat_k(q) - lambda * c_tilde_k(q).

No estimator here reads the task id at inference time except PairedPrior(use_task_id=True), the task-oracle reference.
The task labels of the TRAIN split are used as training targets for a task classifier: at inference the task is
inferred from the query text.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import Features


def soft_targets(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Per-variant soft score: S where defined (multiple choice), else the 0/1 outcome."""
    Y, S = np.asarray(Y, dtype=float), np.asarray(S, dtype=float)
    if Y.shape != S.shape:
        raise ValueError(f"Y {Y.shape} and S {S.shape} differ")
    return np.where(np.isnan(S), Y, S)


def paired_targets(s: np.ndarray) -> np.ndarray:
    """d[:, k] = s[:, 0] - s[:, k]: the expected loss of answering with variant k instead of v0."""
    s = np.asarray(s, dtype=float)
    return s[:, :1] - s


def scores(D_hat: np.ndarray) -> np.ndarray:
    """Router scores from predicted downgrade losses (higher = better); column 0 (v0) is 0."""
    out = -np.asarray(D_hat, dtype=float).copy()
    out[:, 0] = 0.0
    return out


class PairedPrior:
    """Per-task mean of d (train), smoothed towards the overall mean with `alpha` pseudo-queries.
    use_task_id=False (default): the task is inferred from the text by a logistic-regression classifier, and the
    prediction is the posterior-weighted mean  sum_t P(t | q) * mean_t(d).  use_task_id=True reads the true task id
    (the task-oracle reference)."""

    def __init__(self, use_task_id: bool = False, alpha: float = 1.0, C: float = 1.0, seed: int = 0):
        self.use_task_id, self.alpha, self.C, self.seed = use_task_id, alpha, C, seed

    def fit(self, f: Features, D: np.ndarray) -> "PairedPrior":
        D = np.asarray(D, dtype=float)
        self.global_ = D.mean(axis=0)
        self.classes_ = np.unique(f.task)
        self.table_ = np.vstack([(D[f.task == t].sum(axis=0) + self.alpha * self.global_) / ((f.task == t).sum() + self.alpha)
                                 for t in self.classes_])
        if not self.use_task_id:
            if len(self.classes_) == 1:
                self.clf_ = None
            else:
                self.clf_ = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=3000, random_state=self.seed))
                self.clf_.fit(f.dense, f.task)
        return self

    def task_posterior(self, f: Features) -> np.ndarray:
        if self.use_task_id:
            return (f.task[:, None] == self.classes_[None, :]).astype(float)
        if self.clf_ is None:
            return np.ones((len(f), 1))
        proba = self.clf_.predict_proba(f.dense)
        order = [list(self.clf_.classes_).index(c) for c in self.classes_]
        return proba[:, order]

    def predict(self, f: Features) -> np.ndarray:
        post = self.task_posterior(f)
        known = post.sum(axis=1, keepdims=True)
        # a true task id never seen in training gets the global mean
        return post @ self.table_ + (1.0 - known) * self.global_

    def task_accuracy(self, f: Features) -> float:
        return float((self.classes_[self.task_posterior(f).argmax(axis=1)] == f.task).mean())


class PairedHier:
    """PairedPrior (inferred task) + a ridge model of the per-query residual d - prior.
    ridge_alpha=None disables the residual (= PairedPrior). The prior is fitted on train; the residual is fitted on
    the train residuals of that prior."""

    def __init__(self, ridge_alpha: float | None = 100.0, prior_alpha: float = 1.0, C: float = 1.0, seed: int = 0):
        self.ridge_alpha, self.prior_alpha, self.C, self.seed = ridge_alpha, prior_alpha, C, seed

    def fit(self, f: Features, D: np.ndarray) -> "PairedHier":
        D = np.asarray(D, dtype=float)
        self.prior_ = PairedPrior(False, self.prior_alpha, self.C, self.seed).fit(f, D)
        self.ridge_ = None
        if self.ridge_alpha is not None:
            R = D[:, 1:] - self.prior_.predict(f)[:, 1:]
            self.ridge_ = make_pipeline(StandardScaler(), Ridge(alpha=self.ridge_alpha)).fit(f.dense, R)
        return self

    def predict(self, f: Features) -> np.ndarray:
        out = self.prior_.predict(f)
        if self.ridge_ is not None:
            out[:, 1:] += self.ridge_.predict(f.dense).reshape(len(f), -1)
        return out


class PairedKNN:
    """Mean d over the k most similar training queries (cosine on the unit-norm embedding), shrunk towards the
    inferred-task prior with `shrink` pseudo-neighbours."""

    def __init__(self, k: int = 50, shrink: float = 10.0, C: float = 1.0, seed: int = 0):
        self.k, self.shrink, self.C, self.seed = k, shrink, C, seed

    def fit(self, f: Features, D: np.ndarray) -> "PairedKNN":
        self.X_, self.D_ = f.embedding.astype(np.float32), np.asarray(D, dtype=np.float32)
        self.prior_ = PairedPrior(False, 1.0, self.C, self.seed).fit(f, D)
        return self

    def predict(self, f: Features) -> np.ndarray:
        k = min(self.k, len(self.X_))
        prior = self.prior_.predict(f)
        out = []
        for start in range(0, len(f), 512):
            sim = f.embedding[start:start + 512].astype(np.float32) @ self.X_.T
            nn = np.argpartition(-sim, k - 1, axis=1)[:, :k]
            out.append((self.D_[nn].sum(axis=1) + self.shrink * prior[start:start + 512]) / (k + self.shrink))
        return np.vstack(out)


def mse(D_hat: np.ndarray, D: np.ndarray) -> float:
    """Mean squared error over the cheaper variants (column 0 is 0 by definition)."""
    return float(((np.asarray(D_hat)[:, 1:] - np.asarray(D)[:, 1:]) ** 2).mean())
