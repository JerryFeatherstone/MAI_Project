"""Binary metrics and training-only decisions. Higher scores always mean CVST."""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)


def orient_clusters(cluster, y):
    # Select the permutation with higher balanced accuracy in the fit partition.
    return int(cluster[y == 1].mean() >= cluster[y == 0].mean())


def choose_cut(y, score):
    """Youden's J with a deterministic tie break near the neutral score."""
    fpr, tpr, cuts = roc_curve(y, score, drop_intermediate=False)
    valid = np.isfinite(cuts)
    best = np.isclose(tpr - fpr, (tpr - fpr)[valid].max()) & valid
    return cuts[best][np.argmin(np.abs(cuts[best] - .5))]


def evaluate(y, score, cut):
    pred = (score >= cut).astype(int)
    mat = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = mat.ravel()
    rec, spec = tp / (tp + fn), tn / (tn + fp)
    return dict(AUC=roc_auc_score(y, score), AP=average_precision_score(y, score),
                BAcc=(rec + spec)/2, Accuracy=(tn + tp)/len(y),
                Recall=rec, Specificity=spec, F1=f1_score(y, pred, zero_division=0)), mat


def bootstrap_auc(y, score, seed, draws=2000):
    """Percentile interval conditional on the fitted model and class sizes."""
    rng = np.random.default_rng(seed)
    pos, neg = score[y == 1], score[y == 0]
    a = rng.choice(pos, (draws, len(pos)))
    b = rng.choice(neg, (draws, len(neg)))
    ranks = rankdata(np.column_stack([a, b]), method="average", axis=1)
    n = len(pos)
    auc = (ranks[:, :n].sum(axis=1) - n * (n + 1) / 2) / (n * len(neg))
    return np.quantile(auc, [.025, .975])
