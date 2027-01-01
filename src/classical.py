"""Traditional baselines paired with fixed Dual C outer folds."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .evaluation import choose_cut, evaluate, orient_clusters

MODELS = ("K-means", "SVM", "Random forest")


def score_models(x, y, query, seed):
    """Fit only on x and y. Scores increase towards CVST."""
    scaler = StandardScaler().fit(x)
    train, target = scaler.transform(x), scaler.transform(query)
    with threadpool_limits(limits=1):
        km = KMeans(2, n_init=30, random_state=seed).fit(train)
        pos = orient_clusters(km.labels_, y)
        distances = km.transform(target)
    svm = SVC(kernel="rbf", C=1, class_weight="balanced", random_state=seed)
    forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                    class_weight="balanced_subsample", n_jobs=1,
                                    random_state=seed)
    return {
        "K-means": distances[:, 1-pos] / distances.sum(axis=1).clip(min=1e-12),
        "SVM": expit(svm.fit(train, y).decision_function(target)),
        "Random forest": forest.fit(train, y).predict_proba(target)[:, 1],
    }


def validate_classical(x, y, splits, seed, *, fit_only=False):
    """Validate with all outer training rows or just the neural fitting subset."""
    scores = {name: np.full(len(y), np.nan) for name in MODELS}
    rows = []
    for fold, (fit, monitor, out) in enumerate(splits, 1):
        if not np.array_equal(np.sort(np.r_[fit, monitor, out]), np.arange(len(y))):
            raise ValueError("折内索引重复或不完整")
        # Preserve the original row order for the 160-case comparison.
        train = fit if fit_only else np.sort(np.r_[fit, monitor])
        if not np.isnan(scores[MODELS[0]][out]).all():
            raise ValueError("折外样本重复评分")
        pred = score_models(x[train], y[train], x[out], seed + fold)
        for name in MODELS:
            p = pred[name]
            scores[name][out] = p
            rows.append((seed, name, fold, len(train), roc_auc_score(y[out], p),
                         average_precision_score(y[out], p)))
    if not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError("折外评分不完整")
    folds = pd.DataFrame(rows, columns=["Seed", "Model", "Fold", "FitN", "AUC", "AP"])
    cv = folds.groupby(["Seed", "Model", "FitN"], sort=False, as_index=False).agg(
        AUC=("AUC", "mean"), AP=("AP", "mean"), FoldSD=("AUC", "std"))
    cv["Cut"] = [.5 if name == "K-means" else choose_cut(y, scores[name]) for name in cv.Model]
    return folds, cv


def refit_classical(cv, x, y, xt, yt):
    """Refit each seed once per model. Use only the original outer CV thresholds."""
    rows = []
    for seed, group in cv.groupby("Seed", sort=False):
        if set(group.Model) != set(MODELS) or len(group) != len(MODELS) or not (
                group.FitN == len(y) * 4 / 5).all():
            raise ValueError("全量重训需要完整且唯一的外层五折阈值")
        predictions = score_models(x, y, xt, int(seed))
        for r in group.itertuples():
            metrics, matrix = evaluate(yt, predictions[r.Model], r.Cut)
            rows.append(dict(Seed=seed, Model=r.Model, **metrics,
                             **dict(zip(("TN", "FP", "FN", "TP"), matrix.ravel()))))
    return pd.DataFrame(rows)
