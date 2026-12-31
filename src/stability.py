"""Paired training seeds on the original fixed Dual C validation splits."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .dual_c import train_stage, predict
from .evaluation import choose_cut, evaluate

SPLIT_SEED = 2026
SEEDS = (2026, 3407, 7919)
CONFIGS = {"+Aug": ("+Aug", "GLT"),
           **{s: ("B Residual", s) for s in ("GLT", "LT", "GT", "GL", "G", "L", "T")}}
# Positive differences favor B or retaining the corresponding source.
CONTRASTS = {"B vs +Aug": ("GLT", "+Aug"), "Add G": ("GLT", "LT"),
             "Add L": ("GLT", "GT"), "Add T": ("GLT", "GL")}


def fixed_folds(y):
    outer = StratifiedKFold(5, shuffle=True, random_state=SPLIT_SEED)
    splits = []
    for f, (pool, out) in enumerate(outer.split(np.zeros(len(y)), y), 1):
        fit, monitor = train_test_split(pool, test_size=.2, stratify=y[pool],
                                        random_state=SPLIT_SEED + f)
        if not np.array_equal(np.sort(np.r_[fit, monitor, out]), np.arange(len(y))):
            raise ValueError("折内索引重复或不完整")
        splits.append((fit, monitor, out))
    return splits


def validate_seed(seed, splits, tiles, bank, X, y, *, configs=CONFIGS, backbone="Original",
                  guidance="Original", film=False):
    """Return only aggregates. No held-out Test inputs are accepted here."""
    scores = {s: np.full(len(y), np.nan) for s in configs}
    rows, curves = [], []
    for f, (fit, monitor, out) in enumerate(splits, 1):
        for name, (stage, sources) in configs.items():
            model, scaler, best, log = train_stage(
                stage, tiles, bank, X, y, fit, seed + f, monitor=monitor, sources=sources,
                backbone=backbone, guidance=guidance, film=film)
            p = predict(model, scaler, tiles, out, X)
            if not (np.isnan(scores[name][out]).all() and np.isfinite(p).all()):
                raise ValueError("折外预测重复或非有限")
            scores[name][out] = p
            rows.append((seed, name, f, best, len(log), roc_auc_score(y[out], p),
                         average_precision_score(y[out], p), log[best-1][-1]))
            if film:
                # Counterfactual on the same outer fold only. The late tabular
                # branch stays active. Never use this score to choose the cut.
                off = predict(model, scaler, tiles, out, X, use_film=False)
                rows[-1] += (roc_auc_score(y[out], off), average_precision_score(y[out], off),
                             float(np.mean(np.abs(p - off))))
            curves.extend((seed, name, f, *r) for r in log)
        print(f"{seed}  fold {f}   " + "   ".join(
            f"{r[1]} {r[5]:.3f}" for r in rows[-len(configs):]), flush=True)
    if not all(np.isfinite(p).all() for p in scores.values()):
        raise ValueError("存在未评分的训练样本")
    cols = ["Seed","Model","Fold","Best","Stop","AUC","AP","MinBCE"]
    if film:
        cols += ["OffAUC", "OffAP", "MeanAbsScoreChange"]
    folds = pd.DataFrame(rows, columns=cols)
    history = pd.DataFrame(curves, columns=["Seed","Model","Fold","Epoch","LR","Train","Monitor"])
    cv = folds.groupby(["Seed","Model"], sort=False, as_index=False).agg(
        AUC=("AUC","mean"), AP=("AP","mean"), FoldSD=("AUC","std"), Epochs=("Best","median"))
    cv["Epochs"] = cv.Epochs.astype(int)
    cv["Cut"] = [choose_cut(y, scores[s]) for s in cv.Model]
    return folds, history, cv


def paired_deltas(frame):
    """Subtract within seed (and fold where applicable), never across splits."""
    keys = ["Seed"] + (["Fold"] if "Fold" in frame else [])
    table = frame.pivot(index=keys, columns="Model", values=["AUC","AP"])
    rows = []
    for label, (a, b) in CONTRASTS.items():
        delta = table.xs(a, level="Model", axis=1) - table.xs(b, level="Model", axis=1)
        if delta.isna().any().any():
            raise ValueError("配对比较缺失")
        rows.append(delta.assign(Contrast=label).reset_index())
    return pd.concat(rows, ignore_index=True)[keys + ["Contrast","AUC","AP"]]


def refit_all(cv, tiles, bank, X, y, test_tiles, xt, yt, *, configs=CONFIGS, backbone="Original",
              guidance="Original", film=False):
    """Apply previously fixed epochs and thresholds to every configuration."""
    rows = []
    for r in cv.itertuples():
        stage, sources = configs[r.Model]
        model, scaler, _, _ = train_stage(stage, tiles, bank, X, y, np.arange(len(y)),
                                         r.Seed, epochs=r.Epochs, sources=sources, backbone=backbone,
                                         guidance=guidance, film=film)
        scores = predict(model, scaler, test_tiles, np.arange(len(xt)), xt)
        metrics, matrix = evaluate(yt, scores, r.Cut)
        rows.append(dict(Seed=r.Seed, Model=r.Model, **metrics,
                         **dict(zip(("TN","FP","FN","TP"), matrix.ravel()))))
        if r.Model == list(configs)[-1]:
            print(f"{r.Seed}  /  {len(configs)} refits complete", flush=True)
    return pd.DataFrame(rows)
