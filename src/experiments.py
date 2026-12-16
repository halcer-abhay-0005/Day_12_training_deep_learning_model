"""The Day 12 experiment matrix on the Day 11 network.

One fold definition for every variant, preprocessing fitted inside each fold, one change
per row of the table. The anchor is Day 11's selected configuration retrained here, so the
deltas in this table are between runs made today, on this machine, with one seed policy -
not comparisons against numbers copied out of yesterday's report.

`cross_validate` keeps the per-epoch history for every fold, which is what Task C needs:
runtime and metrics are on one row, but "why" is in the curves.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import TimeSeriesSplit

from data import FEATURES, TARGET
from preprocess import TabularPreprocessor
from train import MLPClassifier, score

N_SPLITS = 3
SEED = 42

RULE = (
    "mean paired PR-AUC gain over the anchor is larger than the std of the fold deltas, "
    "and the gain is positive in >= 2/3 folds"
)

# The anchor is Day 11's frozen choice. Everything else changes one field.
ANCHOR = "D0_anchor"

VARIANTS = [
    {
        "id": ANCHOR,
        "factor": "reference",
        "change": "Day 11 selected config (adam 1e-3, batch 128, L2 1e-2, patience 12)",
        "config": {},
    },
    {
        "id": "D1_batch32",
        "factor": "batch size",
        "change": "batch 32 instead of 128 (112 updates/epoch on the largest fold)",
        "config": {"batch_size": 32},
    },
    {
        "id": "D2_batch512",
        "factor": "batch size",
        "change": "batch 512 instead of 128 (7 updates/epoch on the largest fold)",
        "config": {"batch_size": 512},
    },
    {
        "id": "D3_sgd_lr0.1",
        "factor": "optimiser",
        "change": "plain SGD lr=0.1 instead of Adam",
        "config": {"optimizer": "sgd", "lr": 0.1},
    },
    {
        "id": "D4_momentum_lr0.05",
        "factor": "optimiser",
        "change": "SGD with momentum 0.9, lr=0.05 instead of Adam",
        "config": {"optimizer": "momentum", "lr": 0.05, "momentum": 0.9},
    },
    {
        "id": "D5_adam_lr1e-2",
        "factor": "learning rate",
        "change": "Adam lr=1e-2 (10x the anchor)",
        "config": {"lr": 1e-2},
    },
    {
        "id": "D6_adam_lr1e-4",
        "factor": "learning rate",
        "change": "Adam lr=1e-4 (10x below the anchor)",
        "config": {"lr": 1e-4},
    },
    {
        "id": "D7_dropout_0.2",
        "factor": "generalisation",
        "change": "inverted dropout, keep_prob 0.8, no other change",
        "config": {"keep_prob": 0.8},
    },
    {
        "id": "D8_no_early_stop",
        "factor": "generalisation",
        "change": "no early stopping, fixed 60 epochs, no best-epoch restore",
        "config": {"early_stopping": False, "epochs": 60},
    },
    {
        "id": "D9_no_shuffle",
        "factor": "training control",
        "change": "batches in file order every epoch (chronological, no permutation)",
        "config": {"shuffle": False},
    },
    {
        "id": "D10_batch512_lr4e-3",
        "factor": "batch size x lr",
        "change": "batch 512 with lr 4e-3, the linear-scaling guess for 4x the batch",
        "config": {"batch_size": 512, "lr": 4e-3},
    },
]


def make_mlp(**config):
    config.setdefault("seed", SEED)
    return lambda: MLPClassifier(**config)


def variants(seed: int = SEED) -> dict[str, callable]:
    """Variant id -> factory, with the seed pinned so the table is a record."""
    out = {}
    for spec in VARIANTS:
        config = {**spec["config"], "seed": seed}
        out[spec["id"]] = make_mlp(**config)
    return out


def spec_table() -> list[dict]:
    return [{"id": s["id"], "factor": s["factor"], "change": s["change"],
             "config": s["config"]} for s in VARIANTS]


def folds(dev, n_splits: int = N_SPLITS):
    return list(TimeSeriesSplit(n_splits=n_splits).split(dev))


def cross_validate(factory, dev, keep_history: bool = True) -> dict:
    """Fit one variant on each expanding fold and score the next block."""
    per_fold = []
    for k, (tr, va) in enumerate(folds(dev)):
        train, val = dev.iloc[tr], dev.iloc[va]
        pre = TabularPreprocessor(scale=True).fit(train[FEATURES])
        Xtr = pre.transform(train[FEATURES])
        Xva = pre.transform(val[FEATURES])
        ytr, yva = train[TARGET].to_numpy(), val[TARGET].to_numpy()

        model = factory().fit(Xtr, ytr, Xva, yva)
        prob = model.predict_proba(Xva)[:, 1]
        s = score(yva, prob)
        summary = model.summary()
        s["summary"] = summary
        s.update({
            "fold": k,
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "best_epoch": summary["best_epoch"],
            "stopped_epoch": summary["stopped_epoch"],
            "updates": summary["updates"],
            "train_seconds": summary["train_seconds"],
            "best_train_loss": summary["best_train_loss"],
            "best_val_loss": summary["best_val_loss"],
            "best_train_pr_auc": summary["best_train_pr_auc"],
            "best_val_pr_auc_at_epoch": summary["best_val_pr_auc"],
            "gap_loss": round(summary["best_val_loss"] - summary["best_train_loss"], 4),
            "gap_pr_auc": round(summary["best_train_pr_auc"] - summary["best_val_pr_auc"], 4),
        })
        if keep_history:
            s["history"] = model.history_
        per_fold.append(s)

    def mean(key):
        return round(float(np.mean([f[key] for f in per_fold])), 4)

    def spread(key):
        values = [f[key] for f in per_fold]
        return round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else 0.0

    return {
        "pr_auc": [f["pr_auc"] for f in per_fold],
        "pr_auc_mean": mean("pr_auc"),
        "pr_auc_std": spread("pr_auc"),
        "roc_auc_mean": mean("roc_auc"),
        "log_loss_mean": mean("log_loss"),
        "f1_mean": mean("f1"),
        "best_epoch_mean": mean("best_epoch"),
        "stopped_epoch_mean": mean("stopped_epoch"),
        "updates_mean": mean("updates"),
        "train_seconds_mean": mean("train_seconds"),
        "gap_loss_mean": mean("gap_loss"),
        "gap_pr_auc_mean": mean("gap_pr_auc"),
        "folds": per_fold,
        "summary": per_fold[-1].get("summary", {}),
    }


def paired(delta) -> dict:
    delta = np.asarray(delta, dtype=float)
    return {
        "mean": round(float(delta.mean()), 4),
        "std": round(float(delta.std(ddof=1)), 4) if len(delta) > 1 else 0.0,
        "positive": int((delta > 0).sum()),
        "n": int(len(delta)),
        "per_fold": [round(float(x), 4) for x in delta],
    }


def passes_rule(stats: dict) -> tuple[bool, str]:
    if stats["mean"] <= 0:
        return False, f"mean change {stats['mean']:+.4f} is not positive"
    if stats["mean"] <= stats["std"]:
        return False, "gain smaller than fold-to-fold spread"
    if stats["positive"] < 2:
        return False, f"positive in only {stats['positive']}/3 folds"
    return True, "mean gain clears the fold spread in >=2/3 folds"


def lr_sweep(dev, fold_index: int = 2, lr_grid: dict | None = None) -> list[dict]:
    """Learning-rate sensitivity on one fold, clearly labelled as one fold.

    The grid is coarse on purpose: the question is the shape of the response (does it
    break at the top, does it crawl at the bottom), not the third significant figure.
    """
    grid = lr_grid or {
        "adam": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
        "sgd": [0.01, 0.03, 0.1, 0.3],
        "momentum": [0.01, 0.03, 0.1, 0.3],
    }
    tr, va = folds(dev)[fold_index]
    train, val = dev.iloc[tr], dev.iloc[va]
    pre = TabularPreprocessor(scale=True).fit(train[FEATURES])
    Xtr, Xva = pre.transform(train[FEATURES]), pre.transform(val[FEATURES])
    ytr, yva = train[TARGET].to_numpy(), val[TARGET].to_numpy()

    rows = []
    for optimizer, lrs in grid.items():
        for lr in lrs:
            model = MLPClassifier(optimizer=optimizer, lr=lr, seed=SEED)
            model.fit(Xtr, ytr, Xva, yva)
            prob = model.predict_proba(Xva)[:, 1]
            s = score(yva, prob)
            last = model.history_["val_loss"][-10:]
            rows.append({
                "optimizer": optimizer,
                "lr": lr,
                "pr_auc": s["pr_auc"],
                "roc_auc": s["roc_auc"],
                "log_loss": s["log_loss"],
                "best_epoch": model.best_epoch_,
                "stopped_epoch": model.stopped_epoch_,
                "updates": model.n_updates_,
                "train_seconds": model.train_seconds_,
                "final_grad_norm": round(float(model.history_["grad_norm"][-1]), 4),
                # volatile tails and very high gradient norms are the fingerprints of
                # a learning rate that is too large.
                "val_loss_volatility": round(float(np.mean(np.abs(np.diff(last)))), 4),
            })
    return rows


def same_seed_twice(dev, fold_index: int = 2) -> dict:
    """Two fits, same seed, same fold: identical weights or the run is not repeatable."""
    tr, va = folds(dev)[fold_index]
    train, val = dev.iloc[tr], dev.iloc[va]
    pre = TabularPreprocessor(scale=True).fit(train[FEATURES])
    Xtr, Xva = pre.transform(train[FEATURES]), pre.transform(val[FEATURES])
    ytr, yva = train[TARGET].to_numpy(), val[TARGET].to_numpy()

    first = MLPClassifier(seed=SEED).fit(Xtr, ytr, Xva, yva)
    second = MLPClassifier(seed=SEED).fit(Xtr, ytr, Xva, yva)
    p1 = first.predict_proba(Xva)[:, 1]
    p2 = second.predict_proba(Xva)[:, 1]
    parameters_identical = all(
        np.array_equal(first.params_[k], second.params_[k]) for k in first.params_
    )
    return {
        "fold": fold_index,
        "parameters_identical": bool(parameters_identical),
        "max_abs_probability_diff": float(np.max(np.abs(p1 - p2))),
        "best_epochs": [first.best_epoch_, second.best_epoch_],
        "updates": [first.n_updates_, second.n_updates_],
        "pr_auc": [score(yva, p1)["pr_auc"], score(yva, p2)["pr_auc"]],
    }


def seed_spread(dev, seeds=(42, 43, 44), fold_index: int = 2) -> list[dict]:
    """Same config, different initialisation and batch order."""
    tr, va = folds(dev)[fold_index]
    train, val = dev.iloc[tr], dev.iloc[va]
    pre = TabularPreprocessor(scale=True).fit(train[FEATURES])
    Xtr, Xva = pre.transform(train[FEATURES]), pre.transform(val[FEATURES])
    ytr, yva = train[TARGET].to_numpy(), val[TARGET].to_numpy()

    rows = []
    for seed in seeds:
        model = MLPClassifier(seed=seed).fit(Xtr, ytr, Xva, yva)
        prob = model.predict_proba(Xva)[:, 1]
        s = score(yva, prob)
        rows.append({"seed": seed, "pr_auc": s["pr_auc"], "roc_auc": s["roc_auc"],
                     "log_loss": s["log_loss"], "best_epoch": model.best_epoch_,
                     "train_seconds": model.train_seconds_})
    return rows
