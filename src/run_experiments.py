"""One command: matrix -> table -> curves -> reproducibility checks -> results/.

Run from anywhere:

    python src/run_experiments.py

Writes `results/experiment_table.{csv,md}`, `results/results.json`, per-fold histories,
four plots and a log. Nothing is decided by hand in this file except the order in which it
is written; the decision column comes from the pre-registered rule in `experiments.py`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import FEATURES, TARGET, describe, load_tickets, split_time_ordered  # noqa: E402
from experiments import (ANCHOR, RULE, cross_validate, folds, lr_sweep, paired,
                         passes_rule, same_seed_twice, seed_spread, spec_table,  # noqa: E402
                         variants)
from preprocess import TabularPreprocessor  # noqa: E402
from train import (MLPClassifier, load_bundle, save_bundle, score)  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
LOG_PATH = RESULTS / "run.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.FileHandler(LOG_PATH, mode="w"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("day12")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def environment() -> dict:
    import matplotlib as mpl
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "matplotlib": mpl.__version__,
        "platform": platform.platform(),
        "processor": platform.machine(),
    }


def table_frame(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(records)[
        ["variant", "factor", "change", "parameters", "pr_auc_mean", "pr_auc_std",
         "delta_vs_anchor", "delta_std", "folds_positive", "best_epoch_mean",
         "updates_mean", "train_seconds_mean", "decision"]
    ]


def write_markdown(frame: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Day 12 experiment table",
        "",
        f"Rule, written before the run: {RULE}.",
        "",
        "| Variant | Factor | One change | Params | Dev PR-AUC | ± fold sd | vs anchor | Folds + | Best epoch | Updates | Seconds | Decision |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in frame.itertuples(index=False):
        change = str(row.change).replace("|", "/")
        lines.append(
            f"| `{row.variant}` | {row.factor} | {change} | {row.parameters} | "
            f"**{row.pr_auc_mean:.4f}** | {row.pr_auc_std:.4f} | "
            f"{row.delta_vs_anchor:+.4f} ±{row.delta_std:.4f} | "
            f"{int(row.folds_positive)}/3 | {row.best_epoch_mean:.1f} | "
            f"{int(row.updates_mean)} | {row.train_seconds_mean:.2f}s | {row.decision} |"
        )
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- plotting
def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, linewidth=0.6)


def plot_variant_curves(results: dict, path: Path) -> None:
    """Small multiples: every variant's train/validation loss on the last fold."""
    ids = list(results)
    ncols = 3
    nrows = int(np.ceil(len(ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.5, 2.7 * nrows), sharex=True)
    axes = axes.ravel()
    for ax, vid in zip(axes, ids):
        fold = results[vid]["folds"][-1]
        hist = fold["history"]
        epochs = hist["epoch"]
        ax.plot(epochs, hist["train_loss"], color="#1f77b4", lw=1.4, label="train")
        ax.plot(epochs, hist["val_loss"], color="#d62728", lw=1.4, label="validation")
        ax.axvline(fold["best_epoch"], color="black", ls=":", lw=1)
        ax.annotate(f"best {fold['best_epoch']}", (fold["best_epoch"], ax.get_ylim()[1]),
                    fontsize=6, xytext=(3, -8), textcoords="offset points")
        style(ax, f"{vid}  PR-AUC {fold['pr_auc']:.3f}", "epoch", "BCE + L2")
    for ax in axes[len(ids):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Training and validation loss per variant, final fold "
                 "(dotted line = best epoch kept by early stopping)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_batch_updates(results: dict, path: Path) -> None:
    """The batch-size result on two x-axes: epochs, then actual weight updates."""
    ids = ["D1_batch32", ANCHOR, "D2_batch512", "D10_batch512_lr4e-3"]
    labels = {"D1_batch32": "batch 32, lr 1e-3", ANCHOR: "batch 128, lr 1e-3",
              "D2_batch512": "batch 512, lr 1e-3", "D10_batch512_lr4e-3":
              "batch 512, lr 4e-3 (linear scaling)"}
    colors = {"D1_batch32": "#2ca02c", ANCHOR: "#1f77b4", "D2_batch512": "#d62728",
              "D10_batch512_lr4e-3": "#ff7f0e"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, key in zip(axes, ("epoch", "updates_total")):
        for vid in ids:
            if vid not in results:
                continue
            hist = results[vid]["folds"][-1]["history"]
            ax.plot(hist[key], hist["val_pr_auc"], lw=1.5, color=colors[vid],
                    label=labels[vid])
        style(ax, "validation PR-AUC vs " + ("epoch" if key == "epoch" else "parameter updates"),
              "epoch" if key == "epoch" else "weight updates", "validation PR-AUC")
        if key == "updates_total":
            ax.set_xscale("log")
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Is the large-batch loss a speed effect or a solution effect?", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lr_sweep(rows: list[dict], path: Path) -> None:
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    colors = {"adam": "#1f77b4", "momentum": "#2ca02c", "sgd": "#d62728"}
    for name, group in frame.groupby("optimizer"):
        group = group.sort_values("lr")
        axes[0].plot(group.lr, group.pr_auc, "o-", color=colors[name], label=name)
        axes[1].plot(group.lr, group.best_epoch, "o-", color=colors[name], label=name)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("learning rate", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, linewidth=0.6)
    axes[0].set_ylabel("validation PR-AUC", fontsize=8)
    axes[1].set_ylabel("best epoch", fontsize=8)
    axes[0].set_title("Score vs learning rate (final fold only)", fontsize=9, loc="left")
    axes[1].set_title("Where the run peaks", fontsize=9, loc="left")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Learning-rate sensitivity: too high peaks early, too low is still climbing",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gap_vs_epoch(results: dict, path: Path) -> None:
    """Overfitting is a gap; underfitting is a model that never got a gap."""
    offsets = {"D9_no_shuffle": (-46, 6), "D0_anchor": (8, -14),
               "D3_sgd_lr0.1": (-64, 4), "D2_batch512": (-18, 14),
               "D7_dropout_0.2": (-84, 2), "D6_adam_lr1e-4": (-40, 8),
               "D5_adam_lr1e-2": (6, 6), "D1_batch32": (6, 4)}
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for vid, result in results.items():
        best_epochs = np.mean([f["best_epoch"] for f in result["folds"]])
        gaps = np.mean([f["gap_loss"] for f in result["folds"]])
        score = result["pr_auc_mean"]
        if vid == "D6_adam_lr1e-4":
            color = "#d62728"          # smallest gap, worst score: underfit, not healthy
        elif vid == ANCHOR:
            color = "black"
        else:
            color = "#1f77b4"
        ax.scatter(best_epochs, gaps, s=40, color=color, zorder=3)
        ax.annotate(f"{vid}\n{score:.3f}", (best_epochs, gaps), fontsize=6,
                    xytext=offsets.get(vid, (6, 4)), textcoords="offset points")
    ax.set_xlim(18, 132)
    ax.set_ylim(0.032, 0.118)
    ax.set_xlabel("mean best epoch (where validation loss turned)")
    ax.set_ylabel("mean validation - training loss at that epoch")
    ax.set_title("Gap at the best epoch vs when it peaked (mean of 3 folds, "
                 "label = PR-AUC)", fontsize=9, loc="left")
    ax.grid(alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------- main
def main() -> None:
    started = time.perf_counter()
    log.info("Day 12 training experiments")

    tickets_path = ROOT / "data" / "tickets.csv"
    frame = load_tickets(tickets_path)
    train, val, test = split_time_ordered(frame)
    dev = pd.concat([train, val]).reset_index(drop=True)
    log.info("rows=%d dev=%d test=%d breach_rate=%.3f", len(frame), len(dev), len(test),
             frame[TARGET].mean())
    log.info("test block starts %s, not touched today", test.created_at.min().date())

    # ---------------------------------------------------------------- matrix
    factories = variants()
    results = {}
    records = []
    for vid, factory in factories.items():
        spec = next(s for s in spec_table() if s["id"] == vid)
        log.info("running %-22s %s", vid, spec["change"])
        result = cross_validate(factory, dev)
        result["factor"] = spec["factor"]
        result["change"] = spec["change"]
        results[vid] = result
        records.append({
            "variant": vid,
            "factor": spec["factor"],
            "change": spec["change"],
            "parameters": result["folds"][0]["summary"]["parameters"],
            "pr_auc_mean": result["pr_auc_mean"],
            "pr_auc_std": result["pr_auc_std"],
            "best_epoch_mean": result["best_epoch_mean"],
            "updates_mean": result["updates_mean"],
            "train_seconds_mean": result["train_seconds_mean"],
        })

    anchor_scores = np.array(results[ANCHOR]["pr_auc"])
    for record in records:
        deltas = np.array(results[record["variant"]]["pr_auc"]) - anchor_scores
        stats = paired(deltas)
        if record["variant"] == ANCHOR:
            record["delta_vs_anchor"] = 0.0
            record["delta_std"] = 0.0
            record["folds_positive"] = 0
            record["decision"] = "reference"
        else:
            passed, why = passes_rule(stats)
            record["delta_vs_anchor"] = stats["mean"]
            record["delta_std"] = stats["std"]
            record["folds_positive"] = stats["positive"]
            record["decision"] = ("kept" if passed else "rejected") + f" - {why}"

    table = table_frame(records)
    table.to_csv(RESULTS / "experiment_table.csv", index=False)
    write_markdown(table, RESULTS / "experiment_table.md")

    # ---------------------------------------------------------------- curves
    log.info("plotting")
    plot_variant_curves(results, RESULTS / "curves_by_variant.png")
    plot_batch_updates(results, RESULTS / "batch_size_updates.png")
    plot_gap_vs_epoch(results, RESULTS / "gap_vs_epoch.png")

    histories = {
        vid: {str(f["fold"]): {k: v for k, v in f["history"].items()} for f in res["folds"]}
        for vid, res in results.items()
    }
    (RESULTS / "histories.json").write_text(json.dumps(histories, indent=1))
    for vid, res in results.items():
        for fold in res["folds"]:
            fold.pop("history", None)

    # ------------------------------------------------------------ sensitivity
    log.info("learning-rate sweep (final fold only)")
    sweep_rows = lr_sweep(dev)
    pd.DataFrame(sweep_rows).to_csv(RESULTS / "learning_rate_sweep.csv", index=False)
    plot_lr_sweep(sweep_rows, RESULTS / "lr_sweep.png")

    # --------------------------------------------------------- reproducibility
    log.info("reproducibility checks")
    repeat = same_seed_twice(dev)
    log.info("same seed twice: parameters identical=%s, max prob diff=%.3g",
             repeat["parameters_identical"], repeat["max_abs_probability_diff"])
    if not repeat["parameters_identical"] or repeat["max_abs_probability_diff"] != 0.0:
        raise SystemExit("reproducibility check failed: same seed produced a different model")

    seeds = seed_spread(dev)
    pd.DataFrame(seeds).to_csv(RESULTS / "seed_spread.csv", index=False)

    # Checkpoint round-trip on the anchor, final fold.
    tr, va = folds(dev)[-1]
    fold_train, fold_val = dev.iloc[tr], dev.iloc[va]
    pre = TabularPreprocessor(scale=True).fit(fold_train[FEATURES])
    Xtr = pre.transform(fold_train[FEATURES])
    Xva = pre.transform(fold_val[FEATURES])
    ytr = fold_train[TARGET].to_numpy()
    yva = fold_val[TARGET].to_numpy()
    anchor = MLPClassifier().fit(Xtr, ytr, Xva, yva)
    save_bundle(RESULTS / "anchor_checkpoint.npz", anchor, pre, 0.5,
                extra={"variant": ANCHOR, "fold": 2})
    reloaded = load_bundle(RESULTS / "anchor_checkpoint.npz")
    before = anchor.predict_proba(Xva)
    after = reloaded.predict_proba(fold_val[FEATURES])
    roundtrip_diff = float(np.max(np.abs(before - after)))
    log.info("checkpoint round-trip: max probability difference=%.3g", roundtrip_diff)
    if roundtrip_diff != 0.0:
        raise SystemExit("checkpoint round-trip changed predictions")

    # The history row for the best epoch and the restored model must agree.
    reused = score(yva, before[:, 1])
    history_row = results[ANCHOR]["folds"][-1]
    consistency = {
        "history_best_val_pr_auc": history_row["best_val_pr_auc_at_epoch"],
        "rescored_pr_auc": reused["pr_auc"],
        "history_best_epoch": history_row["best_epoch"],
        "model_best_epoch": anchor.best_epoch_,
        "history_best_val_loss": history_row["best_val_loss"],
        "model_best_val_loss": round(float(anchor.best_val_loss_), 4),
    }
    if abs(consistency["history_best_val_pr_auc"] - consistency["rescored_pr_auc"]) > 5e-4:
        log.warning("best-epoch history and restored model disagree: %s", consistency)

    environment_info = environment()
    payload = {
        "day": 12,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "rule": RULE,
        "anchor": ANCHOR,
        "data": {
            "path": "data/tickets.csv",
            "sha256": sha256(tickets_path),
            "describe": describe(frame),
            "split": {
                "dev_rows": int(len(dev)),
                "test_rows": int(len(test)),
                "test_start": str(test.created_at.min().date()),
            },
            "folds": [
                {
                    "fold": k,
                    "train_rows": [int(dev.iloc[tr].index.min()), int(dev.iloc[tr].index.max())],
                    "val_rows": [int(dev.iloc[va].index.min()), int(dev.iloc[va].index.max())],
                    "train_span": [str(dev.iloc[tr].created_at.min().date()),
                                   str(dev.iloc[tr].created_at.max().date())],
                    "val_span": [str(dev.iloc[va].created_at.min().date()),
                                 str(dev.iloc[va].created_at.max().date())],
                }
                for k, (tr, va) in enumerate(folds(dev))
            ],
        },
        "environment": environment_info,
        "specs": spec_table(),
        "experiments": {
            vid: {
                "factor": res["factor"],
                "change": res["change"],
                "config": res["folds"][0]["summary"]["config"],
                "pr_auc": res["pr_auc"],
                "pr_auc_mean": res["pr_auc_mean"],
                "pr_auc_std": res["pr_auc_std"],
                "roc_auc_mean": res["roc_auc_mean"],
                "log_loss_mean": res["log_loss_mean"],
                "f1_mean": res["f1_mean"],
                "best_epoch_mean": res["best_epoch_mean"],
                "stopped_epoch_mean": res["stopped_epoch_mean"],
                "updates_mean": res["updates_mean"],
                "train_seconds_mean": res["train_seconds_mean"],
                "gap_loss_mean": res["gap_loss_mean"],
                "gap_pr_auc_mean": res["gap_pr_auc_mean"],
                "folds": res["folds"],
            }
            for vid, res in results.items()
        },
        "reproducibility": {
            "same_seed_twice": repeat,
            "seed_spread": seeds,
            "checkpoint_roundtrip": {
                "path": "results/anchor_checkpoint.npz",
                "max_abs_probability_diff": roundtrip_diff,
                "threshold": 0.5,
                "rescored": reused,
            },
            "best_epoch_consistency": consistency,
        },
        "timing": {"total_seconds": round(time.perf_counter() - started, 2)},
    }
    (RESULTS / "results.json").write_text(json.dumps(payload, indent=1, default=str))

    # ---------------------------------------------------------------- console
    print()
    print(table.to_string(index=False))
    print()
    print(f"same seed twice: identical weights={repeat['parameters_identical']}, "
          f"max prob diff={repeat['max_abs_probability_diff']:.3g}")
    print("seed spread (fold 2):", [(s["seed"], s["pr_auc"]) for s in seeds])
    print(f"checkpoint round-trip max diff: {roundtrip_diff:.3g}")
    print(f"total: {time.perf_counter() - started:.1f}s -> results/")
    log.info("done in %.1fs", time.perf_counter() - started)


if __name__ == "__main__":
    main()
