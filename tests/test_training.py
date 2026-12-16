"""Tests for the Day 12 training controls.

Most of these exist because the experiment table is only worth reading if the loop it came
from is verified. The ones that would catch a real mistake:

* `test_plain_sgd_step_is_exactly_lr_times_gradient` - the reference every optimiser story
  is compared against;
* `test_momentum_buffer_follows_the_pytorch_convention` - a two-step hand calculation, so
  momentum cannot be silently off by a factor of `(1 - beta)`;
* `test_validation_rows_do_not_change_the_fitted_weights` - proves the validation block is
  a scoring signal, not sneaking into training;
* `test_same_seed_reproduces_identical_parameters` - the reproducibility claim in the README.

The rest are cheap guards for shapes, bookkeeping and the decision rule.
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

from data import FEATURES, TARGET, clean, load_tickets, make_tickets, split_time_ordered
from experiments import (ANCHOR, VARIANTS, cross_validate, folds, lr_sweep, make_mlp,
                         paired, passes_rule, same_seed_twice, seed_spread, variants)
from nn import (bce_loss, forward, gradient_check, init_params, l2_penalty,
                make_optimizer, n_parameters)
from preprocess import TabularPreprocessor
from train import MLPClassifier, load_bundle, save_bundle, score

SEED = 42


# -------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def dev_block():
    tickets = clean(make_tickets(n=900, seed=SEED))
    train, val, _ = split_time_ordered(tickets, val_frac=0.2, test_frac=0.2)
    dev = pd.concat([train, val]).reset_index(drop=True)
    pre = TabularPreprocessor().fit(dev[FEATURES])
    X = pre.transform(dev[FEATURES])
    y = dev[TARGET].to_numpy()
    train_part, val_part = folds(dev)[-1]
    return {
        "frame": dev,
        "X": X,
        "y": y,
        "Xtr": X[train_part], "ytr": y[train_part],
        "Xva": X[val_part], "yva": y[val_part],
        "pre": pre,
    }


def toy(seed: int = 0, n: int = 240, d: int = 4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    logits = 1.4 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * rng.normal(size=n)
    y = (logits > 0).astype(float)
    return X, y


# ------------------------------------------------------------------------ optimisers
def test_plain_sgd_step_is_exactly_lr_times_gradient():
    params = init_params([3, 5, 1], seed=1)
    grads = {k: np.full_like(v, 0.5) for k, v in params.items()}
    before = {k: v.copy() for k, v in params.items()}
    make_optimizer(params, "sgd", lr=0.2).step(params, grads)
    for key in params:
        assert np.allclose(params[key], before[key] - 0.2 * 0.5, atol=0, rtol=0)


def test_momentum_buffer_follows_the_pytorch_convention():
    """Two steps by hand: buf = 0.9*buf + g; w -= lr*buf."""
    params = {"W1": np.array([[1.0]])}
    opt = make_optimizer(params, "momentum", lr=0.1, momentum=0.9)
    grads = {"W1": np.array([[2.0]])}
    opt.step(params, grads)
    assert params["W1"][0, 0] == pytest.approx(1.0 - 0.1 * 2.0)
    opt.step(params, grads)
    # buf is now 0.9*2 + 2 = 3.8, so the second step moves 0.38 instead of 0.2.
    assert params["W1"][0, 0] == pytest.approx(0.8 - 0.1 * 3.8)


def test_momentum_zero_is_plain_sgd():
    a = init_params([2, 3, 1], seed=3)
    b = {k: v.copy() for k, v in a.items()}
    grads = {k: np.linspace(-1, 1, v.size).reshape(v.shape) for k, v in a.items()}
    make_optimizer(a, "sgd", lr=0.05).step(a, grads)
    make_optimizer(b, "momentum", lr=0.05, momentum=0.0).step(b, grads)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_unknown_optimiser_fails_loudly():
    with pytest.raises(ValueError, match="unknown optimiser"):
        make_optimizer(init_params([2, 2, 1], seed=0), "adamw", lr=1e-3)


def test_adam_first_step_is_about_the_learning_rate():
    """Adam normalises the step, so |dw| ~ lr on the very first update."""
    params = init_params([3, 6, 1], seed=11)
    before = {k: v.copy() for k, v in params.items()}
    grads = {k: np.full_like(v, 0.01) for k, v in params.items()}
    make_optimizer(params, "adam", lr=0.1).step(params, grads)
    moves = {k: np.abs(params[k] - before[k]) for k in params}
    assert np.allclose(moves["W1"], 0.1, atol=2e-3)


# ------------------------------------------------------------------------ gradients
def test_analytic_gradient_matches_finite_difference():
    """Same check as Day 11, on real rows and a narrow network: ~1e-7 or the pass is wrong.

    Seed 42 on the real 240-row block is used because a tiny random toy can have a bias
    whose true gradient is ~1e-9; the relative-error denominator then reports an artefact
    of dividing by nothing, which is not a gradient bug and not worth hiding.
    """
    frame = load_tickets().iloc[:240].reset_index(drop=True)
    pre = TabularPreprocessor().fit(frame[FEATURES])
    X = pre.transform(frame[FEATURES])
    y = frame[TARGET].to_numpy().astype(float)
    params = init_params([X.shape[1], 6, 4, 1], seed=42)
    report = gradient_check(params, X, y, l2=1e-2)
    assert report["max_relative_error"] < 1e-5


def test_bce_matches_sklearn_log_loss():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200).astype(float)
    p = rng.uniform(0.01, 0.99, 200)
    assert bce_loss(p, y) == pytest.approx(log_loss(y, p), abs=1e-10)


def test_l2_penalty_excludes_biases():
    params = init_params([4, 5, 1], seed=2)
    params["b1"] = np.full_like(params["b1"], 100.0)
    expected = 0.5 * 0.3 * (np.sum(params["W1"] ** 2) + np.sum(params["W2"] ** 2))
    assert l2_penalty(params, 0.3) == pytest.approx(float(expected))


# -------------------------------------------------------------------- training loop
def test_epoch_contains_the_expected_number_of_updates():
    X, y = toy()
    model = MLPClassifier(epochs=4, batch_size=50, early_stopping=False, seed=0).fit(X, y)
    assert model.n_updates_ == 4 * int(np.ceil(len(X) / 50))
    assert model.history_["updates_total"][-1] == model.n_updates_


def test_batch_size_changes_updates_per_epoch():
    X, y = toy()
    small = MLPClassifier(epochs=3, batch_size=8, early_stopping=False).fit(X, y)
    large = MLPClassifier(epochs=3, batch_size=64, early_stopping=False).fit(X, y)
    assert small.n_updates_ > large.n_updates_
    assert small.n_updates_ == 3 * np.ceil(len(X) / 8)


def test_shuffle_off_repeats_file_order_and_changes_the_result():
    X, y = toy(seed=9)
    ordered = MLPClassifier(epochs=6, shuffle=False, early_stopping=False).fit(X, y)
    ordered_again = MLPClassifier(epochs=6, shuffle=False, early_stopping=False).fit(X, y)
    shuffled = MLPClassifier(epochs=6, shuffle=True, early_stopping=False).fit(X, y)
    same = all(np.array_equal(ordered.params_[k], ordered_again.params_[k])
               for k in ordered.params_)
    different = any(not np.array_equal(ordered.params_[k], shuffled.params_[k])
                    for k in ordered.params_)
    assert same and different


def test_same_seed_reproduces_identical_parameters():
    X, y = toy(seed=4)
    a = MLPClassifier(epochs=5, seed=SEED).fit(X, y, X, y)
    b = MLPClassifier(epochs=5, seed=SEED).fit(X, y, X, y)
    assert all(np.array_equal(a.params_[k], b.params_[k]) for k in a.params_)
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))


def test_different_seed_does_not_reproduce():
    X, y = toy(seed=4)
    a = MLPClassifier(epochs=5, seed=42).fit(X, y)
    b = MLPClassifier(epochs=5, seed=43).fit(X, y)
    assert any(not np.array_equal(a.params_[k], b.params_[k]) for k in a.params_)


def test_validation_rows_do_not_change_the_fitted_weights():
    """With early stopping off, X_val is a scoring signal only."""
    X, y = toy(seed=6)
    with_val = MLPClassifier(epochs=6, early_stopping=False).fit(X, y, X, y)
    without = MLPClassifier(epochs=6, early_stopping=False).fit(X, y)
    assert all(np.array_equal(with_val.params_[k], without.params_[k])
               for k in with_val.params_)


def test_early_stopping_stops_before_the_cap_and_restores_the_best_epoch():
    X, y = toy(seed=7, n=300)
    model = MLPClassifier(epochs=200, patience=3, lr=3e-3).fit(X, y, X, y)
    assert model.stopped_epoch_ < 200
    best_row = model.history_["val_loss"][model.best_epoch_ - 1]
    assert model.best_val_loss_ == pytest.approx(best_row, abs=1e-12)
    assert model.best_epoch_ <= model.stopped_epoch_


def test_early_stopping_off_uses_the_full_budget():
    X, y = toy(seed=8)
    model = MLPClassifier(epochs=9, early_stopping=False).fit(X, y, X, y)
    assert model.stopped_epoch_ == 9
    assert model.best_epoch_ == 9
    assert len(model.history_["epoch"]) == 9


def test_dropout_is_active_in_training_and_inactive_at_prediction():
    X, y = toy(seed=3)
    model = MLPClassifier(epochs=4, keep_prob=0.7, early_stopping=False).fit(X, y)
    first = model.predict_proba(X)
    second = model.predict_proba(X)
    assert np.array_equal(first, second)
    # A keep_prob below 1 must change the trajectory versus the same seed without it.
    plain = MLPClassifier(epochs=4, keep_prob=1.0, early_stopping=False).fit(X, y)
    assert any(not np.array_equal(model.params_[k], plain.params_[k]) for k in model.params_)


def test_dropout_mask_is_mean_one():
    """Inverted dropout must not change the expected activation scale."""
    rng = np.random.default_rng(0)
    params = init_params([300, 50, 1], seed=0)
    X = np.ones((300, 300))
    _, cache = forward(params, X, keep_prob=0.5, rng=rng)
    mask = cache["drop"][0]
    assert set(np.unique(mask)) <= {0.0, 2.0}
    assert mask.mean() == pytest.approx(1.0, abs=0.01)


# --------------------------------------------------------------------- data splits
def test_folds_expand_and_stay_chronological(dev_block):
    block = folds(dev_block["frame"])
    assert len(block) == 3
    sizes = []
    for tr, va in block:
        assert tr.max() < va.min()
        assert set(tr).isdisjoint(set(va))
        sizes.append(len(tr))
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]


def test_test_block_is_later_than_every_fold(dev_block):
    tickets = clean(make_tickets(n=900, seed=SEED))
    train, val, test = split_time_ordered(tickets)
    assert test.created_at.min() > val.created_at.max()
    assert test.created_at.min() > train.created_at.max()
    dev = pd.concat([train, val])
    for tr, va in folds(dev):
        assert dev.iloc[va].created_at.max() <= test.created_at.min()


# ------------------------------------------------------------------------ reporting
def test_variant_specs_are_unique_and_one_change_each():
    ids = [v["id"] for v in VARIANTS]
    assert len(ids) == len(set(ids))
    assert ids[0] == ANCHOR
    assert VARIANTS[0]["config"] == {}
    for spec in VARIANTS[1:]:
        assert 1 <= len(spec["config"]) <= 3, spec["id"]
        assert spec["factor"] and spec["change"]


def test_variant_factories_build_fresh_models():
    built = variants()
    assert len(built) == len(VARIANTS)
    first, second = built[ANCHOR](), built[ANCHOR]()
    assert first is not second
    assert first.config["seed"] == SEED


def test_score_agrees_with_sklearn():
    X, y = toy(seed=12, n=400)
    prob = 1 / (1 + np.exp(-X[:, 0]))
    out = score(y, prob)
    assert out["pr_auc"] == pytest.approx(average_precision_score(y, prob), abs=1e-4)
    assert out["roc_auc"] == pytest.approx(roc_auc_score(y, prob), abs=1e-4)
    assert out["log_loss"] == pytest.approx(
        log_loss(y, np.clip(prob, 1e-12, 1 - 1e-12)), abs=1e-4)


def test_decision_rule_needs_gain_bigger_than_the_spread():
    passed, _ = passes_rule(paired([0.05, 0.03, 0.04]))
    rejected, why = passes_rule(paired([0.05, -0.03, 0.04]))
    flat, why_flat = passes_rule(paired([0.05, -0.04, 0.03]))
    assert passed
    assert not rejected and "3 folds" not in why
    assert not flat and "spread" in why_flat


def test_cross_validation_plumbing():
    """A short cross-validated run: shapes and aggregation, not scores."""
    tickets = clean(make_tickets(n=900, seed=SEED))
    train, val, _ = split_time_ordered(tickets)
    dev = pd.concat([train, val]).reset_index(drop=True)
    result = cross_validate(make_mlp(epochs=6), dev)
    assert result["pr_auc_mean"] == pytest.approx(float(np.mean(result["pr_auc"])), abs=1e-4)
    assert result["updates_mean"] == pytest.approx(
        float(np.mean([f["updates"] for f in result["folds"]])), abs=1e-4)
    assert len(result["folds"]) == 3
    assert result["folds"][0]["summary"]["parameters"] == n_parameters(
        init_params([23, 64, 32, 1], seed=0))


def test_bundle_roundtrip_predicts_identically(dev_block, tmp_path):
    Xtr, ytr = dev_block["Xtr"], dev_block["ytr"]
    model = MLPClassifier(epochs=8, seed=SEED).fit(Xtr, ytr)
    path = tmp_path / "model.npz"
    save_bundle(path, model, dev_block["pre"], threshold=0.42,
                extra={"note": "unit test"})
    loaded = load_bundle(path)
    reloaded = loaded.predict_proba(dev_block["frame"])
    original = model.predict_proba(dev_block["X"])
    assert np.array_equal(reloaded, original)
    assert loaded.meta["threshold"] == 0.42
    assert loaded.meta["config"]["epochs"] == 8
    assert loaded.meta["note"] == "unit test"


def test_reproducibility_helpers_return_real_values(dev_block):
    """Same-seed check on the last fold: the README claim, asserted."""
    check = same_seed_twice(dev_block["frame"])
    assert check["parameters_identical"] is True
    assert check["max_abs_probability_diff"] == 0.0
    assert len(seed_spread(dev_block["frame"], seeds=(42, 43))) == 2


def test_lr_sweep_entries_are_well_formed(dev_block):
    rows = lr_sweep(dev_block["frame"], lr_grid={"adam": [1e-3, 1e-2]})
    assert len(rows) == 2
    assert all(0.0 <= row["pr_auc"] <= 1.0 for row in rows)
    assert all(row["best_epoch"] >= 1 for row in rows)
