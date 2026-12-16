"""A two-hidden-layer MLP in plain NumPy.

Carried over from Day 11 unchanged except for the optimiser section: dropout and Adam
were already here, and Day 12 needs the other two members of the family (plain SGD and
SGD with momentum) so the optimiser comparison is a real comparison and not a story about
one algorithm. The forward pass, loss, backward pass and gradient check are untouched, so
the Day 11 gradient-check number still applies to every run today.

Architecture (binary classification):

    X (m, d) -> Z1 = X W1 + b1 -> A1 = relu(Z1)    (m, h1)
             -> Z2 = A1 W2 + b2 -> A2 = relu(Z2)   (m, h2)
             -> Z3 = A2 W3 + b3 -> p = sigmoid(Z3) (m, 1)

Loss is binary cross-entropy computed from logits for numerical safety, plus an L2
penalty on the weights (biases are not penalised, which is the usual convention).
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- init
def init_params(sizes, seed: int = 0) -> dict:
    """He-normal weights for the ReLU layers, Xavier for the sigmoid output.

    He scaling (sqrt(2/fan_in)) keeps the variance of activations roughly constant
    through ReLU layers; the output layer only needs a gentle scale because the
    sigmoid saturates.
    """
    rng = np.random.default_rng(seed)
    params = {}
    n_layers = len(sizes) - 1
    for layer in range(1, n_layers + 1):
        fan_in, fan_out = sizes[layer - 1], sizes[layer]
        gain = 2.0 if layer < n_layers else 1.0
        params[f"W{layer}"] = rng.normal(0.0, np.sqrt(gain / fan_in), (fan_in, fan_out))
        params[f"b{layer}"] = np.zeros((1, fan_out))
    return params


def n_parameters(params: dict) -> int:
    return int(sum(v.size for v in params.values()))


# ------------------------------------------------------------------------ forward
def forward(params: dict, X: np.ndarray, keep_prob: float = 1.0, rng=None):
    """Return (probabilities, cache). `keep_prob < 1` applies inverted dropout."""
    m = X.shape[0]
    cache = {"X": X, "drop": [], "keep_prob": keep_prob}
    A = X
    n_layers = len(params) // 2
    for layer in range(1, n_layers):
        Z = A @ params[f"W{layer}"] + params[f"b{layer}"]
        assert Z.shape == (m, params[f"W{layer}"].shape[1]), f"layer {layer} shape"
        A = np.maximum(Z, 0.0)
        cache[f"Z{layer}"] = Z
        if keep_prob < 1.0:
            if rng is None:
                raise ValueError("dropout needs a rng")
            mask = (rng.random(A.shape) < keep_prob) / keep_prob
            A = A * mask
            cache["drop"].append(mask)
        else:
            cache["drop"].append(None)
        cache[f"A{layer}"] = A

    Z_out = A @ params[f"W{n_layers}"] + params[f"b{n_layers}"]
    assert Z_out.shape == (m, 1), "output layer must produce one logit per row"
    p = 1.0 / (1.0 + np.exp(-Z_out))
    cache[f"A{n_layers}"] = A
    cache["Z_out"] = Z_out
    cache["p"] = p.ravel()
    return p.ravel(), cache


def bce_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Mean binary cross-entropy from probabilities, clipped to stay finite."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def l2_penalty(params: dict, l2: float) -> float:
    if l2 <= 0:
        return 0.0
    n_layers = len(params) // 2
    return float(0.5 * l2 * sum(np.sum(params[f"W{i}"] ** 2) for i in range(1, n_layers + 1)))


def loss_from_params(params: dict, X, y, l2: float = 0.0) -> float:
    """Total loss; used by the gradient check so both branches take identical input."""
    p, _ = forward(params, X)
    return bce_loss(p, y) + l2_penalty(params, l2)


# ----------------------------------------------------------------------- backward
def backward(params: dict, cache: dict, y: np.ndarray, l2: float = 0.0) -> dict:
    """Gradients of the total loss with respect to every parameter."""
    X = cache["X"]
    m = X.shape[0]
    n_layers = len(params) // 2
    grads = {}

    dZ = ((cache["p"] - y) / m).reshape(-1, 1)

    A_prev = cache[f"A{n_layers}"]
    grads[f"W{n_layers}"] = A_prev.T @ dZ + l2 * params[f"W{n_layers}"]
    grads[f"b{n_layers}"] = dZ.sum(axis=0, keepdims=True)
    dA = dZ @ params[f"W{n_layers}"].T

    for layer in range(n_layers - 1, 0, -1):
        mask = cache["drop"][layer - 1]
        if mask is not None:
            dA = dA * mask
        dZ = dA * (cache[f"Z{layer}"] > 0).astype(float)
        A_prev = X if layer == 1 else cache[f"A{layer - 1}"]
        grads[f"W{layer}"] = A_prev.T @ dZ + l2 * params[f"W{layer}"]
        grads[f"b{layer}"] = dZ.sum(axis=0, keepdims=True)
        dA = dZ @ params[f"W{layer}"].T

    return grads


# ----------------------------------------------------------------------- gradient
def gradient_check(params: dict, X, y, l2: float = 0.0, eps: float = 1e-6) -> dict:
    """Central-difference comparison of every analytic gradient entry.

    Returns the worst relative error per parameter plus the global maximum. Values
    around 1e-7 to 1e-9 mean the analytic gradient is right to machine precision.
    """
    _, cache = forward(params, X)
    analytic = backward(params, cache, np.asarray(y, dtype=float), l2)
    report, worst = {}, 0.0
    for key, value in params.items():
        numeric = np.zeros_like(value)
        it = np.nditer(value, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            original = value[idx]
            value[idx] = original + eps
            plus = loss_from_params(params, X, y, l2)
            value[idx] = original - eps
            minus = loss_from_params(params, X, y, l2)
            value[idx] = original
            numeric[idx] = (plus - minus) / (2 * eps)
            it.iternext()
        denom = np.maximum(1e-8, np.abs(numeric) + np.abs(analytic[key]))
        rel = float(np.max(np.abs(numeric - analytic[key]) / denom))
        report[key] = rel
        worst = max(worst, rel)
    report["max_relative_error"] = worst
    return report


# -------------------------------------------------------------------- optimisers
class SGD:
    """Plain gradient descent, and the momentum variant, in one class.

    PyTorch's convention is followed for the buffer so the two implementations agree
    step for step: `buf = momentum*buf + grad`, then either `buf` moves the weights
    (classic momentum) or `grad + momentum*buf` does (Nesterov).

    With `momentum=0` this is exactly `params -= lr * grads`, which is the hand-checked
    reference the tests compare against.
    """

    def __init__(self, params: dict, lr: float = 0.1, momentum: float = 0.0,
                 nesterov: bool = False):
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.buf = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict, grads: dict, lr: float | None = None):
        lr = self.lr if lr is None else lr
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        for key in params:
            if self.momentum == 0.0:
                update = grads[key]
            else:
                self.buf[key] = self.momentum * self.buf[key] + grads[key]
                update = (grads[key] + self.momentum * self.buf[key]
                          if self.nesterov else self.buf[key])
            params[key] -= lr * update
        return params


class Adam:
    """Adaptive moment estimation; the exponential-moving-average idea of RMSProp
    with a momentum term on top. States live outside the parameter dict."""

    def __init__(self, params: dict, lr: float = 1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict, lr: float | None = None):
        lr = self.lr if lr is None else lr
        self.t += 1
        for key in params:
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grads[key] ** 2
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            params[key] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return params


# ------------------------------------------------------------------ optimiser factory
def make_optimizer(params: dict, kind: str, lr: float, momentum: float = 0.9):
    """One place where a config string becomes an optimiser.

    Keeping this in the network module (rather than in the training loop) means the
    experiment table and the tests both name optimisers the same way, so a typo fails
    loudly here instead of silently training the default.
    """
    kind = kind.lower()
    if kind == "adam":
        return Adam(params, lr=lr)
    if kind == "sgd":
        return SGD(params, lr=lr, momentum=0.0)
    if kind == "momentum":
        return SGD(params, lr=lr, momentum=momentum)
    raise ValueError(f"unknown optimiser {kind!r}; expected adam, sgd or momentum")
