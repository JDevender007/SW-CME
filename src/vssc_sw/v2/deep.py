"""Deep sequence models under the v2 protocol (DEC-040, pre-registered 2026-11-29).

Implements exactly what ``docs/TF_TO_PYTORCH_CONVERSION.md`` requires before a
deep model may be trained: a declared lookback window with the embargo handled,
the same chronological splits / paired bootstrap / three-seed protocol as the
trees, and a decision entry before any number is quoted (DEC-040).

Pre-registered constants (a change requires a new DEC row):

* lookback  L = 24 hourly steps ending at t (inclusive); a window must lie
  entirely inside one split **and** be hourly-regular -- windows that straddle
  an OMNI gap, or the first L-1 rows of a split, do not exist;
* architectures GRU / LSTM / TCN / Transformer (DEC-040) and CNN-LSTM
  (DEC-069), hidden 64, 2 layers, dropout 0.1, Adam lr 1e-3, batch 256,
  max 50 epochs, early stopping patience 5 on validation MAE, MSE loss;
* median imputation and z-score scaling fit on the **train** split only
  (features and target), never on val/test;
* test split is evaluated once, after early stopping has locked the weights.

The v1 deep metrics (audit D-27) are invalidated and nothing here reads them.
"""
from __future__ import annotations

import math
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    # torch is imported lazily at runtime (see _ensure_torch) so the tree
    # stages can import this module on a machine without it; the type checker
    # sees the real modules here so the network classes below type-check.
    import torch
    import torch.nn as nn
else:
    # runtime placeholders -- _ensure_torch() replaces both on first use
    torch = None
    nn = None

# --------------------------------------------------------------------------------------
# frozen configuration (DEC-040)
# --------------------------------------------------------------------------------------

# Any, not object: the constants are consumed as numbers/tuples by the
# architectures below, and dict[str, object] would type every use as object.
CONFIG: dict[str, Any] = {
    "lookback": 24,
    "hidden": 64,
    "layers": 2,
    "dropout": 0.1,
    "lr": 1e-3,
    "batch": 256,
    "max_epochs": 50,
    "patience": 5,
    # implementation constants fixed here before any run (never tuned later):
    "tcn_kernel": 3,
    "tcn_dilations": (1, 2, 4, 8),
    "transformer_heads": 4,
    "transformer_ff": 128,
    # DEC-069: the cnn_lstm front-end, fixed before its first fit
    "cnn_kernel": 3,
    "cnn_channels": 64,
}
ARCHS = ("gru", "lstm", "tcn", "transformer", "cnn_lstm")
SEEDS = (42, 7, 2024)


def _ts_ns(ts) -> np.ndarray:
    """Any timestamp input -> naive datetime64[ns] interpreted as UTC.

    A tz-aware ``Series.to_numpy()`` yields an object array of Timestamps in
    pandas 2.x; object-dtype time arithmetic works only by Python semantics
    and is slow at 61k rows, so the conversion is made explicit here.
    """
    s = pd.Series(np.asarray(ts, dtype=object) if not isinstance(ts, pd.Series)
                  else ts)
    s = pd.to_datetime(s, utc=True)
    return s.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(
        dtype="datetime64[ns]")


def hourly_window_mask(ts: pd.Series, lookback: int) -> np.ndarray:
    """Which rows can end a ``lookback``-long hourly-regular window.

    Row i is valid iff rows i-lookback+1..i exist in this frame (frames are
    per-split, so cross-boundary windows are impossible by construction) and
    every consecutive difference inside the window is exactly one hour. The
    check is causal: validity of row i depends only on timestamps <= ts[i].
    """
    n = len(ts)
    out = np.zeros(n, dtype=bool)
    if n < lookback:
        return out
    t = _ts_ns(ts)
    # step_ok[k] = ts[k+1] - ts[k] is exactly one hour
    step_ok = np.diff(t) == np.timedelta64(3600, "s")
    cs = np.concatenate(([0], np.cumsum(step_ok)))   # cs[k] = #ok steps in [0, k)
    k = lookback - 1
    ends = np.arange(k, n)
    # window ending at i covers steps (i-k) .. (i-1): k steps, all must be ok
    out[k:] = (cs[ends] - cs[ends - k]) == k
    return out


# --------------------------------------------------------------------------------------
# torch network definitions
# --------------------------------------------------------------------------------------

def _ensure_torch() -> None:
    """Import torch into the module globals on first use.

    Lazy on purpose: the tree stages import this module on machines that may
    not have torch installed, and the deep stage is its only consumer. A
    missing torch surfaces here as an ImportError with the stage named, not
    as a NameError halfway through building a network.
    """
    global torch, nn
    if nn is None:
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:  # pragma: no cover - needs a torch-less host
            raise ImportError(
                "vssc_sw.v2.deep requires torch; install pytorch to run the "
                "deep stage (DEC-040)") from exc


@contextmanager
def _safe_kernels(net):
    """Disable cuDNN for nets flagged ``_cudnn_unsafe`` (see ``make_net``)."""
    if getattr(net, "_cudnn_unsafe", False):
        _ensure_torch()
        with torch.backends.cudnn.flags(enabled=False):
            yield
    else:
        yield


def make_net(arch: str, n_features: int):
    """Build one pre-registered architecture. Same linear head for every family."""
    _ensure_torch()
    H = CONFIG["hidden"]
    L = CONFIG["layers"]
    DO = CONFIG["dropout"]

    if arch in ("gru", "lstm"):
        class SeqNet(nn.Module):
            def __init__(self):
                super().__init__()
                cls = nn.GRU if arch == "gru" else nn.LSTM
                self.rnn = cls(n_features, H, num_layers=L, batch_first=True,
                               dropout=DO if L > 1 else 0.0)
                self.drop = nn.Dropout(DO)
                self.fc = nn.Linear(H, 1)
                # declared so the environment flag set below is a bool, not an
                # nn.Module.__getattr__ buffer lookup (mypy sees the latter as
                # Tensor | Module)
                self._cudnn_unsafe = False

            def forward(self, x):            # (B, T, F) -> (B,)
                o, _ = self.rnn(x)
                return self.fc(self.drop(o[:, -1])).squeeze(-1)
        net = SeqNet()
        # Environment workaround, not a protocol change: cuDNN's fused RNN
        # kernels crash this driver at interpreter teardown (0xC0000409) even
        # for a forward-only pass, while the identical model on CPU or with
        # cuDNN disabled runs clean. Architecture, hyperparameters and
        # numerics are unchanged -- only the kernel selection is.
        net._cudnn_unsafe = True
        return net

    if arch == "tcn":
        class CausalConv(nn.Module):
            def __init__(self, c_in, c_out, dilation):
                super().__init__()
                self.left = (CONFIG["tcn_kernel"] - 1) * dilation
                self.conv = nn.Conv1d(c_in, c_out, CONFIG["tcn_kernel"],
                                      dilation=dilation)

            def forward(self, x):            # (B, C, T), left-padded only -> causal
                return self.conv(nn.functional.pad(x, (self.left, 0)))

        class Block(nn.Module):
            def __init__(self, c_in, c_out, dilation):
                super().__init__()
                self.c1 = CausalConv(c_in, c_out, dilation)
                self.c2 = CausalConv(c_out, c_out, dilation)
                self.do = nn.Dropout(DO)
                self.skip = (nn.Conv1d(c_in, c_out, 1) if c_in != c_out
                             else nn.Identity())

            def forward(self, x):
                y = self.do(torch.relu(self.c1(x)))
                y = self.do(torch.relu(self.c2(y)))
                return torch.relu(y + self.skip(x))

        class TCNet(nn.Module):
            def __init__(self):
                super().__init__()
                blocks, c_in = [], n_features
                for d in CONFIG["tcn_dilations"]:
                    blocks.append(Block(c_in, H, d))
                    c_in = H
                self.blocks = nn.ModuleList(blocks)
                self.fc = nn.Linear(H, 1)

            def forward(self, x):            # (B, T, F) -> (B,)
                h = x.transpose(1, 2)        # (B, F, T)
                for b in self.blocks:
                    h = b(h)
                return self.fc(h[:, :, -1]).squeeze(-1)   # last (most recent) step
        return TCNet()

    if arch == "transformer":
        class TransNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(n_features, H)
                layer = nn.TransformerEncoderLayer(
                    d_model=H, nhead=CONFIG["transformer_heads"],
                    dim_feedforward=CONFIG["transformer_ff"], dropout=DO,
                    batch_first=True, activation="gelu")
                self.enc = nn.TransformerEncoder(layer, num_layers=L)
                self.drop = nn.Dropout(DO)
                self.fc = nn.Linear(H, 1)
                pos = torch.arange(CONFIG["lookback"], dtype=torch.float32).unsqueeze(1)
                div = torch.exp(torch.arange(0, H, 2, dtype=torch.float32)
                                * (-math.log(10000.0) / H))
                pe = torch.zeros(CONFIG["lookback"], H)
                pe[:, 0::2] = torch.sin(pos * div)
                pe[:, 1::2] = torch.cos(pos * div)
                # declared so the buffer is a typed tensor attribute; the
                # registration below is what makes it travel with state_dict
                self.pe: torch.Tensor
                self.register_buffer("pe", pe)     # travels with state_dict

            def forward(self, x):            # (B, T, F) -> (B,)
                h = self.proj(x) + self.pe.unsqueeze(0)
                h = self.enc(h)
                return self.fc(self.drop(h[:, -1])).squeeze(-1)
        return TransNet()

    if arch == "cnn_lstm":
        class CNNLSTMNet(nn.Module):
            def __init__(self):
                super().__init__()
                k = int(CONFIG["cnn_kernel"])
                # declared so the environment flag set below is a bool, not an
                # nn.Module.__getattr__ buffer lookup (mypy sees the latter as
                # Tensor | Module)
                self._cudnn_unsafe = False
                self.k = k
                self.conv = nn.Conv1d(n_features, int(CONFIG["cnn_channels"]), k)
                self.drop = nn.Dropout(DO)
                self.rnn = nn.LSTM(int(CONFIG["cnn_channels"]), H, num_layers=L,
                                   batch_first=True,
                                   dropout=DO if L > 1 else 0.0)
                self.fc = nn.Linear(H, 1)

            def forward(self, x):            # (B, T, F) -> (B,)
                h = x.transpose(1, 2)        # (B, F, T)
                # left pad only: position t reads inputs at or before t, so the
                # front-end adds no future information (same rule as the TCN)
                h = torch.relu(self.conv(nn.functional.pad(h, (self.k - 1, 0))))
                h = h.transpose(1, 2)        # (B, T, C) - length preserved
                o, _ = self.rnn(h)
                return self.fc(self.drop(o[:, -1])).squeeze(-1)
        cnet = CNNLSTMNet()
        # same environment workaround as the gru/lstm arms: this net runs a
        # cuDNN LSTM kernel, which crashes this driver at teardown
        cnet._cudnn_unsafe = True
        return cnet

    raise ValueError(f"unknown architecture {arch!r}")


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------

def predict(net, X: np.ndarray, device, batch: int | None = None) -> np.ndarray:
    """Batched inference of a numpy array on the net's device.

    The net is trained against the z-scored target, so its output is in
    **standardized** units. Any score, metric or persisted prediction must go
    through :func:`invert_target` first -- comparing this raw output with an
    unscaled target measures nothing but the target's own scale.
    """
    _ensure_torch()
    b = batch or CONFIG["batch"]
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), b):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + b])).to(device)
            with _safe_kernels(net):
                out.append(net(xb).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


def invert_target(p_std: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Standardized network output -> original target units.

    ``mean``/``std`` are the train-split target statistics returned by
    :func:`train_one` (they must never come from val or test).
    """
    return np.asarray(p_std, dtype=float) * float(std) + float(mean)


def train_one(arch: str, Xtr: np.ndarray, ytr: np.ndarray,
              Xva: np.ndarray, yva: np.ndarray, seed: int) -> tuple:
    """Fit one network with early stopping on **validation** MAE.

    Returns ``(net, history, seconds)``. The target z-score is fitted on the
    train target only. Test data never enters this function.
    """
    _ensure_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mean = float(np.mean(ytr))
    std = float(np.std(ytr))
    if not np.isfinite(std) or std == 0.0:
        std = 1.0
    ytr_s = ((ytr - mean) / std).astype(np.float32)

    net = make_net(arch, Xtr.shape[2]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=CONFIG["lr"])
    lossf = torch.nn.MSELoss()

    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr_s)
    try:                                       # CUDA OOM -> train on CPU
        Xtr_t, ytr_t = Xtr_t.to(device), ytr_t.to(device)
    except RuntimeError:
        device = torch.device("cpu")
        net.to(device)
        Xtr_t, ytr_t = Xtr_t.cpu(), ytr_t.cpu()

    gen = torch.Generator().manual_seed(seed)
    best_mae = float("inf")
    best_state = None
    bad = 0
    epochs_run = 0
    t0 = time.time()
    for epoch in range(CONFIG["max_epochs"]):
        net.train()
        perm = torch.randperm(len(Xtr_t), generator=gen)
        for i in range(0, len(perm), CONFIG["batch"]):
            idx = perm[i:i + CONFIG["batch"]]
            opt.zero_grad()
            with _safe_kernels(net):
                loss = lossf(net(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        # validation MAE in original units: the pre-registered selection metric.
        # The net outputs a z-scored target, so it is inverted with the TRAIN
        # scaler before any absolute error is formed -- otherwise the "MAE"
        # would just measure the target's own scale and early stopping would
        # stop on noise.
        pv = invert_target(predict(net, Xva, device), mean, std)
        va_mae = float(np.mean(np.abs(yva - pv)))
        epochs_run = epoch + 1
        if va_mae < best_mae - 1e-9:
            best_mae = va_mae
            best_state = {k: v.detach().clone()
                          for k, v in net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= CONFIG["patience"]:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    history = {"best_val_mae": best_mae, "epochs": epochs_run,
               "device": str(device), "target_mean": mean, "target_std": std}
    return net, history, time.time() - t0


def save_fit(net, meta: dict, model_path: Path) -> None:
    """Persist weights + config + provenance metadata (hashed by stage 26)."""
    _ensure_torch()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "config": dict(CONFIG),
                "meta": meta}, model_path)


# --------------------------------------------------------------------------------------
# tensor assembly (leakage-safe lookback construction)
# --------------------------------------------------------------------------------------

def assemble_arm(frames: dict[str, pd.DataFrame], feature_cols: list[str],
                 lookback: int | None = None) -> dict[str, dict]:
    """Build lookback tensors for the three splits.

    ``frames`` maps split name -> a frame containing ``timestamp_utc`` and the
    feature columns (already merged with any AIA columns for the multimodal
    arm). Returns split -> {"X": float32 (n_valid, lookback, F), "ts": the
    window-end timestamps, "pos": window-end row positions in the frame}.

    Leakage rules enforced here, not by convention:

    * imputation (train medians) and z-score scaling (train mean/std) are
      fitted on the **train** split only and merely applied to val/test;
    * a window never crosses a split boundary (frames are per-split) and must
      be hourly-regular -- see :func:`hourly_window_mask`;
    * scaling uses train statistics even when computed from val/test arrays,
      so no val/test value can influence the transformation.
    """
    L = lookback or CONFIG["lookback"]
    if "train" not in frames:
        raise ValueError("frames must contain 'train'")

    tr = frames["train"]
    cols_ok = [c for c in feature_cols
               if all(c in frames[s].columns for s in frames)]
    if len(cols_ok) != len(feature_cols):
        missing = sorted(set(feature_cols) - set(cols_ok))
        raise ValueError(f"feature columns missing from some split: {missing[:5]}")

    # --- train statistics only ------------------------------------------------------
    train_vals = tr[cols_ok].to_numpy(dtype=np.float64)
    with warnings.catch_warnings():                 # all-NaN slices warn, not fail
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(train_vals, axis=0)
        mean = np.nanmean(train_vals, axis=0)
        std = np.nanstd(train_vals, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)      # all-NaN train feature -> 0
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std != 0), std, 1.0)

    out: dict[str, dict] = {}
    for name, df in frames.items():
        arr = df[cols_ok].to_numpy(dtype=np.float64)
        arr = np.where(np.isnan(arr), med, arr)     # median imputation
        arr = (arr - mean) / std                    # train z-score
        arr = arr.astype(np.float32)
        ts = df["timestamp_utc"]
        mask = hourly_window_mask(ts, L)
        if not mask.any():
            out[name] = {"X": np.empty((0, L, len(cols_ok)), dtype=np.float32),
                         "ts": np.empty(0, dtype="datetime64[ns]"),
                         "pos": np.empty(0, dtype=int)}
            continue
        windows = np.lib.stride_tricks.sliding_window_view(
            arr, L, axis=0)                          # (n-L+1, F, L)
        pos = np.flatnonzero(mask)                   # window-end row positions
        sel = windows[pos - (L - 1)]                 # rows j..j+L-1 ending at pos
        sel = np.ascontiguousarray(sel.transpose(0, 2, 1))   # (n, L, F)
        tsn = _ts_ns(ts)
        out[name] = {"X": sel, "ts": tsn[pos], "pos": pos}
    return out
