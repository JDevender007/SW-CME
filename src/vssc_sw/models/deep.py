"""GRU and TCN-lite deep models, per-horizon targets, y standardized.

Framework: PyTorch (converted from TensorFlow/Keras 2026-11-03; architectures,
hyperparameters and output formats kept equivalent to the TF version).
"""
from __future__ import annotations

import json
import time
from typing import cast

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..config import load_config, paths
from ..data.omni import load_splits, xy
from ..evaluation.metrics import compute_metrics

LOOKBACK = {1: 12, 3: 24, 6: 48}
FRAMEWORK = "pytorch"


def _set_seeds(seed: int = 42) -> None:
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _sequences(X: np.ndarray, y: np.ndarray, lookback: int):
    n = len(X) - lookback
    if n <= 0:
        return np.empty((0, lookback, X.shape[1])), np.empty(0)
    Xs = np.lib.stride_tricks.sliding_window_view(X, (lookback, X.shape[1]))[:n]
    Xs = Xs.reshape(n, lookback, X.shape[1])
    ys = y[lookback:lookback + n]
    return np.ascontiguousarray(Xs), ys


def _build_gru(lookback: int, n_feat: int):
    """Keras-equivalent: GRU(64) -> Dense(1)."""
    from torch import nn

    class GRUModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(input_size=n_feat, hidden_size=64,
                              batch_first=True)
            self.head = nn.Linear(64, 1)

        def forward(self, x):
            out, _ = self.gru(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    return GRUModel()


def _build_lstm(lookback: int, n_feat: int):
    """Keras-equivalent: LSTM(64) -> Dense(1)."""
    from torch import nn

    class LSTMModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=n_feat, hidden_size=64,
                                batch_first=True)
            self.head = nn.Linear(64, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    return LSTMModel()


def _build_tcn(lookback: int, n_feat: int):
    """TCN-lite: 5x [pad(same) -> Conv1d(32,k=3,d=2^i) -> BatchNorm -> ReLU]
    -> GlobalMaxPool -> Dense(1). Matches the TF graph (padding='same' for
    k=3 is exactly dilation on each side)."""
    from torch import nn

    class TCNModel(nn.Module):
        def __init__(self):
            super().__init__()
            convs, bns = [], []
            for i in range(5):
                d = 2 ** i
                in_ch = n_feat if i == 0 else 32
                convs.append(nn.Conv1d(in_ch, 32, kernel_size=3, dilation=d,
                                       padding=0))
                bns.append(nn.BatchNorm1d(32))
            self.convs = nn.ModuleList(convs)
            self.bns = nn.ModuleList(bns)
            self.head = nn.Linear(32, 1)

        def forward(self, x):                      # (B, T, F)
            h = x.transpose(1, 2)                  # (B, F, T)
            for conv, bn in zip(self.convs, self.bns, strict=True):
                # ModuleList iteration is typed Tensor | Module; the members
                # are Conv1d by construction (built two lines above in __init__)
                d = cast(nn.Conv1d, conv).dilation[0]
                h = nn.functional.pad(h, (d, d))   # 'same' padding for k=3
                h = bn(conv(h))
                h = nn.functional.relu(h)
            h = h.amax(dim=2)                      # global max pool
            return self.head(h).squeeze(-1)

    return TCNModel()


def _predict(model, Xseq: np.ndarray, device: str, batch: int = 4096) -> np.ndarray:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xseq), batch):
            xb = torch.from_numpy(Xseq[i:i + batch]).float().to(device)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def train_deep(model_name: str, horizons=None, epochs: int = 40, batch: int = 64) -> dict:
    cfg = load_config()
    horizons = horizons or cfg["run"]["horizons"]
    seed = cfg["run"]["seed"]
    splits = load_splits()
    meta = splits["meta"]
    _set_seeds(seed)
    import torch

    device = _device()
    print(f"[deep] framework=pytorch {torch.__version__} device={device}", flush=True)

    results = {}
    for h in horizons:
        t0 = time.time()
        _set_seeds(seed)
        lookback = LOOKBACK[h]
        X_tr, y_tr = xy(splits["train"]["df"], meta["feature_cols"], h)
        X_va, y_va = xy(splits["val"]["df"], meta["feature_cols"], h)
        X_te, y_te = xy(splits["test"]["df"], meta["feature_cols"], h)

        xs = StandardScaler().fit(X_tr)
        ys = StandardScaler().fit(y_tr.to_numpy().reshape(-1, 1))
        Xtr_s = xs.transform(X_tr)
        Xva_s = xs.transform(X_va)
        Xte_s = xs.transform(X_te)
        ytr_s = ys.transform(y_tr.to_numpy().reshape(-1, 1)).ravel()

        Xtr_seq, ytr_seq = _sequences(Xtr_s, ytr_s, lookback)
        Xva_seq, yva_seq = _sequences(Xva_s, ys.transform(y_va.to_numpy().reshape(-1, 1)).ravel(), lookback)
        Xte_seq, yte_seq = _sequences(Xte_s, ys.transform(y_te.to_numpy().reshape(-1, 1)).ravel(), lookback)

        builders = {"gru": _build_gru, "lstm": _build_lstm, "tcn": _build_tcn}
        if model_name not in builders:
            raise ValueError(f"unknown deep model {model_name!r}")
        model = builders[model_name](lookback, Xtr_s.shape[1]).to(device)

        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.MSELoss()

        Xtr_t = torch.from_numpy(Xtr_seq).float()
        ytr_t = torch.from_numpy(ytr_seq).float()
        Xva_t = torch.from_numpy(Xva_seq).float()
        yva_t = torch.from_numpy(yva_seq).float()

        rng = np.random.default_rng(seed)
        best_val = float("inf")
        best_state = None
        epochs_run = 0
        patience_left = 8
        for epoch in range(epochs):
            epochs_run = epoch + 1
            model.train()
            order = rng.permutation(len(Xtr_t))
            for i in range(0, len(order), batch):
                idx = order[i:i + batch]
                xb = Xtr_t[idx].to(device)
                yb = ytr_t[idx].to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
            # validation
            if len(Xva_t):
                model.eval()
                with torch.no_grad():
                    va_pred = model(Xva_t.to(device))
                    val_loss = float(loss_fn(va_pred, yva_t.to(device)))
            else:
                val_loss = float("nan")
            if np.isnan(val_loss):
                if best_state is None:
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                continue
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                patience_left = 8
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)     # restore best weights

        def inv(a, ys=ys):
            # ys is the per-horizon scaler; bound as a default so the closure
            # cannot pick up a later horizon's scaler (B023)
            return ys.inverse_transform(np.asarray(a).reshape(-1, 1)).ravel()

        rec = {"model": model_name, "horizon_h": h, "lookback": lookback,
               "target": f"target_speed_{h}h", "epochs_run": int(epochs_run),
               "train_seconds": round(time.time() - t0, 1),
               "framework": f"{FRAMEWORK}-{torch.__version__}",
               "device": device,
               "supersedes": "tensorflow-keras version (converted 2026-11-03)"}
        # sequence-aligned metric rows: y_true/y_pred over t >= lookback within each split frame
        for sname, Xseq, yseq_raw, df_s in (
            ("train", Xtr_seq, y_tr, splits["train"]["df"]),
            ("val", Xva_seq, y_va, splits["val"]["df"]),
            ("test", Xte_seq, y_te, splits["test"]["df"]),
        ):
            if len(Xseq) == 0:
                rec[sname] = None
                continue
            pred = inv(_predict(model, Xseq, device))
            true = yseq_raw.to_numpy()[lookback:lookback + len(pred)]
            rec[sname] = compute_metrics(true, pred)
            if sname in ("val", "test"):
                pd.DataFrame({
                    "timestamp": df_s["timestamp_utc"].to_numpy()[lookback:lookback + len(pred)],
                    "y_true": true, "y_pred": pred,
                }).to_parquet(paths()["predictions"] / f"{model_name}_{h}h_{sname}.parquet", index=False)
        torch.save({
            "model_state": model.state_dict(),
            "model_name": model_name,
            "lookback": lookback,
            "n_features": int(Xtr_s.shape[1]),
            "feature_cols": meta["feature_cols"],
            "x_mean": xs.mean_, "x_scale": xs.scale_,
            "y_mean": ys.mean_, "y_scale": ys.scale_,
            "framework": f"{FRAMEWORK}-{torch.__version__}",
        }, paths()["models"] / f"omni_{model_name}_{h}h.pt")
        results[f"{model_name}_{h}h"] = rec
        with open(paths()["metrics"] / f"{model_name}_{h}h_metrics.json", "w") as f:
            json.dump(rec, f, indent=2)
        print(f"[deep] {model_name} {h}h test MAE={rec['test']['MAE']:.4f} "
              f"R2={rec['test']['R2']:.5f} ({rec['train_seconds']}s)", flush=True)
        del model, Xtr_t, ytr_t, Xva_t, yva_t
        if device == "cuda":
            torch.cuda.empty_cache()
    return results
