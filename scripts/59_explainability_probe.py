"""Stage 59 — explainability polish: mm checkpoint inference + CNN-LSTM attribution (DEC-100).

(a) Loads the frozen mm-arm LSTM/Transformer checkpoints (Vsw +1 h, seed 42),
rebuilds their exact stage-32 inputs (core 64 + cycle-removed AIA columns),
runs GPU inference on the first 3,000 finite-target test windows and compares
against the saved mm test predictions (timestamp-aligned).
(b) Integrated gradients (20-step trapezoid, zero baseline in scaled space)
and a gradient-weighted convolution-activation profile (Grad-CAM-style) for
the base CNN-LSTM on 200 test windows. Descriptive only: no causal or
performance claim follows from attribution.

Outputs: ``results/exp_46_explainability/{summary.json,ig_feature_importance.csv,
gradcam_timestep_profile.csv,ig_timestep_profile.csv}``.
"""
from __future__ import annotations

import json
import math
import numbers
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import deep as D  # noqa: E402
from vssc_sw.v2.aia import add_relative_features, align_aia  # noqa: E402
from vssc_sw.v2.dataset import build_all, load_omni  # noqa: E402

N_SUB = 3000
N_ATTR = 200
IG_STEPS = 20


def _strict_json(obj):
    if isinstance(obj, dict):
        return {str(k): _strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strict_json(v) for v in obj]
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, numbers.Real):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def _load_net(tag: str, n_features: int, arch: str, device):
    ckpt = torch.load(ROOT / f"models/v2/deep/{tag}.pt", map_location="cpu",
                      weights_only=False)
    net = D.make_net(arch, n_features)
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device).eval()


def main() -> None:
    P = paths()
    exp = P["results"] / "exp_46_explainability"
    exp.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 59 — explainability polish (DEC-100)", flush=True)
    print("=" * 70, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_all(save=False, verbose=False)
    frames = ds["splits"]
    core_cols = list(ds["feature_cols"])

    omni = load_omni()
    aia = pd.read_parquet(P["processed"] / "aia_features.parquet")
    aligned = align_aia(omni, add_relative_features(aia))
    rel_cols = [c for c in aligned.columns
                if c.startswith(("c193_", "c211_")) and c.endswith("_rel")]
    mm_frames = {s: frames[s].merge(aligned, on="timestamp_utc", how="left")
                 for s in frames}
    mm_cols = core_cols + rel_cols
    print(f"[59] mm arm: {len(core_cols)} core + {len(rel_cols)} AIA-rel columns", flush=True)
    mm_tensors = D.assemble_arm(mm_frames, mm_cols)
    base_tensors = D.assemble_arm(frames, core_cols)

    summary: dict = {"stage": 59, "decision": "DEC-100", "device": str(device),
                     "mm_inference": {}, "attribution": {}}

    # (a) mm-arm checkpoint inference vs saved predictions
    pred_dir = P["results"] / "predictions/v2/deep"
    test_ts = pd.DatetimeIndex(mm_tensors["test"]["ts"]).tz_localize("UTC")
    pos_map = {t: i for i, t in enumerate(test_ts)}
    for arch in ("lstm", "transformer"):
        tag = f"mm_flow_speed_kms_1h_{arch}_seed42"
        fit = json.loads((P["results"] / "exp_19_deep/fits" / f"{tag}.json")
                         .read_text(encoding="utf-8"))
        saved = pd.read_parquet(pred_dir / f"{tag}_test.parquet")
        saved_ts = pd.DatetimeIndex(pd.to_datetime(saved["timestamp"], utc=True))
        sel = np.array([pos_map[t] for t in saved_ts[:N_SUB]])
        net = _load_net(tag, len(mm_cols), arch, device)
        with D._safe_kernels(net):
            pred = D.invert_target(
                D.predict(net, mm_tensors["test"]["X"][sel], device),
                fit["target_mean"], fit["target_std"])
        max_diff = float(np.max(np.abs(pred - saved.y_pred.to_numpy(float)[:N_SUB])))
        mae = float(np.mean(np.abs(saved.y_true.to_numpy(float)[:N_SUB] - pred)))
        summary["mm_inference"][arch] = {"n_compared": int(N_SUB),
                                         "max_abs_diff_vs_saved": max_diff,
                                         "subset_mae": mae}
        print(f"[59] mm {arch:11s} max|infer-saved|={max_diff:.3e} subsetMAE={mae:.4f}", flush=True)
        del net

    # (b) CNN-LSTM attribution: integrated gradients + conv activation profile
    tag = "base_flow_speed_kms_1h_cnn_lstm_seed42"
    fit = json.loads((P["results"] / "exp_19_deep/fits" / f"{tag}.json")
                     .read_text(encoding="utf-8"))
    net = _load_net(tag, len(core_cols), "cnn_lstm", device)
    X = torch.from_numpy(np.ascontiguousarray(
        base_tensors["test"]["X"][:N_ATTR])).to(device)
    baseline = torch.zeros_like(X)

    def _out(x):
        with D._safe_kernels(net):
            return net(x)

    # integrated gradients (trapezoid over IG_STEPS intervals above baseline)
    grads = torch.zeros_like(X)
    alphas = torch.linspace(0.0, 1.0, IG_STEPS + 1, device=device)
    for i in range(IG_STEPS + 1):
        w = 0.5 if i in (0, IG_STEPS) else 1.0
        xi = (baseline + alphas[i] * (X - baseline)).detach().requires_grad_(True)
        out = _out(xi)
        g = torch.autograd.grad(out.sum(), xi)[0]
        grads += (w / IG_STEPS) * g
    ig = ((X - baseline) * grads).detach().cpu().numpy()
    feat_imp = np.mean(np.abs(ig), axis=(0, 1))
    order = np.argsort(-feat_imp)
    ig_df = pd.DataFrame({
        "feature": [core_cols[i] for i in order],
        "mean_abs_ig": [float(feat_imp[i]) for i in order],
    })
    ig_df.to_csv(exp / "ig_feature_importance.csv", index=False)
    time_imp = np.mean(np.abs(ig), axis=(0, 2))
    pd.DataFrame({"timestep_from_end": np.arange(len(time_imp))[::-1],
                  "mean_abs_ig": time_imp}).to_csv(
        exp / "ig_timestep_profile.csv", index=False)

    # gradient-weighted conv activation profile (Grad-CAM-style on net.conv);
    # retain_grad pattern (DEC-101): differentiating through a post-hoc relu of
    # the hooked tensor fails on this torch build, the retained grad works.
    activations = {}

    def _hook(_m, _args, out):
        out.retain_grad()
        activations["conv"] = out

    handle = net.conv.register_forward_hook(_hook)
    try:
        xi = X.detach().requires_grad_(True)
        with D._safe_kernels(net):
            out = net(xi)
        out.sum().backward()
        act = torch.relu(activations["conv"])          # (B, C, T) post-relu profile
        grad = activations["conv"].grad                # (B, C, T)
        weights = grad.mean(dim=2)                     # (B, C)
        cam = torch.relu((weights.unsqueeze(-1) * act).sum(dim=1))  # (B, T)
        profile = cam.detach().cpu().numpy().mean(axis=0)
    finally:
        handle.remove()
    pd.DataFrame({"timestep_from_end": np.arange(len(profile))[::-1],
                  "mean_cam_activation": profile}).to_csv(
        exp / "gradcam_timestep_profile.csv", index=False)

    summary["attribution"] = {
        "model": tag, "n_windows": int(N_ATTR), "ig_steps": IG_STEPS,
        "top10_features_by_mean_abs_ig": ig_df.head(10).to_dict("records"),
        "ig_timestep_peak_from_end": int(np.argmax(time_imp[::-1])),
        "gradcam_timestep_peak_from_end": int(np.argmax(profile[::-1])),
        "note": "descriptive attribution only; not causal evidence",
    }
    print(f"[59] IG top feature: {ig_df.iloc[0]['feature']} "
          f"({ig_df.iloc[0]['mean_abs_ig']:.4f}); gradcam peak t-from-end="
          f"{int(np.argmax(profile[::-1]))}", flush=True)

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(summary), f, indent=2, allow_nan=False)
    print(f"[59] -> {exp}", flush=True)
    print("STAGE 59 OK", flush=True)


if __name__ == "__main__":
    main()
