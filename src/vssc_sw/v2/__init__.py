"""ISW-CME v2 core: leak-free dataset construction.

Design rules enforced here (see docs/DECISION_LOG.md):
  * chronological splits read from configs/splits.yaml, never shuffled
  * every feature is strictly causal (lag >= 1 h or a trailing window)
  * geomagnetic response indices (Kp, Dst, Ap, Ae) are EXCLUDED by default (DEC-005)
  * targets are built inside each split slice, so the last h rows of train/val have
    no target that reaches into the next split (embargo purge, DEC-004)
"""
from __future__ import annotations

from .dataset import (  # noqa: F401
    FEATURE_REGISTRY,
    PARAMS,
    build_all,
    build_features,
    load_omni,
    load_split_config,
    write_dataset_manifest,
)
