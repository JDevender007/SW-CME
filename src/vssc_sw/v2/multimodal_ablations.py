"""Multimodal ablation arms (stage 52, DEC-085).

Stage 47 compared OMNI vs OMNI+AIA and stage 23 compared OMNI vs OMNI+CME, but
no run priced the individual modalities on identical rows. This module defines
the arm feature sets once, so every arm in stage 52 is the same columns in
every cell:

* ``omni``       - the 64 causal OMNI features (anchor)
* ``aia193``     - 193 A block means + frame differences + frame age
* ``aia211``     - 211 A block means + frame differences + frame age
* ``aia193211``  - both channels + frame age (= stage-47 image block)
* ``omni_aia``   - OMNI + both channels
* ``omni_cme``   - OMNI + the five stage-23 in-transit CME features
* ``aia_cme``    - both channels + CME features (no OMNI)
* ``full``       - OMNI + both channels + CME features

Channel columns come from `multimodal.frame_features`, whose naming is
``aia_c{channel}_g{i}`` for means and ``aia_d{channel}_g{i}`` for differences
with channel 0 = 193 A and 1 = 211 A (cache channel order). OMNI+LASCO and any
five-branch attention network are documented as not estimable in DEC-085 and
are deliberately absent here rather than fitted on no test data.
"""
from __future__ import annotations

FRAME_AGE_COL = "aia_age_hours"
ARM_ORDER = ("omni", "aia193", "aia211", "aia193211",
             "omni_aia", "omni_cme", "aia_cme", "full")
NOT_ESTIMABLE = {
    "omni_lasco": ("coronagraph test coverage is 0 of 89 primary events on the "
                   "frozen split (DEC-072); a paired test comparison cannot exist"),
    "five_branch_attention": ("two of five branches have no usable test data "
                              "(coronagraph coverage zero, 6-hourly AIA corpus "
                              "absent) and the arrival-time head has 177 primary "
                              "labels in total; not trainable or evaluable honestly"),
}


def channel_columns(img_cols: list[str], channel: int) -> list[str]:
    """Mean+diff columns of one AIA channel, in frame-table order."""
    return [c for c in img_cols
            if c.startswith(f"aia_c{channel}_") or c.startswith(f"aia_d{channel}_")]


def arm_columns(arm: str, feat_cols: list[str], img_cols: list[str],
                cme_cols: list[str]) -> list[str]:
    """Feature column list for one ablation arm (stage 52, DEC-085)."""
    c0 = channel_columns(img_cols, 0)
    c1 = channel_columns(img_cols, 1)
    age = [FRAME_AGE_COL]
    both = c0 + c1 + age
    arms = {
        "omni": list(feat_cols),
        "aia193": c0 + age,
        "aia211": c1 + age,
        "aia193211": both,
        "omni_aia": list(feat_cols) + both,
        "omni_cme": list(feat_cols) + list(cme_cols),
        "aia_cme": both + list(cme_cols),
        "full": list(feat_cols) + both + list(cme_cols),
    }
    if arm not in arms:
        raise ValueError(f"unknown ablation arm {arm!r}; choices: {sorted(arms)}")
    return arms[arm]


def build_cme_features(omni, catalog, models_root, arrival_json_path):
    """Stage-23 in-transit CME features on the full hourly OMNI timeline.

    Replicates stage 23 exactly: catalog transit times from the frozen
    stage-22 ridge arrival model (primary label set), then the causal
    in-transit sweep via ``cme_aware.in_transit_features``. Kept here so
    stage 52 cannot drift from the stage-23 feature definition.
    """
    import json
    from pathlib import Path

    from .cme_aware import in_transit_features, load_arrival_model, predict_catalog_transit

    arrival = json.loads(Path(arrival_json_path).read_text(encoding="utf-8"))
    feature_cols = arrival["primary"]["features"]
    model = load_arrival_model(models_root, label_set="primary", kind="ridge")
    events = predict_catalog_transit(catalog, omni, model, feature_cols)
    feats = in_transit_features(omni["timestamp_utc"], events)
    return feats
