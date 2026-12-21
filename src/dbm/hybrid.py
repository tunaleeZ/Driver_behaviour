"""Hybrid 3-branch decision fusion, branch toggles, and per-event contribution logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import yaml


@dataclass(frozen=True)
class BranchConfig:
    """Toggle individual hybrid branches on or off."""

    enable_lstm: bool = True
    enable_rules: bool = True
    enable_yolo: bool = True


@dataclass(frozen=True)
class HybridDecision:
    """Per-frame fused prediction with explicit per-branch contributions."""

    pred_cls: str
    pred_conf: float
    conf_normal: float
    conf_sleepy: float
    conf_phone: float
    lstm_contrib: float
    rules_contrib: float
    yolo_contrib: float
    active_branches: tuple[str, ...]
    trigger_reason: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["active_branches"] = "+".join(self.active_branches)
        return d


DEFAULT_THRESHOLDS = {
    "sleepy_closed_sec": 1.5,
    "sleepy_combo_closed_sec": 1.0,
    "sleepy_combo_head_down_sec": 0.6,
    "phone_lstm_prob": 0.92,
    "phone_lstm_head_down_sec": 1.5,
    "class_thresholds": {"normal": 0.50, "sleepy": 0.65, "phone": 0.60},
}


def load_hybrid_thresholds(config_path: Path | str) -> dict:
    """Load hybrid thresholds YAML and flatten rule/routing keys for decide_hybrid_frame."""
    path = Path(config_path)
    assert path.is_file(), f"Hybrid thresholds config not found: {path}"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    eh = raw.get("eye_head_rules", {})
    lr = raw.get("lstm_routing", {})
    merged = {
        **DEFAULT_THRESHOLDS,
        "sleepy_closed_sec": float(eh.get("sleepy_closed_sec", DEFAULT_THRESHOLDS["sleepy_closed_sec"])),
        "sleepy_combo_closed_sec": float(eh.get("sleepy_combo_closed_sec", DEFAULT_THRESHOLDS["sleepy_combo_closed_sec"])),
        "sleepy_combo_head_down_sec": float(eh.get("sleepy_combo_head_down_sec", DEFAULT_THRESHOLDS["sleepy_combo_head_down_sec"])),
        "phone_lstm_prob": float(lr.get("phone_lstm_prob", DEFAULT_THRESHOLDS["phone_lstm_prob"])),
        "phone_lstm_head_down_sec": float(lr.get("phone_lstm_head_down_sec", DEFAULT_THRESHOLDS["phone_lstm_head_down_sec"])),
        "class_thresholds": dict(raw.get("class_thresholds", DEFAULT_THRESHOLDS["class_thresholds"])),
        "raw": raw,
    }
    return merged


def decide_hybrid_frame(
    *,
    has_face: bool,
    closed_sec: float,
    head_down_sec: float,
    phone_hold_sec: float,
    last_yolo_conf: float,
    lstm_probs: Sequence[float],
    branches: BranchConfig = BranchConfig(),
    thresholds: dict | None = None,
) -> HybridDecision:
    """Fuse LSTM, eye/head rules, and YOLO branches with explicit per-branch contributions."""
    assert len(lstm_probs) == 3, f"Expected 3-class lstm_probs, got {len(lstm_probs)}"
    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    cls_thresh = cfg["class_thresholds"]

    p_lstm_n = float(lstm_probs[0]) if branches.enable_lstm else 0.0
    p_lstm_s = float(lstm_probs[1]) if branches.enable_lstm else 0.0
    p_lstm_p = float(lstm_probs[2]) if branches.enable_lstm else 0.0

    # 1. Sleepy score (eye/head rules + LSTM boost, or pure LSTM when rules disabled)
    rules_sleepy = 0.0
    lstm_sleepy = 0.0
    sleepy_reason = ""
    if branches.enable_rules:
        if closed_sec >= float(cfg["sleepy_closed_sec"]):
            rules_sleepy = min(0.99, 0.74 + 0.12 * (closed_sec - float(cfg["sleepy_closed_sec"])))
            lstm_sleepy = 0.14 * p_lstm_s
            sleepy_reason = "rules:eyes_closed"
        elif closed_sec >= float(cfg["sleepy_combo_closed_sec"]) and head_down_sec >= float(cfg["sleepy_combo_head_down_sec"]):
            rules_sleepy = min(0.99, 0.70 + 0.12 * (closed_sec - float(cfg["sleepy_combo_closed_sec"])))
            lstm_sleepy = 0.14 * p_lstm_s
            sleepy_reason = "rules:eyes_closed+head_down"
        else:
            rules_sleepy = min(0.45, (closed_sec / max(float(cfg["sleepy_closed_sec"]), 1e-6)) * 0.45)
        conf_sleepy = min(0.99, rules_sleepy + lstm_sleepy)
    elif branches.enable_lstm:
        lstm_sleepy = p_lstm_s
        conf_sleepy = p_lstm_s
        sleepy_reason = "lstm_only:sleepy"
    else:
        conf_sleepy = 0.0

    # 2. Phone score (YOLO hold or LSTM + head_down rule)
    yolo_phone = 0.0
    lstm_phone = 0.0
    phone_reason = ""
    if branches.enable_yolo and phone_hold_sec > 0.0:
        yolo_phone = min(0.98, 0.65 + 0.30 * float(last_yolo_conf) + 0.10 * (phone_hold_sec / 2.0))
        conf_phone = yolo_phone
        phone_reason = "yolo:cell_phone"
    elif branches.enable_lstm and p_lstm_p >= float(cfg["phone_lstm_prob"]) and (
        (not branches.enable_rules) or head_down_sec >= float(cfg["phone_lstm_head_down_sec"])
    ):
        lstm_phone = p_lstm_p
        conf_phone = p_lstm_p
        phone_reason = "lstm+head_down:phone" if branches.enable_rules else "lstm_only:phone"
    else:
        conf_phone = 0.0

    conf_normal = max(0.05, 1.0 - max(conf_sleepy, conf_phone))

    if not has_face:
        return HybridDecision(
            pred_cls="no_face",
            pred_conf=0.0,
            conf_normal=0.0,
            conf_sleepy=0.0,
            conf_phone=round(conf_phone, 4),
            lstm_contrib=0.0,
            rules_contrib=0.0,
            yolo_contrib=round(yolo_phone, 4),
            active_branches=("yolo",) if yolo_phone > 0 else (),
            trigger_reason="no_face",
        )

    scores = {"normal": conf_normal, "sleepy": conf_sleepy, "phone": conf_phone}
    cands = {k: v for k, v in scores.items() if v >= float(cls_thresh[k])}
    pred_cls = max(cands, key=cands.get) if cands else "normal"
    pred_conf = float(scores[pred_cls])

    if pred_cls == "sleepy":
        lstm_c, rules_c, yolo_c = lstm_sleepy, rules_sleepy, 0.0
        reason = sleepy_reason or "sleepy"
    elif pred_cls == "phone":
        lstm_c, rules_c, yolo_c = lstm_phone, (0.1 if "head_down" in phone_reason else 0.0), yolo_phone
        reason = phone_reason or "phone"
    else:
        lstm_c, rules_c, yolo_c = p_lstm_n, (1.0 - max(rules_sleepy, 0.0)) if branches.enable_rules else 0.0, 0.0
        reason = "normal"

    active = tuple(
        name
        for name, val in (("lstm", lstm_c), ("eye_head_rules", rules_c), ("yolo", yolo_c))
        if val > 0.0
    )
    return HybridDecision(
        pred_cls=pred_cls,
        pred_conf=round(pred_conf, 4),
        conf_normal=round(conf_normal, 4),
        conf_sleepy=round(conf_sleepy, 4),
        conf_phone=round(conf_phone, 4),
        lstm_contrib=round(lstm_c, 4),
        rules_contrib=round(rules_c, 4),
        yolo_contrib=round(yolo_c, 4),
        active_branches=active,
        trigger_reason=reason,
    )


def summarize_event_contributions(frame_logs: Sequence[dict]) -> list[dict]:
    """Group contiguous sleepy/phone frames into events and aggregate branch contributions."""
    events: list[dict] = []
    cur: list[dict] = []
    cur_lbl: str | None = None

    def _flush() -> None:
        if not cur or cur_lbl not in {"sleepy", "phone"}:
            return
        n = len(cur)
        events.append({
            "label": cur_lbl,
            "start_sec": round(float(cur[0]["t"]), 3),
            "end_sec": round(float(cur[-1]["t"]), 3),
            "n_frames": n,
            "mean_lstm_contrib": round(sum(float(x["lstm_contrib"]) for x in cur) / n, 4),
            "mean_rules_contrib": round(sum(float(x["rules_contrib"]) for x in cur) / n, 4),
            "mean_yolo_contrib": round(sum(float(x["yolo_contrib"]) for x in cur) / n, 4),
            "reasons": sorted({str(x.get("trigger_reason", "")) for x in cur if x.get("trigger_reason")}),
        })

    for row in frame_logs:
        lbl = str(row["pred_cls"])
        if lbl != cur_lbl:
            _flush()
            cur = [row] if lbl in {"sleepy", "phone"} else []
            cur_lbl = lbl if lbl in {"sleepy", "phone"} else None
        elif cur_lbl is not None:
            cur.append(row)
    _flush()
    return events
