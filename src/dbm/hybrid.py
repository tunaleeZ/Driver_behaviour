"""Hybrid 3-branch decision fusion, branch toggles, and per-event contribution logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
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
    routed_to_yolo_low_valid: bool = False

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
    "hand_near_ear_min_sec": 1.0,
    "hand_near_ear_conf": 0.65,
    "class_thresholds": {"normal": 0.50, "sleepy": 0.65, "phone": 0.60},
}


def load_hybrid_thresholds(config_path: Path | str) -> dict:
    """Load hybrid thresholds YAML and flatten rule/routing keys for decide_hybrid_frame."""
    path = Path(config_path)
    assert path.is_file(), f"Hybrid thresholds config not found: {path}"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    eh = raw.get("eye_head_rules", {})
    lr = raw.get("lstm_routing", {})
    hand = raw.get("hand_near_ear", {})
    merged = {
        **DEFAULT_THRESHOLDS,
        "sleepy_closed_sec": float(eh.get("sleepy_closed_sec", DEFAULT_THRESHOLDS["sleepy_closed_sec"])),
        "sleepy_combo_closed_sec": float(eh.get("sleepy_combo_closed_sec", DEFAULT_THRESHOLDS["sleepy_combo_closed_sec"])),
        "sleepy_combo_head_down_sec": float(eh.get("sleepy_combo_head_down_sec", DEFAULT_THRESHOLDS["sleepy_combo_head_down_sec"])),
        "phone_lstm_prob": float(lr.get("phone_lstm_prob", DEFAULT_THRESHOLDS["phone_lstm_prob"])),
        "phone_lstm_head_down_sec": float(lr.get("phone_lstm_head_down_sec", DEFAULT_THRESHOLDS["phone_lstm_head_down_sec"])),
        "hand_near_ear_min_sec": float(hand.get("min_hold_sec", DEFAULT_THRESHOLDS["hand_near_ear_min_sec"])),
        "hand_near_ear_conf": float(hand.get("phone_conf", DEFAULT_THRESHOLDS["hand_near_ear_conf"])),
        "class_thresholds": dict(raw.get("class_thresholds", DEFAULT_THRESHOLDS["class_thresholds"])),
        "raw": raw,
    }
    return merged


def _percentile(values: Sequence[float], q: float) -> float:
    assert 0.0 <= q <= 100.0 and len(values) > 0
    s = sorted(float(v) for v in values)
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def calibrate_baseline_with_quality_check(
    ear_series: Sequence[float],
    blink_series: Sequence[float],
    pitch_series: Sequence[float],
    fps: float,
    cal_cfg: dict | None = None,
) -> dict:
    """Calibrate EAR/blink/pitch over a 5s window; reject & retry if no face or EAR too low."""
    assert fps > 0.0, f"fps must be positive, got {fps}"
    n = len(ear_series)
    assert len(blink_series) == n and len(pitch_series) == n
    cfg = cal_cfg or {}
    win_sec = float(cfg.get("window_sec", 5.0))
    min_valid_ratio = float(cfg.get("min_valid_face_ratio", 0.60))
    min_ear_open = float(cfg.get("min_valid_ear_open", 0.18))
    max_blink_open = float(cfg.get("max_valid_blink_open", 0.35))
    ear_pct = float(cfg.get("ear_open_percentile", 80))
    blink_pct = float(cfg.get("blink_open_percentile", 20))

    win_n = max(1, int(round(fps * win_sec)))
    step_n = max(1, int(round(fps * 1.0)))
    attempts = 0
    reject_reasons: list[str] = []

    max_start = max(0, n - win_n)
    starts = list(range(0, max_start + 1, step_n)) or [0]
    for st in starts:
        en = min(n, st + win_n)
        attempts += 1
        win_len = max(1, en - st)
        ears = [float(v) for v in ear_series[st:en] if not math.isnan(float(v))]
        blinks = [float(v) for v in blink_series[st:en] if not math.isnan(float(v))]
        pitches = [float(v) for v in pitch_series[st:en] if not math.isnan(float(v))]

        face_ratio = len(ears) / win_len
        if face_ratio < min_valid_ratio or len(ears) < 10:
            reject_reasons.append(f"t={st / fps:.1f}s:low_face_ratio({face_ratio:.2f})")
            continue
        ear_open = _percentile(ears, ear_pct)
        blink_open = _percentile(blinks, blink_pct) if blinks else 0.10
        pitch_base = _percentile(pitches, 50.0) if pitches else 0.40

        if ear_open < min_ear_open:
            reject_reasons.append(f"t={st / fps:.1f}s:low_ear({ear_open:.3f})")
            continue
        if blink_open > max_blink_open:
            reject_reasons.append(f"t={st / fps:.1f}s:high_blink({blink_open:.3f})")
            continue

        return {
            "ear_open": round(ear_open, 4),
            "blink_open": round(blink_open, 4),
            "pitch_base": round(pitch_base, 4),
            "accepted": True,
            "window_start_sec": round(st / fps, 2),
            "attempts": attempts,
            "reject_reasons": reject_reasons,
        }

    return {
        "ear_open": float(cfg.get("fallback_ear_open", 0.28)),
        "blink_open": float(cfg.get("fallback_blink_open", 0.10)),
        "pitch_base": float(cfg.get("fallback_pitch_base", 0.40)),
        "accepted": False,
        "window_start_sec": None,
        "attempts": attempts,
        "reject_reasons": reject_reasons,
    }


def _box_center_and_size(box: Sequence[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    assert x2 >= x1 and y2 >= y1, f"Invalid bbox: {box[:4]}"
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(1.0, x2 - x1), max(1.0, y2 - y1)


def is_phone_near_driver(
    phone_box: Sequence[float] | None,
    face_box: Sequence[float] | None,
    hand_boxes: Sequence[Sequence[float]] | None = None,
    max_face_distance_ratio: float = 2.2,
    allow_without_face: bool = False,
) -> bool:
    """Reject dashboard-mounted phones by requiring proximity to face or hands."""
    if phone_box is None:
        return False
    assert max_face_distance_ratio > 0.0
    px, py, pw, ph = _box_center_and_size(phone_box)

    if hand_boxes:
        for hb in hand_boxes:
            hx, hy, hw, hh = _box_center_and_size(hb)
            dist = math.hypot(px - hx, py - hy)
            if dist <= 1.2 * max(hw, hh, pw, ph):
                return True

    if face_box is None:
        return bool(allow_without_face)

    fx, fy, fw, fh = _box_center_and_size(face_box)
    face_scale = max(fw, fh)
    dist = math.hypot(px - fx, py - fy)
    return dist <= max_face_distance_ratio * face_scale


def is_hand_near_ear(
    hands: Sequence[Sequence[Sequence[float]]],
    ear_points: Sequence[Sequence[float]] | None,
    face_box: Sequence[float] | None,
    max_distance_ratio: float,
) -> bool:
    """True if any hand landmark (pixels) is within max_distance_ratio * face size of an ear/cheek point."""
    if not hands or not ear_points or face_box is None:
        return False
    _, _, fw, fh = _box_center_and_size(face_box)
    limit = max_distance_ratio * max(fw, fh)
    return any(math.dist(p, e) <= limit for hand in hands for p in hand for e in ear_points)


def update_hold(hold_sec: float, gap_sec: float, active: bool, dt: float, gap_reset_sec: float) -> tuple[float, float]:
    """Accumulate continuous active time; gaps shorter than gap_reset_sec neither add nor reset."""
    if active:
        return hold_sec + dt, 0.0
    gap_sec += dt
    return (0.0 if gap_sec >= gap_reset_sec else hold_sec), gap_sec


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
    window_valid_ratio: float = 1.0,
    hand_near_ear_sec: float = 0.0,
) -> HybridDecision:
    """Fuse LSTM, eye/head rules, and YOLO branches with explicit per-branch contributions."""
    assert len(lstm_probs) == 3, f"Expected 3-class lstm_probs, got {len(lstm_probs)}"
    assert 0.0 <= window_valid_ratio <= 1.0, f"Invalid window_valid_ratio: {window_valid_ratio}"
    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    cls_thresh = cfg["class_thresholds"]
    min_win_valid = float(cfg.get("raw", {}).get("lstm_routing", {}).get("min_window_valid_ratio", 0.50))

    low_valid_route_yolo = window_valid_ratio < min_win_valid
    use_lstm = branches.enable_lstm and (not low_valid_route_yolo)

    p_lstm_n = float(lstm_probs[0]) if use_lstm else 0.0
    p_lstm_s = float(lstm_probs[1]) if use_lstm else 0.0
    p_lstm_p = float(lstm_probs[2]) if use_lstm else 0.0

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
    elif use_lstm:
        lstm_sleepy = p_lstm_s
        conf_sleepy = p_lstm_s
        sleepy_reason = "lstm_only:sleepy"
    else:
        conf_sleepy = 0.0

    # 2. Phone score (YOLO hold, LSTM + head_down rule, or hand held at the ear)
    yolo_phone = 0.0
    lstm_phone = 0.0
    hand_phone = 0.0
    phone_reason = ""
    if branches.enable_yolo and phone_hold_sec > 0.0:
        yolo_phone = min(0.98, 0.65 + 0.30 * float(last_yolo_conf) + 0.10 * (phone_hold_sec / 2.0))
        conf_phone = yolo_phone
        phone_reason = "low_valid_routed_to_yolo:cell_phone" if low_valid_route_yolo else "yolo:cell_phone"
    elif use_lstm and p_lstm_p >= float(cfg["phone_lstm_prob"]) and (
        (not branches.enable_rules) or head_down_sec >= float(cfg["phone_lstm_head_down_sec"])
    ):
        lstm_phone = p_lstm_p
        conf_phone = p_lstm_p
        phone_reason = "lstm+head_down:phone" if branches.enable_rules else "lstm_only:phone"
    elif branches.enable_rules and hand_near_ear_sec >= float(cfg["hand_near_ear_min_sec"]) - 1e-6:
        hand_phone = float(cfg["hand_near_ear_conf"])
        conf_phone = hand_phone
        phone_reason = "rules:hand_near_ear"
    else:
        conf_phone = 0.0

    conf_normal = max(0.05, 1.0 - max(conf_sleepy, conf_phone))

    if low_valid_route_yolo and branches.enable_yolo and yolo_phone >= float(cls_thresh["phone"]):
        return HybridDecision(
            pred_cls="phone",
            pred_conf=round(conf_phone, 4),
            conf_normal=round(conf_normal, 4),
            conf_sleepy=0.0,
            conf_phone=round(conf_phone, 4),
            lstm_contrib=0.0,
            rules_contrib=0.0,
            yolo_contrib=round(yolo_phone, 4),
            active_branches=("yolo",),
            trigger_reason="low_valid_routed_to_yolo:cell_phone",
            routed_to_yolo_low_valid=True,
        )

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
            routed_to_yolo_low_valid=low_valid_route_yolo,
        )

    scores = {"normal": conf_normal, "sleepy": conf_sleepy, "phone": conf_phone}
    cands = {k: v for k, v in scores.items() if v >= float(cls_thresh[k])}
    pred_cls = max(cands, key=cands.get) if cands else "normal"
    pred_conf = float(scores[pred_cls])

    if pred_cls == "sleepy":
        lstm_c, rules_c, yolo_c = lstm_sleepy, rules_sleepy, 0.0
        reason = sleepy_reason or "sleepy"
    elif pred_cls == "phone":
        lstm_c, rules_c, yolo_c = lstm_phone, (0.1 if "head_down" in phone_reason else hand_phone), yolo_phone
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
        routed_to_yolo_low_valid=low_valid_route_yolo,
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
