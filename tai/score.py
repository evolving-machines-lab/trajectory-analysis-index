"""Decision Index v0.4 scoring engine for Trajectory Analysis Index v0.1.

Implements:
  - Per-question chance-normalized skill:
      * noul: balanced accuracy normalized by chance (0.5)
      * choice: macro-F1 (when classes repeat) / accuracy normalized by chance
      * locate_step: found±tolerance (default ±3) + exact step match normalized by chance
      * score: Brier skill (1 - 4 * Brier) + AUROC reporting
  - Strict coverage penalty (missing / errored predictions contribute 0.0)
  - 5 equal-weight pillars (0.20 each) + geometric-mean Breadth
  - Stock-model linear scale equating (when >= 2 designated untuned stock anchors exist; identity fallback)
  - Full Score = 0.60 * Private_Same_Equated + 0.40 * Private_Unseen_Equated (Public Dev = 0%)
  - 10-bin Calibration reliability curve (ECE, Brier, acc, conf, bins)
  - 2,000-resample cluster bootstrap over `group_id` for 95% CIs and automatic `tie_group` ranking
  - Contamination detector (public-vs-private gap + per-bucket outlier z-score) with undisclosed bucket exclusion
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from tai import CANONICAL_PILLARS

DEFAULT_TIE_MARGIN = 1.5
PRIVATE_SAME_WEIGHT = 0.60
PRIVATE_UNSEEN_WEIGHT = 0.40


@dataclass
class QuestionEvalRecord:
    """Evaluated atomic record for one (request_id, question_id) pair."""

    request_id: str
    group_id: str
    bucket: str | None
    pillar: str
    qtype: str
    chance: float
    covered: bool
    # Raw correctness/outcome metrics (for covered items)
    correct: float  # 0..1
    found_pm3: float  # locate_step only
    exact_step: float  # locate_step only
    y_true: float  # binary/continuous target in [0, 1] for calibration/Brier/bal_acc
    p_pred: float  # calibrated probability/confidence in [0, 1]
    brier: float  # (p_pred - y_true)^2
    gold_label: str = ""
    pred_label: str = ""


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def evaluate_question_record(
    row: dict[str, Any],
    q: dict[str, Any],
    result_row: dict[str, Any] | None,
) -> QuestionEvalRecord:
    """Evaluate a single question against ground truth with strict missing=0.0 coverage handling."""
    qid = str(q["id"])
    qtype = str(q["type"])
    pillar = str(q["pillar"])
    gold = (row.get("gold") or {}).get(qid) or {}
    meta = row.get("meta") or {}
    group_id = str(meta.get("group_id") or row["request_id"])
    bucket = meta.get("private_source_bucket")

    default_chance = 0.5
    if qtype == "choice" and q.get("options"):
        default_chance = 1.0 / max(1, len(q["options"]))
    elif qtype == "locate_step" and q.get("candidate_steps"):
        default_chance = 1.0 / max(1, len(q["candidate_steps"]))
    chance = _clamp01(_safe_float(gold.get("chance"), default_chance))
    if chance >= 0.999:
        chance = 0.5

    ans = None
    if result_row and result_row.get("ok"):
        ans = (result_row.get("answers") or {}).get(qid)

    if not isinstance(ans, dict):
        return QuestionEvalRecord(
            request_id=str(row["request_id"]),
            group_id=group_id,
            bucket=str(bucket) if bucket is not None else None,
            pillar=pillar,
            qtype=qtype,
            chance=chance,
            covered=False,
            correct=0.0,
            found_pm3=0.0,
            exact_step=0.0,
            y_true=0.0,
            p_pred=0.0,
            brier=0.25,
        )

    if qtype == "noul":
        y_bool = bool(gold.get("answer"))
        y_val = 1.0 if y_bool else 0.0
        p = ans.get("probability")
        if p is None and isinstance(ans.get("probs"), dict) and "true" in ans["probs"]:
            p = ans["probs"]["true"]
        if p is None and isinstance(ans.get("value"), bool):
            p = 1.0 if ans["value"] else 0.0
        p_val = _clamp01(_safe_float(p, 0.5))
        pred_bool = bool(ans["value"]) if isinstance(ans.get("value"), bool) else (p_val >= 0.5)
        correct = 1.0 if pred_bool == y_bool else 0.0
        brier = (p_val - y_val) ** 2
        return QuestionEvalRecord(
            request_id=str(row["request_id"]),
            group_id=group_id,
            bucket=str(bucket) if bucket is not None else None,
            pillar=pillar,
            qtype=qtype,
            chance=chance,
            covered=True,
            correct=correct,
            found_pm3=0.0,
            exact_step=0.0,
            y_true=y_val,
            p_pred=p_val,
            brier=brier,
            gold_label=str(y_bool).lower(),
            pred_label=str(pred_bool).lower(),
        )

    if qtype == "choice":
        gold_lbl = str(gold.get("answer"))
        probs = ans.get("probs") if isinstance(ans.get("probs"), dict) else {}
        pred_lbl = ans.get("value")
        if pred_lbl is None and probs:
            pred_lbl = max(probs.items(), key=lambda kv: _safe_float(kv[1], 0.0))[0]
        pred_lbl_s = str(pred_lbl) if pred_lbl is not None else ""
        correct = 1.0 if pred_lbl_s == gold_lbl else 0.0
        conf = ans.get("confidence")
        if conf is None:
            if probs and pred_lbl_s in probs:
                conf = probs[pred_lbl_s]
            elif probs:
                conf = max(_safe_float(v, 0.0) for v in probs.values())
            else:
                conf = 0.5
        conf_val = _clamp01(_safe_float(conf, 0.5))
        brier = (conf_val - correct) ** 2
        return QuestionEvalRecord(
            request_id=str(row["request_id"]),
            group_id=group_id,
            bucket=str(bucket) if bucket is not None else None,
            pillar=pillar,
            qtype=qtype,
            chance=chance,
            covered=True,
            correct=correct,
            found_pm3=0.0,
            exact_step=0.0,
            y_true=correct,
            p_pred=conf_val,
            brier=brier,
            gold_label=gold_lbl,
            pred_label=pred_lbl_s,
        )

    if qtype == "locate_step":
        gold_step = int(gold.get("step_id") if gold.get("step_id") is not None else gold.get("answer", 1))
        tol = int(gold.get("tolerance") if gold.get("tolerance") is not None else (q.get("tolerance") or 3))
        pred_step_raw = ans.get("step_id")
        if pred_step_raw is None and isinstance(ans.get("value"), int) and not isinstance(ans.get("value"), bool):
            pred_step_raw = ans["value"]
        if pred_step_raw is None and isinstance(ans.get("probs"), dict) and ans["probs"]:
            best_k = max(ans["probs"].items(), key=lambda kv: _safe_float(kv[1], 0.0))[0]
            try:
                pred_step_raw = int(best_k)
            except ValueError:
                pred_step_raw = None
        if pred_step_raw is None:
            return QuestionEvalRecord(
                request_id=str(row["request_id"]),
                group_id=group_id,
                bucket=str(bucket) if bucket is not None else None,
                pillar=pillar,
                qtype=qtype,
                chance=chance,
                covered=False,
                correct=0.0,
                found_pm3=0.0,
                exact_step=0.0,
                y_true=0.0,
                p_pred=0.0,
                brier=0.25,
            )
        pred_step = int(pred_step_raw)
        found = 1.0 if abs(pred_step - gold_step) <= tol else 0.0
        exact = 1.0 if pred_step == gold_step else 0.0
        loc_perf = 0.7 * found + 0.3 * exact
        conf = ans.get("confidence")
        if conf is None and isinstance(ans.get("probs"), dict):
            conf = ans["probs"].get(str(pred_step))
        conf_val = _clamp01(_safe_float(conf, 0.5))
        brier = (conf_val - found) ** 2
        return QuestionEvalRecord(
            request_id=str(row["request_id"]),
            group_id=group_id,
            bucket=str(bucket) if bucket is not None else None,
            pillar=pillar,
            qtype=qtype,
            chance=chance,
            covered=True,
            correct=loc_perf,
            found_pm3=found,
            exact_step=exact,
            y_true=found,
            p_pred=conf_val,
            brier=brier,
            gold_label=str(gold_step),
            pred_label=str(pred_step),
        )

    # score
    y_val = _clamp01(_safe_float(gold.get("answer"), 0.5))
    p_raw = ans.get("value") if ans.get("value") is not None else ans.get("probability")
    p_val = _clamp01(_safe_float(p_raw, 0.5))
    brier = (p_val - y_val) ** 2
    raw_perf = max(0.0, 1.0 - abs(p_val - y_val))
    return QuestionEvalRecord(
        request_id=str(row["request_id"]),
        group_id=group_id,
        bucket=str(bucket) if bucket is not None else None,
        pillar=pillar,
        qtype=qtype,
        chance=chance,
        covered=True,
        correct=raw_perf,
        found_pm3=0.0,
        exact_step=0.0,
        y_true=y_val,
        p_pred=p_val,
        brier=brier,
    )


def compute_auroc(y_true: list[float], y_score: list[float]) -> float | None:
    """Exact rank-based AUROC for binary targets (`y >= 0.5` vs `y < 0.5`); returns None if single-class."""
    pos = [s for y, s in zip(y_true, y_score) if y >= 0.5]
    neg = [s for y, s in zip(y_true, y_score) if y < 0.5]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _macro_f1(recs: list[QuestionEvalRecord]) -> float:
    classes = sorted({r.gold_label for r in recs if r.gold_label})
    if len(classes) < 2:
        return float(np.mean([r.correct for r in recs])) if recs else 0.0
    f1s: list[float] = []
    for c in classes:
        tp = sum(1 for r in recs if r.gold_label == c and r.pred_label == c)
        fp = sum(1 for r in recs if r.gold_label != c and r.pred_label == c)
        fn = sum(1 for r in recs if r.gold_label == c and r.pred_label != c)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def compute_type_metrics(recs: list[QuestionEvalRecord]) -> dict[str, float]:
    """Compute chance-normalized skill (0..100) and raw performance (0..100) for homogeneous qtype records.

    Applies strict coverage penalty: missing/errored items contribute 0.0 to skill and raw performance.
    """
    n_total = len(recs)
    if n_total == 0:
        return {"skill": 0.0, "raw": 0.0, "coverage": 0.0, "n": 0.0}

    cov = [r for r in recs if r.covered]
    n_cov = len(cov)
    coverage = n_cov / float(n_total)
    if n_cov == 0:
        return {"skill": 0.0, "raw": 0.0, "coverage": 0.0, "n": float(n_total)}

    qtype = recs[0].qtype
    mean_chance = float(np.mean([r.chance for r in cov]))
    denom = max(1e-6, 1.0 - mean_chance)

    if qtype == "noul":
        pos = [r for r in cov if r.y_true >= 0.5]
        neg = [r for r in cov if r.y_true < 0.5]
        if pos and neg:
            tpr = float(np.mean([r.correct for r in pos]))
            tnr = float(np.mean([r.correct for r in neg]))
            perf = 0.5 * (tpr + tnr)
        else:
            perf = float(np.mean([r.correct for r in cov]))
        skill_cov = max(0.0, min(100.0, 100.0 * (perf - mean_chance) / denom))
        return {
            "skill": coverage * skill_cov,
            "raw": coverage * (100.0 * perf),
            "bal_acc": coverage * (100.0 * perf),
            "coverage": coverage,
            "n": float(n_total),
        }

    if qtype == "choice":
        acc = float(np.mean([r.correct for r in cov]))
        classes = {r.gold_label for r in cov if r.gold_label}
        if len(classes) >= 2 and len(cov) >= 2 * len(classes):
            mf1 = _macro_f1(cov)
            perf = 0.5 * acc + 0.5 * mf1
        else:
            mf1 = acc
            perf = acc
        skill_cov = max(0.0, min(100.0, 100.0 * (perf - mean_chance) / denom))
        return {
            "skill": coverage * skill_cov,
            "raw": coverage * (100.0 * acc),
            "acc": coverage * (100.0 * acc),
            "macro_f1": coverage * (100.0 * mf1),
            "coverage": coverage,
            "n": float(n_total),
        }

    if qtype == "locate_step":
        found = float(np.mean([r.found_pm3 for r in cov]))
        exact = float(np.mean([r.exact_step for r in cov]))
        perf = float(np.mean([r.correct for r in cov]))  # 0.7 * found_pm3 + 0.3 * exact_step
        skill_cov = max(0.0, min(100.0, 100.0 * (perf - mean_chance) / denom))
        return {
            "skill": coverage * skill_cov,
            "raw": coverage * (100.0 * found),
            "found_pm3": coverage * (100.0 * found),
            "exact_step": coverage * (100.0 * exact),
            "coverage": coverage,
            "n": float(n_total),
        }

    # score
    mean_brier = float(np.mean([r.brier for r in cov]))
    brier_skill = max(0.0, min(100.0, 100.0 * (1.0 - 4.0 * mean_brier)))
    auroc = compute_auroc([r.y_true for r in cov], [r.p_pred for r in cov])
    raw_perf = float(np.mean([r.correct for r in cov]))
    out = {
        "skill": coverage * brier_skill,
        "raw": coverage * (100.0 * raw_perf),
        "brier": mean_brier,
        "coverage": coverage,
        "n": float(n_total),
    }
    if auroc is not None:
        out["auroc"] = 100.0 * auroc
    return out


def compute_pillar_and_composite(records: list[QuestionEvalRecord]) -> dict[str, Any]:
    """Compute 5 equal-weight pillar scores, composite split score, raw score, breadth, and coverage."""
    by_pillar: dict[str, list[QuestionEvalRecord]] = defaultdict(list)
    for r in records:
        by_pillar[r.pillar].append(r)

    pillar_skills: dict[str, float] = {}
    pillar_raws: dict[str, float] = {}
    present_pillars: list[str] = []

    for p in CANONICAL_PILLARS:
        precs = by_pillar.get(p) or []
        if not precs:
            pillar_skills[p] = 0.0
            pillar_raws[p] = 0.0
            continue
        present_pillars.append(p)
        by_type: dict[str, list[QuestionEvalRecord]] = defaultdict(list)
        for r in precs:
            by_type[r.qtype].append(r)
        # Weight each question type inside a pillar by its question count
        tot_n = len(precs)
        w_skill = 0.0
        w_raw = 0.0
        for trecs in by_type.values():
            tm = compute_type_metrics(trecs)
            frac = len(trecs) / float(tot_n)
            w_skill += frac * tm["skill"]
            w_raw += frac * tm["raw"]
        pillar_skills[p] = w_skill
        pillar_raws[p] = w_raw

    if present_pillars:
        composite = float(np.mean([pillar_skills[p] for p in present_pillars]))
        raw_comp = float(np.mean([pillar_raws[p] for p in present_pillars]))
        geomean_inputs = [max(0.0, pillar_skills[p]) for p in present_pillars]
        breadth = float(math.prod(geomean_inputs) ** (1.0 / len(geomean_inputs))) if all(v > 0 for v in geomean_inputs) else 0.0
    else:
        composite = 0.0
        raw_comp = 0.0
        breadth = 0.0

    n_total = len(records)
    n_cov = sum(1 for r in records if r.covered)
    coverage = (n_cov / float(n_total)) if n_total > 0 else 0.0

    return {
        "composite": composite,
        "raw": raw_comp,
        "breadth": breadth,
        "coverage": coverage,
        "pillars": pillar_skills,
        "pillars_raw": pillar_raws,
        "present_pillars": present_pillars,
    }


def compute_calibration(records: list[QuestionEvalRecord], n_bins: int = 10) -> dict[str, Any]:
    """Compute 10-bin calibration reliability curve (ECE, Brier, acc, conf, n, bins)."""
    cov = [r for r in records if r.covered]
    n = len(cov)
    bins_out: list[dict[str, Any]] = []
    if n == 0:
        for b in range(n_bins):
            bins_out.append(
                {
                    "lo": round(b / n_bins, 2),
                    "hi": round((b + 1) / n_bins, 2),
                    "count": 0,
                    "conf": 0.0,
                    "acc": 0.0,
                }
            )
        return {"ece": 0.0, "brier": 0.25, "acc": 0.0, "conf": 0.0, "n": 0, "bins": bins_out}

    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        if b == n_bins - 1:
            in_bin = [r for r in cov if lo <= r.p_pred <= hi]
        else:
            in_bin = [r for r in cov if lo <= r.p_pred < hi]
        cnt = len(in_bin)
        if cnt > 0:
            mean_conf = float(np.mean([r.p_pred for r in in_bin]))
            mean_acc = float(np.mean([r.y_true for r in in_bin]))
            ece += (cnt / float(n)) * abs(mean_acc - mean_conf)
        else:
            mean_conf = 0.0
            mean_acc = 0.0
        bins_out.append(
            {
                "lo": round(lo, 2),
                "hi": round(hi, 2),
                "count": cnt,
                "conf": round(mean_conf, 4),
                "acc": round(mean_acc, 4),
            }
        )

    brier = float(np.mean([r.brier for r in cov]))
    acc = float(np.mean([r.y_true for r in cov]))
    conf = float(np.mean([r.p_pred for r in cov]))
    return {
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "acc": round(acc, 4),
        "conf": round(conf, 4),
        "n": n,
        "bins": bins_out,
    }


def fit_stock_equating(
    anchor_pub_scores: list[float],
    anchor_priv_scores: list[float],
) -> dict[str, Any]:
    """Fit mean/sigma linear equating from private split onto public_dev scale using >=2 stock anchors.

    Falls back to identity equating (slope=1.0, intercept=0.0) when fewer than 2 anchors exist.
    """
    if len(anchor_pub_scores) < 2 or len(anchor_priv_scores) < 2 or len(anchor_pub_scores) != len(anchor_priv_scores):
        return {
            "method": "identity_fallback",
            "n_anchors": min(len(anchor_pub_scores), len(anchor_priv_scores)),
            "slope": 1.0,
            "intercept": 0.0,
        }
    pub = np.asarray(anchor_pub_scores, dtype=float)
    priv = np.asarray(anchor_priv_scores, dtype=float)
    mu_pub = float(np.mean(pub))
    mu_priv = float(np.mean(priv))
    sd_pub = float(np.std(pub, ddof=0))
    sd_priv = float(np.std(priv, ddof=0))

    # Additive mean-shift equating (matching HF Decision Index v0.4: a model sitting Δ above stock
    # models' average on a private split gets Δ above their average on the public scale) avoids
    # small-sample variance-ratio amplification when n_anchors is modest.
    slope = 1.0
    intercept = mu_pub - mu_priv
    return {
        "method": "stock_mean_shift",
        "n_anchors": len(anchor_pub_scores),
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "mu_pub": round(mu_pub, 4),
        "mu_priv": round(mu_priv, 4),
        "sd_pub": round(sd_pub, 4),
        "sd_priv": round(sd_priv, 4),
    }


def apply_equating(score: float, eq: dict[str, Any]) -> float:
    return max(0.0, min(100.0, float(eq["slope"]) * float(score) + float(eq["intercept"])))


def detect_contamination_and_filter(
    *,
    public_dev_score: float,
    private_records: list[QuestionEvalRecord],
    peer_bucket_means: dict[str, float] | None = None,
    gap_threshold: float = 18.0,
    z_threshold: float = 3.2,
    bucket_margin_threshold: float = 28.0,
) -> tuple[list[QuestionEvalRecord], dict[str, Any]]:
    """Detect contamination via public-vs-private gap and per-bucket outlier z-score.

    Excludes statistical outlier private buckets from scoring while NEVER leaking bucket IDs or source names.
    Returns `(filtered_private_records, contamination_report)`.
    """
    by_bucket: dict[str, list[QuestionEvalRecord]] = defaultdict(list)
    for r in private_records:
        if r.bucket is not None:
            by_bucket[r.bucket].append(r)

    excluded_buckets: set[str] = set()
    if len(by_bucket) >= 3:
        bucket_scores: dict[str, float] = {
            b: compute_pillar_and_composite(recs)["composite"] for b, recs in by_bucket.items()
        }
        # Compute residuals vs peer mean if peers provided, else raw bucket scores
        vals_map: dict[str, float] = {}
        for b, sc in bucket_scores.items():
            if peer_bucket_means and b in peer_bucket_means:
                vals_map[b] = sc - peer_bucket_means[b]
            else:
                vals_map[b] = sc

        # Leave-one-out z-score so a single massive outlier cannot inflate its own SD
        for b, val in vals_map.items():
            others = [v for k, v in vals_map.items() if k != b]
            if len(others) < 2:
                continue
            mu = float(np.mean(others))
            sd = float(np.std(others, ddof=0))
            diff = val - mu
            z = (diff / sd) if sd > 1e-6 else (float("inf") if diff > bucket_margin_threshold else 0.0)
            if z > z_threshold and diff > bucket_margin_threshold:
                excluded_buckets.add(b)

    filtered = [r for r in private_records if r.bucket not in excluded_buckets]
    # Never drop everything; guard against degenerate exclusion
    if not filtered and private_records:
        filtered = list(private_records)
        excluded_buckets.clear()

    priv_comp = compute_pillar_and_composite(filtered)["composite"] if filtered else 0.0
    gap = public_dev_score - priv_comp
    gap_flagged = bool(private_records and gap > gap_threshold)
    flagged = gap_flagged or len(excluded_buckets) > 0

    notes: list[str] = []
    if gap_flagged:
        notes.append(f"Public-dev vs private split gap ({gap:.1f} pts) exceeds anomaly threshold ({gap_threshold:.1f} pts).")
    if excluded_buckets:
        notes.append(
            f"{len(excluded_buckets)} undisclosed private source bucket(s) excluded due to statistical outlier score."
        )

    report = {
        "flagged": flagged,
        "excluded_buckets_count": len(excluded_buckets),
        "note": " ".join(notes) if notes else None,
    }
    return filtered, report


def _cluster_bootstrap_split(
    records: list[QuestionEvalRecord],
    rng: np.random.Generator,
    n_boot: int,
) -> np.ndarray:
    """Fast cluster bootstrap over `group_id` returning array of shape `(n_boot,)` of composite split scores."""
    if not records:
        return np.zeros(n_boot, dtype=float)
    by_group: dict[str, list[QuestionEvalRecord]] = defaultdict(list)
    for r in records:
        by_group[r.group_id].append(r)
    groups = list(by_group.values())
    g_n = len(groups)
    if g_n == 1:
        val = compute_pillar_and_composite(records)["composite"]
        return np.full(n_boot, val, dtype=float)

    # Precompute per-group, per-pillar vectorized aggregates for fast 2,000-resample bootstrap
    # Each group contributes to each (pillar, qtype) sufficient stats:
    #   noul: [tp, p_tot, tn, n_tot, cov_n, tot_n, chance_sum]
    #   choice / locate_step / score: [perf_sum, cov_n, tot_n, chance_sum, brier_sum]
    p_idx = {p: i for i, p in enumerate(CANONICAL_PILLARS)}
    n_p = len(CANONICAL_PILLARS)

    # Accumulate per-group sufficient arrays per pillar
    noul_tp = np.zeros((g_n, n_p), dtype=float)
    noul_p = np.zeros((g_n, n_p), dtype=float)
    noul_tn = np.zeros((g_n, n_p), dtype=float)
    noul_n = np.zeros((g_n, n_p), dtype=float)
    noul_cov = np.zeros((g_n, n_p), dtype=float)
    noul_tot = np.zeros((g_n, n_p), dtype=float)
    noul_ch = np.zeros((g_n, n_p), dtype=float)

    other_perf = np.zeros((g_n, n_p), dtype=float)
    other_cov = np.zeros((g_n, n_p), dtype=float)
    other_tot = np.zeros((g_n, n_p), dtype=float)
    other_ch = np.zeros((g_n, n_p), dtype=float)

    score_brier = np.zeros((g_n, n_p), dtype=float)
    score_cov = np.zeros((g_n, n_p), dtype=float)
    score_tot = np.zeros((g_n, n_p), dtype=float)

    for gi, grecs in enumerate(groups):
        for r in grecs:
            pi = p_idx.get(r.pillar)
            if pi is None:
                continue
            if r.qtype == "noul":
                noul_tot[gi, pi] += 1.0
                if r.covered:
                    noul_cov[gi, pi] += 1.0
                    noul_ch[gi, pi] += r.chance
                    if r.y_true >= 0.5:
                        noul_p[gi, pi] += 1.0
                        noul_tp[gi, pi] += r.correct
                    else:
                        noul_n[gi, pi] += 1.0
                        noul_tn[gi, pi] += r.correct
            elif r.qtype == "score":
                score_tot[gi, pi] += 1.0
                if r.covered:
                    score_cov[gi, pi] += 1.0
                    score_brier[gi, pi] += r.brier
            else:
                # choice / locate_step
                other_tot[gi, pi] += 1.0
                if r.covered:
                    other_cov[gi, pi] += 1.0
                    other_perf[gi, pi] += r.correct
                    other_ch[gi, pi] += r.chance

    # Draw bootstrap weight matrix W of shape (n_boot, g_n) via multinomial / integer index counts
    idx = rng.integers(0, g_n, size=(n_boot, g_n))
    # Build counts matrix W[b, g] using bincount-like scatter
    W = np.zeros((n_boot, g_n), dtype=float)
    np.add.at(W, (np.arange(n_boot)[:, None], idx), 1.0)

    # Matrix multiply W @ per-group matrices -> shape (n_boot, n_p)
    b_noul_tot = W @ noul_tot
    b_noul_cov = W @ noul_cov
    b_noul_tp = W @ noul_tp
    b_noul_p = W @ noul_p
    b_noul_tn = W @ noul_tn
    b_noul_n = W @ noul_n
    b_noul_ch = W @ noul_ch

    b_oth_tot = W @ other_tot
    b_oth_cov = W @ other_cov
    b_oth_perf = W @ other_perf
    b_oth_ch = W @ other_ch

    b_sc_tot = W @ score_tot
    b_sc_cov = W @ score_cov
    b_sc_brier = W @ score_brier

    # Compute per-type skills (shape n_boot x n_p)
    with np.errstate(divide="ignore", invalid="ignore"):
        # noul balanced accuracy
        tpr = np.where(b_noul_p > 0, b_noul_tp / b_noul_p, 0.0)
        tnr = np.where(b_noul_n > 0, b_noul_tn / b_noul_n, 0.0)
        both = (b_noul_p > 0) & (b_noul_n > 0)
        acc_noul = np.where(b_noul_cov > 0, (b_noul_tp + b_noul_tn) / b_noul_cov, 0.0)
        bal_acc = np.where(both, 0.5 * (tpr + tnr), acc_noul)
        ch_noul = np.where(b_noul_cov > 0, b_noul_ch / b_noul_cov, 0.5)
        noul_skill = np.where(
            b_noul_tot > 0,
            (b_noul_cov / b_noul_tot) * (100.0 * (bal_acc - ch_noul) / np.maximum(1e-6, 1.0 - ch_noul)),
            0.0,
        )

        # other (choice/locate_step)
        perf_oth = np.where(b_oth_cov > 0, b_oth_perf / b_oth_cov, 0.0)
        ch_oth = np.where(b_oth_cov > 0, b_oth_ch / b_oth_cov, 0.25)
        oth_skill = np.where(
            b_oth_tot > 0,
            (b_oth_cov / b_oth_tot) * (100.0 * (perf_oth - ch_oth) / np.maximum(1e-6, 1.0 - ch_oth)),
            0.0,
        )

        # score
        mean_brier = np.where(b_sc_cov > 0, b_sc_brier / b_sc_cov, 0.25)
        sc_skill = np.where(
            b_sc_tot > 0,
            (b_sc_cov / b_sc_tot) * (100.0 * (1.0 - 4.0 * mean_brier)),
            0.0,
        )

        tot_p = b_noul_tot + b_oth_tot + b_sc_tot
        pillar_skill = np.where(
            tot_p > 0,
            (b_noul_tot * noul_skill + b_oth_tot * oth_skill + b_sc_tot * sc_skill) / tot_p,
            0.0,
        )
        present = (tot_p > 0).astype(float)
        n_present = np.maximum(1.0, present.sum(axis=1))
        composite = (pillar_skill * present).sum(axis=1) / n_present

    return composite


def compute_efficiency(result_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate median/p95 latency, USD cost per 100 trajectories, mean tokens, and mean tool calls."""
    if not result_rows:
        return {
            "median_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "cost_per_100_usd": 0.0,
            "mean_tokens": 0.0,
            "mean_tool_calls": 0.0,
        }
    lats = [float((r.get("usage") or {}).get("latency_ms") or 0.0) for r in result_rows]
    costs = [float((r.get("usage") or {}).get("cost_usd") or 0.0) for r in result_rows]
    toks = [
        int((r.get("usage") or {}).get("input_tokens") or 0) + int((r.get("usage") or {}).get("output_tokens") or 0)
        for r in result_rows
    ]
    tools = [int((r.get("usage") or {}).get("tool_calls") or 0) for r in result_rows]
    return {
        "median_latency_ms": round(float(np.median(lats)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        "cost_per_100_usd": round(float(np.mean(costs)) * 100.0, 4),
        "mean_tokens": round(float(np.mean(toks)), 1),
        "mean_tool_calls": round(float(np.mean(tools)), 2),
    }


def assign_tie_groups(
    scored_systems: list[dict[str, Any]],
    boot_samples_by_system: dict[str, np.ndarray] | None = None,
    tie_margin: float = DEFAULT_TIE_MARGIN,
) -> list[dict[str, Any]]:
    """Sort systems by `scores.full` descending and assign `tie_group` (1-indexed)."""
    ordered = sorted(scored_systems, key=lambda s: float(s["scores"]["full"]), reverse=True)
    if not ordered:
        return ordered

    current_group = 1
    leader = ordered[0]
    leader["scores"]["tie_group"] = current_group

    for sys_entry in ordered[1:]:
        diff_point = float(leader["scores"]["full"]) - float(sys_entry["scores"]["full"])
        is_tied = diff_point <= tie_margin

        if not is_tied:
            current_group += 1
            leader = sys_entry
        sys_entry["scores"]["tie_group"] = current_group

    return ordered


def score_all_systems(
    *,
    suites: dict[str, list[dict[str, Any]]],
    system_results: dict[str, dict[str, list[dict[str, Any]]]],
    system_metadata: dict[str, dict[str, Any]] | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    tie_margin: float = DEFAULT_TIE_MARGIN,
    gap_threshold: float = 18.0,
    z_threshold: float = 3.2,
) -> dict[str, Any]:
    """Score all systems across public_dev, private_same, and private_unseen with equating & bootstrap CIs.

    Args:
        suites: mapping `split_name -> list[SuiteRow dict]` (`public_dev`, `private_same`, `private_unseen`).
        system_results: mapping `system_id -> {split_name -> list[ResultRow dict]}`.
        system_metadata: optional metadata per system_id (`name`, `org`, `track`, `is_stock_anchor`, etc.).
        n_boot: cluster bootstrap resamples (default 2000).
    """
    meta_map = system_metadata or {}
    splits = ("public_dev", "private_same", "private_unseen")

    # Index results per (system_id, split) by request_id
    records_by_sys: dict[str, dict[str, list[QuestionEvalRecord]]] = {}
    all_res_rows_by_sys: dict[str, list[dict[str, Any]]] = {}

    for sys_id, split_map in system_results.items():
        records_by_sys[sys_id] = {}
        all_rows: list[dict[str, Any]] = []
        for sp in splits:
            suite_rows = suites.get(sp) or []
            res_list = split_map.get(sp) or []
            all_rows.extend(res_list)
            res_by_rid = {str(r["request_id"]): r for r in res_list}
            recs: list[QuestionEvalRecord] = []
            for srow in suite_rows:
                rid = str(srow["request_id"])
                rrow = res_by_rid.get(rid)
                for q in srow.get("questions") or []:
                    recs.append(evaluate_question_record(srow, q, rrow))
            records_by_sys[sys_id][sp] = recs
        all_res_rows_by_sys[sys_id] = all_rows

    # Compute peer bucket means across all systems for contamination residual check
    bucket_scores_pool: dict[str, list[float]] = defaultdict(list)
    for sys_id, sp_recs in records_by_sys.items():
        priv_recs = (sp_recs.get("private_same") or []) + (sp_recs.get("private_unseen") or [])
        by_b: dict[str, list[QuestionEvalRecord]] = defaultdict(list)
        for r in priv_recs:
            if r.bucket is not None:
                by_b[r.bucket].append(r)
        for b, brecs in by_b.items():
            bucket_scores_pool[b].append(compute_pillar_and_composite(brecs)["composite"])
    peer_bucket_means = {b: float(np.mean(vals)) for b, vals in bucket_scores_pool.items() if vals}

    # First pass: compute raw split scores + contamination filtering per system
    prelim: dict[str, dict[str, Any]] = {}
    for sys_id in system_results:
        pub_recs = records_by_sys[sys_id].get("public_dev") or []
        ps_recs = records_by_sys[sys_id].get("private_same") or []
        pu_recs = records_by_sys[sys_id].get("private_unseen") or []

        pub_stats = compute_pillar_and_composite(pub_recs)
        all_priv_recs = ps_recs + pu_recs
        filtered_priv, contam = detect_contamination_and_filter(
            public_dev_score=pub_stats["composite"],
            private_records=all_priv_recs,
            peer_bucket_means=peer_bucket_means if len(system_results) >= 2 else None,
            gap_threshold=gap_threshold,
            z_threshold=z_threshold,
        )
        # Split filtered private records back into same / unseen
        kept_ids = {(r.request_id, r.pillar, r.qtype, r.bucket) for r in filtered_priv}
        ps_kept = [r for r in ps_recs if (r.request_id, r.pillar, r.qtype, r.bucket) in kept_ids]
        pu_kept = [r for r in pu_recs if (r.request_id, r.pillar, r.qtype, r.bucket) in kept_ids]

        ps_stats = compute_pillar_and_composite(ps_kept)
        pu_stats = compute_pillar_and_composite(pu_kept)
        prelim[sys_id] = {
            "pub_recs": pub_recs,
            "ps_recs": ps_kept,
            "pu_recs": pu_kept,
            "pub": pub_stats,
            "ps": ps_stats,
            "pu": pu_stats,
            "contamination": contam,
        }

    # Fit stock-model linear equating on untuned stock anchors (when >= 2 anchors exist)
    anchor_ids = [
        sys_id
        for sys_id in system_results
        if bool((meta_map.get(sys_id) or {}).get("is_stock_anchor"))
        and prelim[sys_id]["pub"]["coverage"] > 0
        and prelim[sys_id]["ps"]["coverage"] > 0
        and prelim[sys_id]["pu"]["coverage"] > 0
    ]
    eq_same = fit_stock_equating(
        [prelim[sid]["pub"]["composite"] for sid in anchor_ids],
        [prelim[sid]["ps"]["composite"] for sid in anchor_ids],
    )
    eq_unseen = fit_stock_equating(
        [prelim[sid]["pub"]["composite"] for sid in anchor_ids],
        [prelim[sid]["pu"]["composite"] for sid in anchor_ids],
    )

    # Second pass: apply equating, 60/40 weighting, calibration, efficiency, and 2000-resample cluster bootstrap
    scored_systems: list[dict[str, Any]] = []
    boot_full_by_sys: dict[str, np.ndarray] = {}

    for sys_id in system_results:
        p = prelim[sys_id]
        pub_s = p["pub"]["composite"]
        ps_eq = apply_equating(p["ps"]["composite"], eq_same) if p["ps_recs"] else 0.0
        pu_eq = apply_equating(p["pu"]["composite"], eq_unseen) if p["pu_recs"] else 0.0

        has_ps = bool(p["ps_recs"])
        has_pu = bool(p["pu_recs"])
        if has_ps and has_pu:
            full_score = PRIVATE_SAME_WEIGHT * ps_eq + PRIVATE_UNSEEN_WEIGHT * pu_eq
            raw_full = PRIVATE_SAME_WEIGHT * p["ps"]["raw"] + PRIVATE_UNSEEN_WEIGHT * p["pu"]["raw"]
        elif has_ps:
            full_score = ps_eq
            raw_full = p["ps"]["raw"]
        elif has_pu:
            full_score = pu_eq
            raw_full = p["pu"]["raw"]
        else:
            # No private splits loaded yet; report 0.0 headline full score (Public Dev = 0%)
            full_score = 0.0
            raw_full = 0.0

        # Pillar scores on 60/40 private blend (equated scale per split)
        pillars_out: dict[str, float] = {}
        for pil in CANONICAL_PILLARS:
            ps_p = apply_equating(p["ps"]["pillars"][pil], eq_same) if has_ps else 0.0
            pu_p = apply_equating(p["pu"]["pillars"][pil], eq_unseen) if has_pu else 0.0
            if has_ps and has_pu:
                pillars_out[pil] = round(PRIVATE_SAME_WEIGHT * ps_p + PRIVATE_UNSEEN_WEIGHT * pu_p, 2)
            elif has_ps:
                pillars_out[pil] = round(ps_p, 2)
            elif has_pu:
                pillars_out[pil] = round(pu_p, 2)
            else:
                pillars_out[pil] = round(p["pub"]["pillars"][pil], 2)

        geomean_vals = [max(0.0, pillars_out[pil]) for pil in CANONICAL_PILLARS]
        breadth = (
            float(math.prod(geomean_vals) ** (1.0 / len(geomean_vals)))
            if all(v > 0 for v in geomean_vals)
            else 0.0
        )

        # Shared seed per split ensures paired bootstrap comparisons across systems!
        rng_ps = np.random.default_rng(seed)
        rng_pu = np.random.default_rng(seed + 1009)
        boot_ps_arr = (
            float(eq_same["slope"]) * _cluster_bootstrap_split(p["ps_recs"], rng_ps, n_boot)
            + float(eq_same["intercept"])
            if has_ps
            else np.zeros(n_boot, dtype=float)
        )
        boot_pu_arr = (
            float(eq_unseen["slope"]) * _cluster_bootstrap_split(p["pu_recs"], rng_pu, n_boot)
            + float(eq_unseen["intercept"])
            if has_pu
            else np.zeros(n_boot, dtype=float)
        )
        if has_ps and has_pu:
            boot_full = PRIVATE_SAME_WEIGHT * boot_ps_arr + PRIVATE_UNSEEN_WEIGHT * boot_pu_arr
        elif has_ps:
            boot_full = boot_ps_arr
        elif has_pu:
            boot_full = boot_pu_arr
        else:
            boot_full = np.zeros(n_boot, dtype=float)

        boot_full_by_sys[sys_id] = boot_full
        ci_lo = round(float(np.percentile(boot_full, 2.5)), 2)
        ci_hi = round(float(np.percentile(boot_full, 97.5)), 2)

        # Calibration over private splits (falling back to public_dev if private empty)
        cal_recs = (p["ps_recs"] + p["pu_recs"]) or p["pub_recs"]
        calibration = compute_calibration(cal_recs, n_bins=10)
        efficiency = compute_efficiency(all_res_rows_by_sys[sys_id])

        cov_pub = round(p["pub"]["coverage"], 4)
        cov_ps = round(p["ps"]["coverage"], 4)
        cov_pu = round(p["pu"]["coverage"], 4)
        all_recs = p["pub_recs"] + p["ps_recs"] + p["pu_recs"]
        cov_overall = round(
            (sum(1 for r in all_recs if r.covered) / float(len(all_recs))) if all_recs else 0.0,
            4,
        )

        m = meta_map.get(sys_id) or {}
        track = str(m.get("track") or (all_res_rows_by_sys[sys_id][0].get("track") if all_res_rows_by_sys[sys_id] else "C"))
        track_labels = {"A": "Decision Model", "B": "Fixed-Harness LLM", "C": "Open Agent"}

        scored_systems.append(
            {
                "system_id": sys_id,
                "name": str(m.get("name") or sys_id),
                "org": str(m.get("org") or "Community"),
                "track": track,
                "track_label": str(m.get("track_label") or track_labels.get(track, "Open Agent")),
                "subtype": str(m.get("subtype") or track_labels.get(track, "Open Agent")),
                "open_weights": bool(m.get("open_weights", False)),
                "base_model": str(m.get("base_model") or "Unspecified"),
                "harness": str(m.get("harness") or "Default"),
                "repo_url": m.get("repo_url"),
                "badge": str(m.get("badge") or ("Open" if m.get("open_weights") else "API")),
                "is_stock_anchor": bool(m.get("is_stock_anchor", False)),
                "scores": {
                    "full": round(full_score, 2),
                    "full_ci": [ci_lo, ci_hi],
                    "tie_group": 1,
                    "public_dev": round(pub_s, 2),
                    "private_same": round(ps_eq, 2),
                    "private_unseen": round(pu_eq, 2),
                    "breadth": round(breadth, 2),
                    "raw_full": round(raw_full, 2),
                },
                "pillars": pillars_out,
                "calibration": calibration,
                "efficiency": efficiency,
                "coverage": {
                    "public_dev": cov_pub,
                    "private_same": cov_ps,
                    "private_unseen": cov_pu,
                    "overall": cov_overall,
                },
                "contamination": p["contamination"],
                "long_horizon": m.get("long_horizon"),
            }
        )

    ranked = assign_tie_groups(scored_systems, boot_samples_by_system=boot_full_by_sys, tie_margin=tie_margin)
    return {
        "equating": {
            "private_same": eq_same,
            "private_unseen": eq_unseen,
            "anchor_ids": anchor_ids,
        },
        "tie_margin": tie_margin,
        "n_boot": n_boot,
        "systems": ranked,
    }
