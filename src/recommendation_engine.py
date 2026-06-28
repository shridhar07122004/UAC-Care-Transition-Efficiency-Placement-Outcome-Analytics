"""
src/recommendation_engine.py
-----------------------------
Phase 7 — AI-Powered Recommendation Engine
===========================================
Generates prioritised, evidence-based operational recommendations from
current KPI values, bottleneck alerts, and historical trends.

Architecture
------------
Each recommendation is produced by an independent rule function.
Rules evaluate KPI thresholds and recent trends, then return a
structured record with a numeric priority score (lower = more urgent).

Output schema
-------------
{
  "priority"     : int   — 1 (Critical) → 5 (Informational)
  "risk_level"   : str   — "Critical" | "High" | "Medium" | "Low"
  "category"     : str   — operational domain
  "icon"         : str   — emoji for UI display
  "title"        : str   — short action title
  "description"  : str   — evidence-based problem statement
  "action"       : str   — concrete recommended steps
  "metric"       : str   — primary KPI driving the recommendation
  "metric_value" : float — current value of that KPI
  "metric_target": float — target / threshold value
}
"""

from __future__ import annotations

import logging
from typing import List

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Risk levels and thresholds
# ---------------------------------------------------------------------------
RISK_CRITICAL = "Critical"
RISK_HIGH     = "High"
RISK_MEDIUM   = "Medium"
RISK_LOW      = "Low"

# Thresholds calibrated to real HHS UAC data
TRANSFER_EFF_CRITICAL   = 30.0
TRANSFER_EFF_HIGH       = 50.0
DISCHARGE_EFF_CRITICAL  = 1.5
DISCHARGE_EFF_HIGH      = 3.5
THROUGHPUT_CRITICAL     = 40.0
THROUGHPUT_LOW          = 70.0
HHS_PEAK_PCT_CRITICAL   = 0.90
HHS_PEAK_PCT_HIGH       = 0.75
CBP_PEAK_PCT_HIGH       = 0.75
BACKLOG_RISING_DAYS     = 7

_RISK_ORDER = {RISK_CRITICAL: 0, RISK_HIGH: 1, RISK_MEDIUM: 2, RISK_LOW: 3}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_recommendations(df: pd.DataFrame, kpis: dict) -> List[dict]:
    """
    Generate a complete set of evidence-based operational recommendations.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched DataFrame from feature_engineering.engineer_features().
    kpis : dict
        Output of kpi_engine.compute_kpis().

    Returns
    -------
    List[dict]
        Recommendations sorted by priority (most urgent first).
    """
    recs: List[dict] = []

    recs.extend(_rec_transfer_efficiency(df, kpis))
    recs.extend(_rec_discharge_effectiveness(df, kpis))
    recs.extend(_rec_backlog(df, kpis))
    recs.extend(_rec_throughput(kpis))
    recs.extend(_rec_hhs_population(df, kpis))
    recs.extend(_rec_cbp_population(df, kpis))
    recs.extend(_rec_outcome_stability(df))
    recs.extend(_rec_positive_feedback(kpis))

    # Sort: by priority score, then risk level
    recs.sort(key=lambda x: (x["priority"], _RISK_ORDER.get(x["risk_level"], 4)))

    logger.info("Recommendation engine: %d recommendations generated.", len(recs))
    return recs


def get_overall_risk(kpis: dict) -> str:
    """
    Compute the overall operational risk level from KPIs.

    Parameters
    ----------
    kpis : dict

    Returns
    -------
    str : "Critical" | "High" | "Medium" | "Low"
    """
    te = kpis.get("avg_transfer_efficiency",     100.0)
    de = kpis.get("avg_discharge_effectiveness",  10.0)
    tp = kpis.get("avg_throughput_rate",         100.0)
    bl = kpis.get("current_backlog",               0)

    if te < TRANSFER_EFF_CRITICAL or de < DISCHARGE_EFF_CRITICAL:
        return RISK_CRITICAL
    if te < TRANSFER_EFF_HIGH or de < DISCHARGE_EFF_HIGH or tp < THROUGHPUT_CRITICAL:
        return RISK_HIGH
    if tp < THROUGHPUT_LOW or bl > 5000:
        return RISK_MEDIUM
    return RISK_LOW


def get_risk_score(kpis: dict) -> int:
    """
    Return a 0–100 risk index for gauge display.

    100 = maximum risk, 0 = no risk.
    """
    te = kpis.get("avg_transfer_efficiency",    100.0)
    de = kpis.get("avg_discharge_effectiveness", 10.0)
    tp = kpis.get("avg_throughput_rate",        100.0)

    # Normalise each to 0-100 risk contribution
    te_risk = max(0, min(100, (TRANSFER_EFF_HIGH - te) / TRANSFER_EFF_HIGH * 100))
    de_risk = max(0, min(100, (DISCHARGE_EFF_HIGH - de) / DISCHARGE_EFF_HIGH * 100))
    tp_risk = max(0, min(100, (THROUGHPUT_LOW - tp)    / THROUGHPUT_LOW     * 100))

    # Weighted average (transfer and discharge weighted higher)
    score = 0.40 * te_risk + 0.40 * de_risk + 0.20 * tp_risk
    return int(min(99, max(1, score)))


# ---------------------------------------------------------------------------
# Individual rule functions
# ---------------------------------------------------------------------------

def _rec_transfer_efficiency(df: pd.DataFrame, kpis: dict) -> List[dict]:
    te     = kpis.get("avg_transfer_efficiency", 100.0)
    delta  = kpis.get("transfer_eff_delta", 0.0)
    trend  = "declining" if delta < -2 else ("improving" if delta > 2 else "stable")
    recs   = []

    if te < TRANSFER_EFF_CRITICAL:
        recs.append({
            "priority":      1,
            "risk_level":    RISK_CRITICAL,
            "category":      "Transfer Operations",
            "icon":          "🚨",
            "title":         "Critical Transfer Bottleneck — Immediate Action Required",
            "description":   (
                f"Transfer efficiency is critically low at **{te:.1f}%** (target: {TRANSFER_EFF_HIGH}%). "
                f"Trend is {trend} ({delta:+.1f}% vs prior 30 days). "
                "Children are accumulating in CBP custody far beyond acceptable timeframes, "
                "risking child welfare and legal compliance violations."
            ),
            "action":        (
                "1. Activate emergency transfer surge operations immediately.\n"
                "2. Deploy additional HHS bed capacity in nearest shelter cluster.\n"
                "3. Assign dedicated transfer coordinators to high-volume CBP ports.\n"
                "4. Brief ORR leadership within 24 hours with daily status updates.\n"
                "5. Review and temporarily expedite HHS intake medical screening protocols."
            ),
            "metric":        "Transfer Efficiency",
            "metric_value":  te,
            "metric_target": TRANSFER_EFF_HIGH,
        })
    elif te < TRANSFER_EFF_HIGH:
        recs.append({
            "priority":      2,
            "risk_level":    RISK_HIGH,
            "category":      "Transfer Operations",
            "icon":          "⚠️",
            "title":         "Transfer Efficiency Below Operational Target",
            "description":   (
                f"Transfer efficiency at **{te:.1f}%** is below the {TRANSFER_EFF_HIGH}% target. "
                f"Trend: {trend} ({delta:+.1f}% vs prior 30 days). "
                "Delayed CBP → HHS transfers are creating custody backpressure."
            ),
            "action":        (
                "1. Increase transfer scheduling frequency for high-occupancy CBP facilities.\n"
                "2. Pre-position HHS transportation and escort resources proactively.\n"
                "3. Review HHS shelter vacancy rates and activate standby contracts.\n"
                "4. Monitor daily and escalate if efficiency drops below 40%."
            ),
            "metric":        "Transfer Efficiency",
            "metric_value":  te,
            "metric_target": TRANSFER_EFF_HIGH,
        })
    return recs


def _rec_discharge_effectiveness(df: pd.DataFrame, kpis: dict) -> List[dict]:
    de    = kpis.get("avg_discharge_effectiveness", 10.0)
    delta = kpis.get("discharge_eff_delta", 0.0)
    recs  = []

    if de < DISCHARGE_EFF_CRITICAL:
        recs.append({
            "priority":      1,
            "risk_level":    RISK_CRITICAL,
            "category":      "Sponsor Placement",
            "icon":          "🏠",
            "title":         "Sponsor Placement Pipeline at Critical Failure Risk",
            "description":   (
                f"Discharge effectiveness at **{de:.2f}%** is critically below the {DISCHARGE_EFF_HIGH}% target. "
                f"Trend: {delta:+.2f}% vs prior 30 days. "
                "The sponsor vetting and placement pipeline is severely constrained, "
                "causing HHS care population to remain at elevated levels."
            ),
            "action":        (
                "1. Launch emergency sponsor recruitment drive across key demographic communities.\n"
                "2. Fast-track background checks for sponsors with prior approved placements.\n"
                "3. Engage legal aid partners to expedite sponsor documentation completion.\n"
                "4. Activate community-based foster care networks for overflow placement.\n"
                "5. Assign case managers exclusively to long-stay (>90 day) HHS residents."
            ),
            "metric":        "Discharge Effectiveness",
            "metric_value":  de,
            "metric_target": DISCHARGE_EFF_HIGH,
        })
    elif de < DISCHARGE_EFF_HIGH:
        recs.append({
            "priority":      2,
            "risk_level":    RISK_HIGH,
            "category":      "Sponsor Placement",
            "icon":          "🏠",
            "title":         "Discharge Rate Below Target — Sponsor Pipeline Review Needed",
            "description":   (
                f"Discharge effectiveness at **{de:.2f}%** is below the {DISCHARGE_EFF_HIGH}% target "
                f"({delta:+.2f}% trend). HHS shelter occupancy remains elevated."
            ),
            "action":        (
                "1. Conduct weekly sponsor pipeline review meetings.\n"
                "2. Identify and resolve top-3 sponsor application bottlenecks.\n"
                "3. Increase case manager outreach to sponsor applicants awaiting interviews.\n"
                "4. Target community sponsor recruitment in underrepresented regions."
            ),
            "metric":        "Discharge Effectiveness",
            "metric_value":  de,
            "metric_target": DISCHARGE_EFF_HIGH,
        })
    return recs


def _rec_backlog(df: pd.DataFrame, kpis: dict) -> List[dict]:
    recs            = []
    current_backlog = kpis.get("current_backlog", 0)
    avg_bl          = kpis.get("avg_daily_backlog", 0)

    # Check for 7-day rising trend
    rising = False
    if len(df) >= BACKLOG_RISING_DAYS:
        tail = df["daily_backlog"].tail(BACKLOG_RISING_DAYS).values
        rising = all(tail[i] > tail[i - 1] for i in range(1, len(tail)))

    if rising:
        recs.append({
            "priority":      2,
            "risk_level":    RISK_HIGH,
            "category":      "Backlog Management",
            "icon":          "📈",
            "title":         f"Backlog Rising for {BACKLOG_RISING_DAYS}+ Consecutive Days",
            "description":   (
                f"Daily backlog has increased every day for the past {BACKLOG_RISING_DAYS} days. "
                f"Current cumulative backlog: **{current_backlog:,}**. "
                f"Average daily net accumulation: **{avg_bl:+.1f}** children/day. "
                "Intake is consistently outpacing discharge capacity — a structural imbalance requiring intervention."
            ),
            "action":        (
                "1. Implement priority-queue processing for longest-duration HHS residents.\n"
                "2. Accelerate sponsor matching for children with completed home studies.\n"
                "3. Review and expand HHS shelter bed capacity in highest-demand regions.\n"
                "4. Consider temporary reduction in discretionary HHS intakes if legally permissible."
            ),
            "metric":        "Cumulative Backlog",
            "metric_value":  float(current_backlog),
            "metric_target": 0.0,
        })
    elif current_backlog > 5000:
        recs.append({
            "priority":      3,
            "risk_level":    RISK_MEDIUM,
            "category":      "Backlog Management",
            "icon":          "📊",
            "title":         "Elevated Cumulative Backlog Requires Monitoring",
            "description":   (
                f"Cumulative backlog at **{current_backlog:,}** is above operational comfort levels. "
                "While not in immediate crisis, sustained imbalance will escalate."
            ),
            "action":        (
                "1. Implement weekly backlog review and trend monitoring.\n"
                "2. Set automated alerts if backlog grows >5% week-over-week.\n"
                "3. Pre-plan surge resource contracts before backlog becomes critical."
            ),
            "metric":        "Cumulative Backlog",
            "metric_value":  float(current_backlog),
            "metric_target": 0.0,
        })
    return recs


def _rec_throughput(kpis: dict) -> List[dict]:
    tp   = kpis.get("avg_throughput_rate", 100.0)
    recs = []

    if tp < THROUGHPUT_CRITICAL:
        recs.append({
            "priority":      2,
            "risk_level":    RISK_HIGH,
            "category":      "Pipeline Throughput",
            "icon":          "🔄",
            "title":         "End-to-End Pipeline Throughput Critically Low",
            "description":   (
                f"Only **{tp:.1f}%** of apprehended children are completing the full pipeline "
                f"to sponsor placement (target: {THROUGHPUT_LOW}%). "
                "This indicates systemic failures spanning multiple pipeline stages."
            ),
            "action":        (
                "1. Commission a full end-to-end pipeline audit within 5 business days.\n"
                "2. Map conversion losses at each stage (CBP → HHS, HHS → Sponsor).\n"
                "3. Identify top-2 constraint stages and apply targeted resources.\n"
                "4. Implement field-level performance dashboards at processing facilities."
            ),
            "metric":        "Throughput Rate",
            "metric_value":  tp,
            "metric_target": THROUGHPUT_LOW,
        })
    elif tp < THROUGHPUT_LOW:
        recs.append({
            "priority":      3,
            "risk_level":    RISK_MEDIUM,
            "category":      "Pipeline Throughput",
            "icon":          "🔄",
            "title":         "Pipeline Throughput Below Operational Target",
            "description":   (
                f"End-to-end throughput at **{tp:.1f}%** is below the {THROUGHPUT_LOW}% target. "
                "The pipeline is processing children more slowly than capacity allows."
            ),
            "action":        (
                "1. Review transfer and discharge scheduling for optimisation opportunities.\n"
                "2. Identify seasonal patterns and pre-position resources accordingly.\n"
                "3. Track throughput KPI weekly and escalate if trend worsens."
            ),
            "metric":        "Throughput Rate",
            "metric_value":  tp,
            "metric_target": THROUGHPUT_LOW,
        })
    return recs


def _rec_hhs_population(df: pd.DataFrame, kpis: dict) -> List[dict]:
    avg_hhs  = kpis.get("avg_hhs_population", 0)
    peak_hhs = kpis.get("peak_hhs_population", 1)
    recs     = []

    if peak_hhs == 0:
        return recs

    pct = avg_hhs / peak_hhs

    if pct >= HHS_PEAK_PCT_CRITICAL:
        recs.append({
            "priority":      1,
            "risk_level":    RISK_CRITICAL,
            "category":      "Shelter Capacity",
            "icon":          "🏥",
            "title":         "HHS Shelter System Near Maximum Capacity",
            "description":   (
                f"Average HHS population at **{avg_hhs:,.0f}** is **{pct:.0%}** of the "
                f"peak recorded level ({peak_hhs:,}). Shelter overflow risk is imminent. "
                "Without immediate expansion or discharge acceleration, the system may become unable "
                "to accept incoming transfers from CBP."
            ),
            "action":        (
                "1. Activate emergency overflow shelter contracts immediately.\n"
                "2. Negotiate emergency capacity expansions with licensed care providers.\n"
                "3. Deploy surge funding for temporary shelter openings in high-capacity regions.\n"
                "4. Brief Congressional liaisons and legal teams on capacity status.\n"
                "5. Accelerate discharge pipeline to create bed availability within 72 hours."
            ),
            "metric":        "HHS Population",
            "metric_value":  avg_hhs,
            "metric_target": peak_hhs * HHS_PEAK_PCT_HIGH,
        })
    elif pct >= HHS_PEAK_PCT_HIGH:
        recs.append({
            "priority":      2,
            "risk_level":    RISK_HIGH,
            "category":      "Shelter Capacity",
            "icon":          "🏥",
            "title":         "HHS Shelter Capacity Approaching High-Risk Zone",
            "description":   (
                f"HHS population at **{avg_hhs:,.0f}** is {pct:.0%} of the peak recorded level. "
                "Pre-emptive capacity expansion is required to prevent a crisis."
            ),
            "action":        (
                "1. Pre-position emergency shelter contracts for rapid activation.\n"
                "2. Accelerate sponsor matching for children closest to discharge readiness.\n"
                "3. Conduct weekly capacity projection meetings with shelter providers."
            ),
            "metric":        "HHS Population",
            "metric_value":  avg_hhs,
            "metric_target": peak_hhs * HHS_PEAK_PCT_HIGH,
        })
    return recs


def _rec_cbp_population(df: pd.DataFrame, kpis: dict) -> List[dict]:
    avg_cbp  = kpis.get("avg_cbp_population", 0)
    peak_cbp = kpis.get("peak_cbp_population", 1)
    recs     = []

    if peak_cbp == 0:
        return recs

    pct = avg_cbp / peak_cbp

    if pct >= CBP_PEAK_PCT_HIGH:
        recs.append({
            "priority":      2,
            "risk_level":    RISK_HIGH,
            "category":      "CBP Operations",
            "icon":          "🛡️",
            "title":         "CBP Custody Population Approaching Capacity Limits",
            "description":   (
                f"Average CBP custody population at **{avg_cbp:,.0f}** is {pct:.0%} of "
                f"the historical peak ({peak_cbp:,}). Transfer pipeline must accelerate "
                "to prevent CBP custody overflow."
            ),
            "action":        (
                "1. Prioritise CBP → HHS transfer scheduling for highest-occupancy facilities.\n"
                "2. Request emergency HHS bed availability reports from all regional offices.\n"
                "3. Review CBP holding facility standards compliance under elevated occupancy."
            ),
            "metric":        "CBP Population",
            "metric_value":  avg_cbp,
            "metric_target": peak_cbp * CBP_PEAK_PCT_HIGH,
        })
    return recs


def _rec_outcome_stability(df: pd.DataFrame) -> List[dict]:
    recs = []
    if "outcome_stability" not in df.columns:
        return recs

    avg_stability = df["outcome_stability"].mean()
    # High std dev = unstable; threshold is relative to the effectiveness scale
    if avg_stability > 0.02:
        recs.append({
            "priority":      4,
            "risk_level":    RISK_MEDIUM,
            "category":      "Outcome Quality",
            "icon":          "📉",
            "title":         "Discharge Outcomes Show High Variability",
            "description":   (
                f"7-day rolling standard deviation of discharge effectiveness averages **{avg_stability:.4f}**. "
                "High variability suggests placement success rates fluctuate significantly week-to-week, "
                "indicating inconsistent sponsor pipeline execution."
            ),
            "action":        (
                "1. Standardise sponsor interview and approval procedures across all regional offices.\n"
                "2. Identify regional outliers with unusually low or high discharge rates.\n"
                "3. Deploy best-practice playbooks from high-performing regions to underperformers."
            ),
            "metric":        "Outcome Stability",
            "metric_value":  round(avg_stability, 4),
            "metric_target": 0.01,
        })
    return recs


def _rec_positive_feedback(kpis: dict) -> List[dict]:
    """Generate positive reinforcement when KPIs are meeting targets."""
    recs = []
    te = kpis.get("avg_transfer_efficiency",    100.0)
    de = kpis.get("avg_discharge_effectiveness", 10.0)

    if te >= TRANSFER_EFF_HIGH and de >= DISCHARGE_EFF_HIGH:
        recs.append({
            "priority":      5,
            "risk_level":    RISK_LOW,
            "category":      "Operational Excellence",
            "icon":          "✅",
            "title":         "Pipeline Operating Within Target Parameters",
            "description":   (
                f"Transfer efficiency ({te:.1f}%) and discharge effectiveness ({de:.2f}%) "
                "are both meeting or exceeding operational targets. "
                "The care transition pipeline is functioning effectively."
            ),
            "action":        (
                "1. Continue monitoring for emerging seasonal pressure (spring surge typically March–June).\n"
                "2. Document current successful practices for continuity planning.\n"
                "3. Consider proactive capacity expansion contracts ahead of forecast peak periods."
            ),
            "metric":        "Overall Pipeline",
            "metric_value":  (te + de) / 2,
            "metric_target": (TRANSFER_EFF_HIGH + DISCHARGE_EFF_HIGH) / 2,
        })
    return recs
