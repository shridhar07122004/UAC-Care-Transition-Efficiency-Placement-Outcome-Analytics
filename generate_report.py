"""
generate_report.py
------------------
Runs the full analytics pipeline on the real HHS UAC dataset and
generates a comprehensive Markdown report with all KPIs, bottleneck
analysis, anomaly detection results, and strategic recommendations.

Usage:
    python generate_report.py
"""

import sys
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src import (
    load_dataset,
    preprocess,
    engineer_features,
    detect_anomalies,
    compute_kpis,
    compute_monthly_kpis,
)
from src.bottleneck_detector import detect_bottlenecks, bottleneck_summary, get_active_alerts
from src.recommendation_engine import generate_recommendations, get_overall_risk, get_risk_score

# ── Locate dataset ────────────────────────────────────────────────────────────
DATA_PATH = ROOT / "data" / "HHS_Unaccompanied_Alien_Children_Program (1).csv"
if not DATA_PATH.exists():
    alt = ROOT / "data" / "HHS_Unaccompanied_Alien_Children_Program.csv"
    if alt.exists():
        DATA_PATH = alt
    else:
        synth = ROOT / "data" / "uac_data.csv"
        if synth.exists():
            DATA_PATH = synth

if not DATA_PATH.exists():
    print("ERROR: No dataset found in data/ folder.")
    sys.exit(1)

print(f"Loading dataset from: {DATA_PATH.name}")

# ── Run full pipeline ─────────────────────────────────────────────────────────
raw_df   = load_dataset(str(DATA_PATH))
clean_df = preprocess(raw_df)
enriched = engineer_features(clean_df)
enriched = detect_anomalies(enriched)
kpis     = compute_kpis(enriched)
monthly  = compute_monthly_kpis(enriched)

all_alerts   = detect_bottlenecks(enriched)
active_alerts = get_active_alerts(enriched, lookback_days=30)
alert_summary = bottleneck_summary(all_alerts)
recs          = generate_recommendations(enriched, kpis)
risk_level    = get_overall_risk(kpis)
risk_score    = get_risk_score(kpis)

anomaly_count = int(enriched["is_anomaly"].sum()) if "is_anomaly" in enriched.columns else 0

date_min = enriched["date"].min().strftime("%B %d, %Y")
date_max = enriched["date"].max().strftime("%B %d, %Y")
total_days = len(enriched)

# ── Helper formatters ─────────────────────────────────────────────────────────
def fmt(n):
    return f"{int(n):,}"

def pct(n):
    return f"{n:.1f}%"

def delta_icon(val):
    if val > 0:
        return f"🔺 +{val}"
    elif val < 0:
        return f"🔻 {val}"
    return f"➖ {val}"

# ── Build report ──────────────────────────────────────────────────────────────
report_lines = []

def w(line=""):
    report_lines.append(line)

w("# UAC Care Transition Efficiency & Placement Outcome Analytics")
w(f"> **Comprehensive Report**")
w(f"> **Generated:** {datetime.now().strftime('%B %d, %Y at %I:%M %p')}")
w(f"> **Data Source:** HHS Unaccompanied Children Program ({DATA_PATH.name})")
w(f"> **Period:** {date_min} — {date_max} ({total_days} days)")
w(f"> **Overall Risk Level:** {risk_level} (Score: {risk_score}/100)")
w()
w("---")
w()

# ── Section 1: Executive Summary ──────────────────────────────────────────────
w("## 1. Executive Summary")
w()
w(f"This report presents a comprehensive analysis of the Unaccompanied Alien Children (UAC) care transition pipeline "
  f"operated by the U.S. Department of Health and Human Services (HHS) Office of Refugee Resettlement (ORR). "
  f"The analysis covers **{total_days} days** of operational data from **{date_min}** to **{date_max}**.")
w()
w(f"Over this period, the system processed **{fmt(kpis['total_apprehended'])} apprehensions**, "
  f"executed **{fmt(kpis['total_transferred'])} transfers** from CBP to HHS custody, "
  f"and completed **{fmt(kpis['total_discharged'])} discharges** to approved sponsors.")
w()
w(f"The pipeline's overall operational risk is assessed as **{risk_level}** (risk score: **{risk_score}/100**), "
  f"driven primarily by a transfer efficiency of {pct(kpis['avg_transfer_efficiency'])} and "
  f"a discharge effectiveness of {pct(kpis['avg_discharge_effectiveness'])}.")
w()
w(f"The analytics engine detected **{anomaly_count} anomalous events** and generated "
  f"**{len(all_alerts)} bottleneck alerts** across {total_days} days of operations, with "
  f"**{len(active_alerts)} active alerts** in the most recent 30-day window.")
w()

# ── Section 2: Key Performance Indicators ─────────────────────────────────────
w("---")
w()
w("## 2. Key Performance Indicators (KPIs)")
w()
w("### 2.1 Volume Metrics")
w()
w("| Metric | Value |")
w("| :--- | ---: |")
w(f"| Total Children Apprehended | {fmt(kpis['total_apprehended'])} |")
w(f"| Total Transfers (CBP → HHS) | {fmt(kpis['total_transferred'])} |")
w(f"| Total Discharges (HHS → Sponsor) | {fmt(kpis['total_discharged'])} |")
w()
w("### 2.2 Efficiency Metrics")
w()
w("| Metric | Value | 30-Day Trend |")
w("| :--- | ---: | :--- |")
w(f"| Average Transfer Efficiency | {pct(kpis['avg_transfer_efficiency'])} | {delta_icon(kpis['transfer_eff_delta'])}% |")
w(f"| Average Discharge Effectiveness | {pct(kpis['avg_discharge_effectiveness'])} | {delta_icon(kpis['discharge_eff_delta'])}% |")
w(f"| Average Throughput Rate | {pct(kpis['avg_throughput_rate'])} | {delta_icon(kpis['throughput_delta'])}% |")
w()
w("### 2.3 Population & Capacity Metrics")
w()
w("| Metric | Average | Peak |")
w("| :--- | ---: | ---: |")
w(f"| CBP Custody Population | {fmt(kpis['avg_cbp_population'])} | {fmt(kpis['peak_cbp_population'])} |")
w(f"| HHS Care Population | {fmt(kpis['avg_hhs_population'])} | {fmt(kpis['peak_hhs_population'])} |")
w()
w("### 2.4 Backlog Metrics")
w()
w("| Metric | Value |")
w("| :--- | ---: |")
w(f"| Current Cumulative Backlog | {fmt(kpis['current_backlog'])} |")
w(f"| Average Daily Backlog | {kpis['avg_daily_backlog']:+.1f} children/day |")
w(f"| Maximum Single-Day Backlog | {fmt(kpis['max_daily_backlog'])} |")
w(f"| Backlog Trend (30-day) | {delta_icon(kpis['backlog_delta'])} |")
w()

# ── Section 3: Monthly Breakdown ─────────────────────────────────────────────
w("---")
w()
w("## 3. Monthly Performance Breakdown")
w()
w("| Month | Apprehended | Transferred | Discharged | Transfer Eff. | Discharge Eff. | Throughput |")
w("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
for _, row in monthly.iterrows():
    w(f"| {row['period']} | {fmt(row['total_apprehended'])} | {fmt(row['total_transferred'])} | {fmt(row['total_discharged'])} | {row['avg_transfer_eff']:.1f}% | {row['avg_discharge_eff']:.2f}% | {row['avg_throughput']:.1f}% |")
w()

# ── Section 4: Anomaly Detection ─────────────────────────────────────────────
w("---")
w()
w("## 4. Anomaly Detection Results")
w()
w(f"The Z-score based anomaly detector (threshold: 2 standard deviations on 7-day rolling window) "
  f"identified **{anomaly_count} anomalous days** out of {total_days} total days ({100*anomaly_count/total_days:.1f}% anomaly rate).")
w()
if anomaly_count > 0 and "is_anomaly" in enriched.columns:
    anom_df = enriched[enriched["is_anomaly"]].copy()
    w("### Anomaly Date Samples (First 15)")
    w()
    w("| Date | Apprehended | CBP Pop. | Transferred | HHS Pop. | Discharged |")
    w("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for _, row in anom_df.head(15).iterrows():
        w(f"| {row['date'].strftime('%Y-%m-%d')} | {fmt(row['apprehended'])} | {fmt(row['cbp_custody'])} | {fmt(row['transferred'])} | {fmt(row['hhs_care'])} | {fmt(row['discharged'])} |")
    w()

# ── Section 5: Bottleneck Analysis ───────────────────────────────────────────
w("---")
w()
w("## 5. Bottleneck Analysis")
w()
w(f"The rule-based bottleneck detection engine evaluated 6 operational rules "
  f"and generated **{alert_summary['total']} total alerts** across the full analysis period.")
w()
w("### 5.1 Alert Summary by Severity")
w()
w("| Severity | Count |")
w("| :--- | ---: |")
for sev in ["High", "Medium", "Low"]:
    count = alert_summary.get("by_severity", {}).get(sev, 0)
    w(f"| {sev} | {count} |")
w()
w("### 5.2 Alert Summary by Issue Type")
w()
w("| Issue Type | Count |")
w("| :--- | ---: |")
for issue, count in sorted(alert_summary.get("by_issue", {}).items(), key=lambda x: -x[1]):
    w(f"| {issue} | {count} |")
w()
w("### 5.3 Active Alerts (Last 30 Days)")
w()
if active_alerts:
    w("| Severity | Issue | Metric | Value | Threshold |")
    w("| :--- | :--- | :--- | ---: | ---: |")
    for a in active_alerts[:20]:
        thresh = f"{a['threshold']}" if a["threshold"] is not None else "N/A"
        w(f"| {a['severity']} | {a['issue']} | {a['metric']} | {a['value']} | {thresh} |")
    w()
else:
    w("No active alerts in the last 30 days.")
    w()

# ── Section 6: Recommendations ───────────────────────────────────────────────
w("---")
w()
w("## 6. AI-Powered Recommendations")
w()
w(f"The recommendation engine generated **{len(recs)} actionable recommendations** "
  f"based on current KPIs, bottleneck patterns, and historical trends.")
w()
for i, rec in enumerate(recs, 1):
    w(f"### 6.{i}. [{rec['risk_level']}] {rec['title']}")
    w()
    w(f"**Category:** {rec['category']}  ")
    w(f"**Priority:** {rec['priority']}/5  ")
    w(f"**Risk Level:** {rec['risk_level']}  ")
    w(f"**Primary Metric:** {rec['metric']} = {rec['metric_value']} (Target: {rec['metric_target']})")
    w()
    w(f"**Analysis:**  ")
    w(rec["description"])
    w()
    w(f"**Recommended Actions:**  ")
    w(rec["action"])
    w()

# ── Section 7: Methodology ───────────────────────────────────────────────────
w("---")
w()
w("## 7. Methodology")
w()
w("### 7.1 Data Pipeline")
w()
w("1. **Data Loading**: Raw CSV ingested with column normalization (asterisk removal, whitespace stripping)")
w("2. **Preprocessing**: Date parsing (flexible format), deduplication, chronological sorting, daily calendar reindexing with smart fill (forward-fill for stock metrics, zero-fill for flow metrics)")
w("3. **Feature Engineering**: 41 derived features including rolling averages (7/14/30-day), efficiency ratios, backlog calculations, day-of-week/month/year extraction, and lag features")
w("4. **Anomaly Detection**: Z-score based detection using 7-day rolling statistics with a 2-sigma threshold")
w("5. **KPI Computation**: Aggregate and trend KPIs with 30-day delta comparisons")
w("6. **Bottleneck Detection**: 6-rule engine evaluating transfer efficiency, discharge effectiveness, backlog accumulation, throughput, and population capacity thresholds")
w("7. **Recommendation Engine**: Evidence-based priority-scored recommendations driven by KPI values, bottleneck patterns, and trend analysis")
w()
w("### 7.2 Key Definitions")
w()
w("| Term | Definition |")
w("| :--- | :--- |")
w("| **Transfer Efficiency** | Percentage of children in CBP custody who are transferred to HHS care on a given day |")
w("| **Discharge Effectiveness** | Percentage of children in HHS care who are discharged to sponsors on a given day |")
w("| **Throughput Rate** | End-to-end ratio measuring the fraction of apprehended children that reach sponsor placement |")
w("| **Daily Backlog** | Net daily difference between apprehensions and discharges (positive = accumulation) |")
w("| **Cumulative Backlog** | Running total of daily backlogs since the start of the analysis period |")
w()
w("### 7.3 Bottleneck Detection Rules")
w()
w("| Rule | Threshold | Severity |")
w("| :--- | :--- | :--- |")
w("| Transfer Efficiency below target | < 50% | High |")
w("| Discharge Effectiveness below target | < 5% | High |")
w("| Backlog rising consecutively | 7+ days | Medium |")
w("| Throughput drop from rolling average | > 15% below 30-day avg | Low |")
w("| CBP Population near peak | > 80% of historical peak | Medium |")
w("| HHS Population near peak | > 85% of historical peak | High |")
w()

# ── Section 8: Data Quality ──────────────────────────────────────────────────
w("---")
w()
w("## 8. Data Quality Summary")
w()
w(f"| Metric | Value |")
w(f"| :--- | ---: |")
w(f"| Raw rows loaded | {len(raw_df)} |")
w(f"| Rows after preprocessing | {len(clean_df)} |")
w(f"| Rows after feature engineering | {len(enriched)} |")
w(f"| Total features generated | {len(enriched.columns)} |")
w(f"| Date coverage | {date_min} — {date_max} |")
w(f"| Missing value count (enriched) | {int(enriched.isnull().sum().sum())} |")
w()

# ── Footer ────────────────────────────────────────────────────────────────────
w("---")
w()
w(f"*This report was automatically generated by the UAC Care Transition Analytics Engine on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}.*")
w()
w("*Data Source: HHS Office of Refugee Resettlement — Unaccompanied Children Program*")
w()
w("*Dashboard: [Live Dashboard](https://uac-care-transition-efficiency-placement-outcome-analytics.streamlit.app/)*")

# ── Write report to file ─────────────────────────────────────────────────────
report_text = "\n".join(report_lines)
out_path = ROOT / "UAC_Analytics_Report.md"
out_path.write_text(report_text, encoding="utf-8")
print(f"\nReport generated successfully -> {out_path}")
print(f"  - {total_days} days analyzed")
print(f"  - {anomaly_count} anomalies detected")
print(f"  - {alert_summary['total']} bottleneck alerts")
print(f"  - {len(recs)} recommendations")
print(f"  - Overall Risk: {risk_level} ({risk_score}/100)")
