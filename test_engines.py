import sys
sys.path.insert(0, '.')
from src import load_and_process, detect_bottlenecks, get_active_alerts, bottleneck_summary
from src import generate_recommendations, get_overall_risk

result = load_and_process('data/uac_data.csv')
df   = result['enriched_df']
kpis = result['kpis']

alerts  = detect_bottlenecks(df)
summary = bottleneck_summary(alerts)
print("=== BOTTLENECK SUMMARY ===")
print("Total alerts:", summary["total"])
print("By severity:", summary["by_severity"])
print("By issue:", summary["by_issue"])

active = get_active_alerts(df)
print("\nActive alerts (last 30d):", len(active))
for a in active[:3]:
    print(" ", a["severity"], a["issue"], str(a["date"]))

recs = generate_recommendations(df, kpis)
risk = get_overall_risk(kpis)
print("\nOverall Risk:", risk)
print("Recommendations:", len(recs))
for r in recs[:2]:
    print(" ", r["risk_level"], r["title"])
print("ALL TESTS PASSED")
