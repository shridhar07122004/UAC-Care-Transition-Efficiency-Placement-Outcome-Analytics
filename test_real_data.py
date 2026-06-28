import sys
sys.path.insert(0, '.')
from src import load_and_process

REAL_FILE = "data/HHS_Unaccompanied_Alien_Children_Program (1).csv"

result = load_and_process(REAL_FILE)
df   = result['enriched_df']
kpis = result['kpis']

print("=== REAL DATASET PIPELINE ===")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Date range:", df['date'].min().date(), "to", df['date'].max().date())
print()
print("Head:")
print(df[['date','apprehended','cbp_custody','transferred','hhs_care','discharged']].head(10).to_string())
print()
print("=== KPIS ===")
for k, v in kpis.items():
    print(f"  {k}: {v}")
print()
anomaly_count = df['is_anomaly'].sum()
print("Anomalies detected:", anomaly_count)
print()
print("=== FEATURE CHECK ===")
print("transfer_efficiency_pct range:", df['transfer_efficiency_pct'].min().round(1), "-", df['transfer_efficiency_pct'].max().round(1))
print("discharge_effectiveness_pct range:", df['discharge_effectiveness_pct'].min().round(1), "-", df['discharge_effectiveness_pct'].max().round(1))
print("cumulative_backlog (final):", df['cumulative_backlog'].iloc[-1])
print("REAL DATASET TEST PASSED")
