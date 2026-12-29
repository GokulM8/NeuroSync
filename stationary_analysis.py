
import pandas as pd
import numpy as np
from pathlib import Path

files = sorted(
    Path("data").glob("neurosync_100hz_*.csv"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not files:
    raise FileNotFoundError("No dataset found.")

df = pd.read_csv(files[0])

df["elapsed_seconds"] = (
    df["timestamp_us"] - df["timestamp_us"].iloc[0]
) / 1_000_000

# Candidate stationary periods inferred from your plots
stationary = df[
    ((df["elapsed_seconds"] >= 0) &
     (df["elapsed_seconds"] <= 10)) |
    ((df["elapsed_seconds"] >= 60) &
     (df["elapsed_seconds"] <= 70))
].copy()

axes = ["ax", "ay", "az", "gx", "gy", "gz"]

print("STATIONARY SIGNAL ANALYSIS")
print("==========================")
print("Total stationary candidate samples:", len(stationary))

results = []

for axis in axes:
    values = stationary[axis].to_numpy()

    results.append({
        "axis": axis,
        "mean": np.mean(values),
        "std": np.std(values, ddof=1),
        "min": np.min(values),
        "max": np.max(values),
        "rms": np.sqrt(np.mean(values ** 2))
    })

result_df = pd.DataFrame(results)

print("\nStationary statistics:")
print(result_df.round(6).to_string(index=False))

result_df.to_csv(
    "data/neurosync_stationary_statistics.csv",
    index=False
)

print("\nSaved: data/neurosync_stationary_statistics.csv")
