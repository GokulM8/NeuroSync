
import pandas as pd
import numpy as np
from pathlib import Path

files = sorted(
    Path("data").glob("neurosync_100hz_*.csv"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not files:
    raise FileNotFoundError("No 100 Hz dataset found.")

df = pd.read_csv(files[0])

timestamps = df["timestamp_us"].to_numpy(dtype=np.int64)
intervals_ms = np.diff(timestamps) / 1000.0

if len(intervals_ms) == 0:
    raise ValueError("Not enough samples to calculate sampling rate.")

print("Dataset:", files[0])
print("Samples:", len(df))
print("Missing values:", int(df.isnull().sum().sum()))

print("\nSampling interval (ms)")
print(f"Mean:   {np.mean(intervals_ms):.3f}")
print(f"Median: {np.median(intervals_ms):.3f}")
print(f"Std:    {np.std(intervals_ms):.3f}")
print(f"Min:    {np.min(intervals_ms):.3f}")
print(f"Max:    {np.max(intervals_ms):.3f}")

print("\nEstimated sampling frequency:")
print(f"{1_000_000 / np.mean(np.diff(timestamps)):.2f} Hz")

print("\nIntervals greater than 15 ms:",
      int(np.sum(intervals_ms > 15)))
