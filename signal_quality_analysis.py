
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# --------------------------------------------------
# 1. Load latest dataset
# --------------------------------------------------

data_files = sorted(
    Path("data").glob("neurosync_100hz_*.csv"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not data_files:
    raise FileNotFoundError("No NeuroSync 100 Hz dataset found.")

file_path = data_files[0]
df = pd.read_csv(file_path)

print("=" * 60)
print("NEUROSYNC SIGNAL QUALITY ANALYSIS")
print("=" * 60)

print(f"\nDataset: {file_path}")
print(f"Samples: {len(df)}")

# --------------------------------------------------
# 2. Validate columns and data
# --------------------------------------------------

sensor_columns = ["ax", "ay", "az", "gx", "gy", "gz"]

required_columns = ["timestamp_us"] + sensor_columns

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df[sensor_columns] = df[sensor_columns].apply(
    pd.to_numeric, errors="coerce"
)

df = df.dropna(subset=required_columns).reset_index(drop=True)

if len(df) < 2:
    raise ValueError("Insufficient valid sensor samples.")

# --------------------------------------------------
# 3. Sampling quality
# --------------------------------------------------

timestamps = df["timestamp_us"].to_numpy(dtype=np.int64)

intervals_ms = np.diff(timestamps) / 1000.0

mean_interval = np.mean(intervals_ms)
sampling_frequency = 1000.0 / mean_interval

print("\n--- SAMPLING QUALITY ---")

print(f"Mean interval: {mean_interval:.4f} ms")
print(f"Median interval: {np.median(intervals_ms):.4f} ms")
print(f"Interval standard deviation: {np.std(intervals_ms):.4f} ms")
print(f"Minimum interval: {np.min(intervals_ms):.4f} ms")
print(f"Maximum interval: {np.max(intervals_ms):.4f} ms")
print(f"Estimated frequency: {sampling_frequency:.2f} Hz")
print(f"Intervals > 15 ms: {np.sum(intervals_ms > 15)}")

# --------------------------------------------------
# 4. Calculate sensor magnitudes
# --------------------------------------------------

df["accel_magnitude"] = np.sqrt(
    df["ax"]**2 +
    df["ay"]**2 +
    df["az"]**2
)

df["gyro_magnitude"] = np.sqrt(
    df["gx"]**2 +
    df["gy"]**2 +
    df["gz"]**2
)

df["elapsed_seconds"] = (
    df["timestamp_us"] - df["timestamp_us"].iloc[0]
) / 1_000_000

# --------------------------------------------------
# 5. Descriptive statistics
# --------------------------------------------------

print("\n--- AXIS STATISTICS ---")

statistics = df[sensor_columns].agg(
    ["mean", "std", "min", "max", "median"]
).T

statistics["RMS"] = np.sqrt(
    (df[sensor_columns] ** 2).mean()
)

print(statistics.round(5))

print("\n--- SENSOR MAGNITUDE STATISTICS ---")

for column in ["accel_magnitude", "gyro_magnitude"]:
    print(f"\n{column}")
    print(f"Mean: {df[column].mean():.5f}")
    print(f"Std: {df[column].std():.5f}")
    print(f"Min: {df[column].min():.5f}")
    print(f"Max: {df[column].max():.5f}")
    print(f"RMS: {np.sqrt(np.mean(df[column]**2)):.5f}")

# --------------------------------------------------
# 6. Robust outlier detection using MAD
# --------------------------------------------------

print("\n--- ROBUST OUTLIER CHECK ---")

outlier_summary = {}

for column in sensor_columns:
    values = df[column].to_numpy()

    median = np.median(values)
    mad = np.median(np.abs(values - median))

    if mad == 0:
        outlier_count = 0
    else:
        robust_z = 0.6745 * (values - median) / mad
        outlier_count = np.sum(np.abs(robust_z) > 3.5)

    outlier_summary[column] = int(outlier_count)

    print(f"{column}: {outlier_count} potential outliers")

print(
    "\nNote: These are statistical flags, not confirmed sensor faults."
)

# --------------------------------------------------
# 7. Rolling stability analysis
# --------------------------------------------------

# Five-second windows at approximately 100 Hz
window_size = 500

rolling_rows = []

for start in range(0, len(df) - window_size + 1, window_size):
    window = df.iloc[start:start + window_size]

    rolling_rows.append({
        "start_seconds": window["elapsed_seconds"].iloc[0],
        "end_seconds": window["elapsed_seconds"].iloc[-1],
        "accel_mag_std": window["accel_magnitude"].std(),
        "gyro_mag_std": window["gyro_magnitude"].std(),
        "gyro_mag_mean": window["gyro_magnitude"].mean()
    })

rolling_df = pd.DataFrame(rolling_rows)

print("\n--- FIVE-SECOND WINDOW ANALYSIS ---")
print(rolling_df.round(5).to_string(index=False))

rolling_df.to_csv(
    "data/neurosync_window_quality.csv",
    index=False
)

# --------------------------------------------------
# 8. Generate plots
# --------------------------------------------------

fig, axes = plt.subplots(
    3, 1,
    figsize=(14, 12),
    sharex=True
)

# Accelerometer
for axis in ["ax", "ay", "az"]:
    axes[0].plot(
        df["elapsed_seconds"],
        df[axis],
        label=axis.upper(),
        linewidth=0.8
    )

axes[0].set_title("NeuroSync - Accelerometer Signals")
axes[0].set_ylabel("Acceleration (g)")
axes[0].legend()
axes[0].grid(True)

# Gyroscope
for axis in ["gx", "gy", "gz"]:
    axes[1].plot(
        df["elapsed_seconds"],
        df[axis],
        label=axis.upper(),
        linewidth=0.8
    )

axes[1].set_title("NeuroSync - Gyroscope Signals")
axes[1].set_ylabel("Angular velocity (deg/s)")
axes[1].legend()
axes[1].grid(True)

# Magnitudes
axes[2].plot(
    df["elapsed_seconds"],
    df["accel_magnitude"],
    label="Acceleration magnitude",
    linewidth=0.8
)

axes[2].plot(
    df["elapsed_seconds"],
    df["gyro_magnitude"],
    label="Gyroscope magnitude",
    linewidth=0.8
)

axes[2].set_title("Combined Sensor Magnitudes")
axes[2].set_xlabel("Time (seconds)")
axes[2].set_ylabel("Magnitude")
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()

output_path = Path("data/neurosync_signal_quality.png")

plt.savefig(output_path, dpi=150)
plt.show()

# --------------------------------------------------
# 9. Save numerical report
# --------------------------------------------------

statistics.to_csv("data/neurosync_axis_statistics.csv")

print("\n" + "=" * 60)
print("SIGNAL QUALITY ANALYSIS COMPLETED")
print("=" * 60)

print("Generated files:")
print("- data/neurosync_signal_quality.png")
print("- data/neurosync_axis_statistics.csv")
print("- data/neurosync_window_quality.csv")
