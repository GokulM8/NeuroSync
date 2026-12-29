
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Find latest recorded dataset
data_files = sorted(
    Path("data").glob("neurosync_session_*.csv"),
    key=lambda p: p.stat().st_mtime,
    reverse=True
)

if not data_files:
    raise FileNotFoundError("No NeuroSync dataset found.")

df = pd.read_csv(data_files[0])

# Convert ESP32 timestamp to elapsed seconds
df["elapsed_seconds"] = (
    df["timestamp_ms"] - df["timestamp_ms"].iloc[0]
) / 1000.0

# Plot accelerometer
plt.figure(figsize=(12, 5))

for axis in ["ax", "ay", "az"]:
    plt.plot(
        df["elapsed_seconds"],
        df[axis],
        label=axis.upper()
    )

plt.title("NeuroSync - Accelerometer Data")
plt.xlabel("Time (seconds)")
plt.ylabel("Acceleration (g)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("data/accelerometer_plot.png", dpi=150)
plt.show()

# Plot gyroscope
plt.figure(figsize=(12, 5))

for axis in ["gx", "gy", "gz"]:
    plt.plot(
        df["elapsed_seconds"],
        df[axis],
        label=axis.upper()
    )

plt.title("NeuroSync - Gyroscope Data")
plt.xlabel("Time (seconds)")
plt.ylabel("Angular Velocity (degrees/second)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("data/gyroscope_plot.png", dpi=150)
plt.show()

print("Plots saved successfully!")
print("Samples:", len(df))
print("Duration:", round(df["elapsed_seconds"].iloc[-1], 2), "seconds")
