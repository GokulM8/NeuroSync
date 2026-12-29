
import csv
import serial
import time
from datetime import datetime
from pathlib import Path

SERIAL_PORT = "/dev/cu.usbserial-10"
BAUD_RATE = 115200

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = DATA_DIR / f"neurosync_100hz_{session_time}.csv"

columns = [
    "timestamp_us",
    "ax", "ay", "az",
    "gx", "gy", "gz",
    "host_timestamp"
]

sample_count = 0
start_time = time.monotonic()

print("NeuroSync 100 Hz Data Logger")
print("----------------------------")
print(f"Port: {SERIAL_PORT}")
print(f"Output: {filename}")
print("Close Arduino Serial Monitor before continuing.")
print("Press Ctrl+C to stop recording.\n")

try:
    with serial.Serial(
        SERIAL_PORT,
        BAUD_RATE,
        timeout=2
    ) as esp32:

        # Allow ESP32 reset and startup calibration
        time.sleep(3)
        esp32.reset_input_buffer()

        with open(filename, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(columns)

            print("Recording started...\n")

            while True:
                line = esp32.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()

                if not line or line.startswith("#"):
                    continue

                if line.startswith("timestamp_us"):
                    continue

                values = line.split(",")

                if len(values) != 7:
                    continue

                try:
                    timestamp_us = int(values[0])
                    sensor_values = [float(v) for v in values[1:]]

                    host_timestamp = datetime.now().isoformat(
                        timespec="milliseconds"
                    )

                    writer.writerow(
                        [timestamp_us] +
                        sensor_values +
                        [host_timestamp]
                    )

                    sample_count += 1

                    if sample_count % 100 == 0:
                        elapsed = time.monotonic() - start_time
                        rate = sample_count / elapsed if elapsed else 0

                        file.flush()

                        print(
                            f"Samples: {sample_count} | "
                            f"Host collection rate: {rate:.1f} samples/s"
                        )

                except ValueError:
                    print(f"Skipping invalid row: {line}")

except KeyboardInterrupt:
    print("\nRecording stopped.")

except serial.SerialException as error:
    print(f"\nSerial connection error: {error}")

finally:
    elapsed = time.monotonic() - start_time

    print(f"\nTotal samples: {sample_count}")
    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Output file: {filename}")
