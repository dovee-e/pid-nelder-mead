"""
download_dataset.py
-------------------
Downloads the real APMonitor TCLab step-response dataset (no login required)
and saves it as data/step_response_data.csv in the format expected by
system_identification.py.

Source: http://apmonitor.com/pdc/uploads/Main/tclab_data2.txt
  - Real TCLab hardware experiment, Hedengren Lab, Brigham Young University
  - Columns: Time, Q1, Q2, T1, T2
  - Multi-step experiment: Q1 steps at t=9 s, 199 s, 279 s, 399 s

We use Q1 (heater 1) and T1 (temperature 1) only.
"""

import os
import sys
import urllib.request
import numpy as np

URL = "http://apmonitor.com/pdc/uploads/Main/tclab_data2.txt"
OUT_CSV = "data/step_response_data.csv"


def download():
    os.makedirs("data", exist_ok=True)

    print("Downloading real TCLab step-response data from APMonitor (BYU)...")
    print(f"  URL: {URL}")

    try:
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            content = r.read().decode("utf-8")
    except Exception as e:
        print(f"\nERROR: Download failed — {e}")
        print("Check your network connection and try again.")
        sys.exit(1)

    lines = content.strip().split("\n")
    rows = []
    for line in lines[1:]:
        vals = line.strip().split(",")
        if len(vals) >= 5:
            try:
                rows.append([float(v) for v in vals[:5]])
            except ValueError:
                continue

    if not rows:
        print("ERROR: Could not parse downloaded data.")
        sys.exit(1)

    data = np.array(rows)
    t, Q1, T1 = data[:, 0], data[:, 1], data[:, 3]

    print(f"\n  Samples  : {len(t)}")
    print(f"  Duration : {t[0]:.0f} – {t[-1]:.0f} s")
    print(f"  Q1 range : {Q1.min():.0f} – {Q1.max():.0f} %")
    print(f"  T1 range : {T1.min():.2f} – {T1.max():.2f} degC")

    # Report step structure
    dQ = np.diff(Q1)
    step_idxs = np.where(np.abs(dQ) > 1)[0]
    print("\n  Step changes in Q1:")
    for i in step_idxs:
        print(f"    t={t[i]:5.0f} s :  Q1 {Q1[i]:.0f}% -> {Q1[i+1]:.0f}%"
              f"  (delta={Q1[i+1]-Q1[i]:+.0f}%)")

    # Save as expected CSV format (time_s, heater_pct, temperature_C)
    with open(OUT_CSV, "w", newline="") as f:
        f.write("time_s,heater_pct,temperature_C\n")
        for i in range(len(t)):
            f.write(f"{t[i]:.1f},{Q1[i]:.2f},{T1[i]:.4f}\n")

    print(f"\n  Saved: {OUT_CSV}")
    print("\nNext step:  python system_identification.py")


if __name__ == "__main__":
    download()
