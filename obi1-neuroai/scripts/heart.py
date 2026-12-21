#!/usr/bin/env python3
"""Heartbeats, heart rate and heart rate variability from an ECG or a PPG channel (NeuroKit2).

    python heart.py FILE --channel NAME --kind ecg|ppg [--rate HZ] [--out DIR]

Prints JSON and, with --out, saves heart.json and heart.png (the signal with its beats, the
beat-to-beat intervals). What is computed depends on how much signal there is:
heart rate from 10 s, RMSSD and SDNN from 60 s, frequency-domain HRV from 5 minutes.
"""

import argparse
from pathlib import Path

from _signals import load_channel, need, save

MINIMUM = {"rate": 10.0, "time_domain": 60.0, "frequency_domain": 300.0}  # seconds of signal


def analyse(values, rate, kind):
    import numpy as np
    nk = need("neurokit2")

    duration = len(values) / rate
    out = {"signal": kind, "rate_hz": rate, "duration_s": round(duration, 1), "notes": []}
    if duration < MINIMUM["rate"]:
        out["notes"].append(f"{duration:.0f} s is too short to count beats.")
        return out, None, None
    if not np.all(np.isfinite(values)):
        values = np.nan_to_num(values, nan=float(np.nanmedian(values)))
        out["notes"].append("Missing samples were filled with the median: beats next to them are unreliable.")
    if kind == "ecg":
        clean = nk.ecg_clean(values, sampling_rate=rate)
        _, info = nk.ecg_peaks(clean, sampling_rate=rate, correct_artifacts=True)
        peaks, raw_peaks = info["ECG_R_Peaks"], info.get("ECG_R_Peaks_Uncorrected", info["ECG_R_Peaks"])
    else:
        clean = nk.ppg_clean(values, sampling_rate=rate)
        _, info = nk.ppg_peaks(clean, sampling_rate=rate, correct_artifacts=True)
        peaks, raw_peaks = info["PPG_Peaks"], info.get("PPG_Peaks_Uncorrected", info["PPG_Peaks"])
    peaks = np.asarray(peaks, dtype=int)
    if len(peaks) < 5:
        out["notes"].append("Fewer than 5 beats found: this is not a usable heart signal, or not the channel it is said to be.")
        return out, clean, peaks
    rr = np.diff(peaks) / rate * 1000.0
    plausible = (rr > 300) & (rr < 2000)
    corrected = len(set(np.asarray(raw_peaks, dtype=int).tolist()) ^ set(peaks.tolist()))
    out["beats"] = int(len(peaks))
    keep = np.flatnonzero(plausible)[::max(1, int(np.ceil(plausible.sum() / 600)))]      # 600 points at most: enough to draw
    out["intervals"] = {"t_s": [round(float(peaks[i + 1] / rate), 2) for i in keep], "ms": [round(float(rr[i]), 1) for i in keep]}
    out["heart_rate_bpm"] = {"mean": round(float(60000.0 / rr[plausible].mean()), 1) if plausible.any() else None,
                             "lowest": round(float(60000.0 / rr[plausible].max()), 1) if plausible.any() else None,
                             "highest": round(float(60000.0 / rr[plausible].min()), 1) if plausible.any() else None}
    out["quality"] = {"intervals_outside_300_2000_ms": round(float(1 - plausible.mean()), 3),
                      "beats_moved_added_or_removed_by_correction": int(corrected),
                      "share_corrected": round(corrected / max(len(peaks), 1), 3)}
    if out["quality"]["share_corrected"] > 0.05 or out["quality"]["intervals_outside_300_2000_ms"] > 0.05:
        out["notes"].append("More than 5% of the beats were corrected or implausible: treat every HRV value as doubtful, and look at heart.png.")
    if kind == "ppg":
        out["notes"].append("From PPG these are pulse intervals: close to heart intervals at rest, less so during movement or stress.")
        if rate < 50:
            out["notes"].append(f"At {rate:.0f} Hz a beat is timed to {1000 / rate:.0f} ms: RMSSD is inflated by that much noise.")
    if duration >= MINIMUM["time_domain"] and plausible.mean() > 0.8:
        time = nk.hrv_time(peaks, sampling_rate=rate)
        out["hrv_time"] = {name: round(float(time[f"HRV_{name}"].iloc[0]), 2) for name in ("MeanNN", "SDNN", "RMSSD", "pNN50")}
        out["hrv_time"]["unit"] = "ms, pNN50 in %"
    else:
        out["notes"].append("Under 60 s of clean beats: no HRV, heart rate only.")
    if duration >= MINIMUM["frequency_domain"] and "hrv_time" in out:
        frequency = nk.hrv_frequency(peaks, sampling_rate=rate)
        out["hrv_frequency"] = {name: round(float(frequency[f"HRV_{name}"].iloc[0]), 5) for name in ("LF", "HF", "LFHF")
                                if f"HRV_{name}" in frequency}
    elif "hrv_time" in out:
        out["notes"].append("Under 5 minutes: no LF, HF nor LF/HF, which need that long to mean anything.")
    return out, clean, peaks


def figure(clean, peaks, rate, kind, path):
    import numpy as np
    need("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5))
    stop = int(min(len(clean), 20 * rate))
    t = np.arange(stop) / rate
    axes[0].plot(t, clean[:stop], lw=0.8, color="#333")
    shown = peaks[peaks < stop]
    axes[0].plot(shown / rate, clean[shown], "o", ms=4, color="#d1495b")
    axes[0].set(title=f"First {stop / rate:.0f} s of the cleaned {kind.upper()}, beats marked", xlabel="s")
    if len(peaks) > 2:
        axes[1].plot(peaks[1:] / rate, np.diff(peaks) / rate * 1000.0, lw=0.9, color="#00798c")
    axes[1].set(title="Interval between beats", xlabel="s", ylabel="ms")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("file")
    parser.add_argument("--channel", required=True)
    parser.add_argument("--kind", required=True, choices=["ecg", "ppg"])
    parser.add_argument("--rate", type=float, help="sampling rate, for a table that has none")
    parser.add_argument("--out", help="folder for heart.json and heart.png")
    args = parser.parse_args()
    values, rate = load_channel(args.file, args.channel, args.rate)
    out, clean, peaks = analyse(values, rate, args.kind)
    out = {"file": args.file, "channel": args.channel, **out}
    if args.out:
        folder = Path(args.out)
        folder.mkdir(parents=True, exist_ok=True)
        if clean is not None and peaks is not None and len(peaks):
            figure(clean, peaks, rate, args.kind, folder / "heart.png")
            out["figure"] = str(folder / "heart.png")
    save(out, "heart", args.out, "heart.json")


if __name__ == "__main__":
    main()
