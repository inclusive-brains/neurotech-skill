#!/usr/bin/env python3
"""What is in this recording? Prints one JSON object: signals, rates, duration, events, warnings, and what can be done with it.

    python inspect_recording.py FILE [--stream NAME]

Reads anything MNE reads (EDF, BDF, GDF, BrainVision, EEGLAB .set, FIF, CNT, ...), XDF
(pyxdf), tables (CSV, TSV, Parquet) and HDF5. Nothing is loaded in full and nothing is
written: run it first, on every file, before choosing an analysis.
"""

import argparse
import json
import re
import sys
from pathlib import Path

TABLES = {".csv", ".tsv", ".txt", ".parquet"}
HDF5 = {".h5", ".hdf5", ".hdf"}
PHYSIO = {  # what a channel is, from its name, when the file does not say
    "ecg": r"^(ecg|ekg|ii|lead.?(i|ii|iii))", "ppg": r"(ppg|pleth|bvp|pulse)", "eda": r"(eda|gsr|scl|skin.?cond)",
    "resp": r"(resp|breath|rsp|thor|abdo)", "emg": r"emg", "eog": r"(eog|[hv]eog)", "temp": r"(temp|skt)",
    "acc": r"(acc[xyz]?$|accel|gyro|mag[xyz])",
}
TEN_TWENTY = re.compile(r"^(fp|af|fc|ft|cp|tp|po|f|c|t|p|o|a|m|i)(z|\d{1,2})h?$", re.IGNORECASE)


def kind_of(name, declared=None):
    if declared and declared not in ("misc", "eeg"):
        return declared
    clean = re.sub(r"^(eeg|exg)[ _-]*", "", str(name).strip().lower()).rstrip(".")
    for kind, pattern in PHYSIO.items():
        if re.search(pattern, clean):
            return kind
    if TEN_TWENTY.match(clean.split("-")[0]):
        return "eeg"
    return declared or "unknown"


def inspect_mne(path):
    import mne

    mne.set_log_level("error")
    raw = mne.io.read_raw(path, preload=False)
    kinds = {name: kind_of(name, mne.channel_type(raw.info, i)) for i, name in enumerate(raw.ch_names)}
    out = {"reader": "mne", "format": type(raw).__name__, "rate_hz": float(raw.info["sfreq"]),
           "duration_s": round(raw.n_times / raw.info["sfreq"], 2), "n_channels": len(raw.ch_names),
           "channels_by_kind": group(kinds), "highpass_hz": raw.info["highpass"], "lowpass_hz": raw.info["lowpass"]}
    counts = {}
    for description in raw.annotations.description:
        counts[str(description)] = counts.get(str(description), 0) + 1
    out["events"] = dict(sorted(counts.items(), key=lambda item: -item[1])[:40])
    eeg = [name for name, kind in kinds.items() if kind == "eeg"]
    if eeg:
        # Units: MNE holds volts. Scalp EEG is 5 to 100 uV; anything far from that was saved in another unit
        stop = int(min(raw.n_times, 60 * raw.info["sfreq"]))
        data = raw.get_data(picks=eeg[:32], start=0, stop=stop) * 1e6
        import numpy as np
        spread = float(np.median(np.percentile(data, 84, axis=1) - np.percentile(data, 16, axis=1)) / 2)
        out["eeg_typical_amplitude_uv"] = round(spread, 2)
        out["eeg_has_positions"] = raw.get_montage() is not None
        named = sum(bool(TEN_TWENTY.match(re.sub(r"^eeg[ _-]*", "", n.lower()).rstrip(".").split("-")[0])) for n in eeg)
        out["eeg_names_are_10_20"] = named >= 0.8 * len(eeg)
    return out, kinds


def inspect_xdf(path, _stream):
    import pyxdf

    streams = pyxdf.resolve_streams(str(path))
    return {"reader": "pyxdf", "format": "XDF", "streams": [
        {"name": s["name"], "type": s["type"], "channels": s["channel_count"], "rate_hz": s["nominal_srate"]} for s in streams],
        "note": "The other scripts read this file directly: the first EEG stream as the signal, every stream with rate 0 as markers (references/formats.md)."}, {}


def inspect_table(path):
    import numpy as np
    import pandas as pd

    from _signals import read_table
    frame = read_table(path, nrows=200000)
    out = {"reader": "pandas", "format": path.suffix.lstrip(".").upper(), "rows_read": len(frame), "columns": [str(c) for c in frame.columns][:80]}
    numeric = frame.select_dtypes("number")
    time = next((c for c in frame.columns if re.fullmatch(r"(t|ts|secs?|seconds|date|datetime|time.*|timestamp.*)", str(c).strip().lower())), None)
    if time is not None:
        values = pd.to_numeric(frame[time], errors="coerce")
        seconds = values if values.notna().mean() > 0.9 else pd.to_datetime(frame[time], errors="coerce").astype("int64") / 1e9
        steps = np.diff(seconds.dropna().to_numpy())
        if len(steps) and np.mean(steps >= 0) < 0.99:
            time = None                                    # not a clock: it goes backwards
    if time is not None:
        steps = steps[steps > 0]
        if len(steps):
            step = float(np.median(steps))
            for unit, scale in (("s", 1.0), ("ms", 1e-3), ("us", 1e-6), ("ns", 1e-9)):
                if 0.5 <= 1.0 / (step * scale) <= 20000:   # a plausible sampling rate in this unit
                    out.update(time_column=str(time), time_unit=unit, rate_hz=round(1.0 / (step * scale), 3),
                               irregular_sampling=bool(np.std(steps) > 0.2 * step))
                    break
    if "rate_hz" not in out:
        out["note"] = "No time column found: the sampling rate must come from the person or the device's documentation, never from a guess."
    kinds = {str(c): kind_of(c) for c in numeric.columns if c != time}
    out["channels_by_kind"] = group(kinds)
    eeg = [c for c in numeric.columns if kinds.get(str(c)) == "eeg"]
    if eeg:
        values = numeric[eeg].to_numpy(dtype=float)
        spread = float(np.nanmedian(np.nanpercentile(values, 84, axis=0) - np.nanpercentile(values, 16, axis=0)) / 2)
        out["eeg_typical_value_as_stored"] = round(spread, 3)
        out["eeg_unit_guess"] = ("microvolts" if 1 <= spread <= 500 else "volts" if 1e-6 <= spread <= 5e-4 else
                                 "unclear: not microvolts nor volts by its size, ask or read the device's documentation")
    if "rate_hz" in out and len(frame):
        out["duration_s"] = round(len(frame) / out["rate_hz"], 2)
    return out, kinds


def inspect_hdf5(path):
    import pandas as pd

    out = {"reader": "pandas.HDFStore", "format": "HDF5"}
    try:
        with pd.HDFStore(str(path), mode="r") as store:
            keys = store.keys()
            out["tables"] = {}
            for key in keys[:60]:
                storer = store.get_storer(key)
                rows = getattr(storer, "nrows", None)
                columns = list(getattr(getattr(storer, "table", None), "colnames", []) or [])[:6]
                out["tables"][key] = {"rows": rows, "first_columns": columns}
        if any(k.startswith("/eeg") for k in keys) and "/events" in keys:
            out["note"] = "A Prometheus BCI session: load it with the Prometheus lab (references/prometheus.md)."
    except Exception as error:  # not a pandas store: plain HDF5
        import h5py
        with h5py.File(path, "r") as handle:
            found = []
            handle.visititems(lambda name, item: found.append({"name": name, "shape": getattr(item, "shape", None)}) if len(found) < 60 else None)
        out.update(reader="h5py", datasets=[f for f in found if f["shape"] is not None], note=f"not a pandas store ({type(error).__name__})")
    return out, {}


def group(kinds):
    grouped = {}
    for name, kind in kinds.items():
        grouped.setdefault(kind, []).append(name)
    return {kind: {"count": len(names), "names": names[:24] + (["..."] if len(names) > 24 else [])} for kind, names in grouped.items()}


def advise(out, kinds):
    """Warnings a person must hear before any result, and the analyses this file allows."""
    warnings, possible = [], []
    present = set(kinds.values())
    rate, duration = out.get("rate_hz"), out.get("duration_s")
    amplitude = out.get("eeg_typical_amplitude_uv")
    if amplitude is not None and not 1.0 <= amplitude <= 500.0:
        warnings.append(f"EEG amplitude is about {amplitude} uV once read as volts: the file is probably in another unit. Fix the scale before anything else.")
    if "eeg" in present:
        possible.append("eeg: quality, spectra, band power, artifacts (references/eeg.md)")
        if not out.get("eeg_has_positions", True) and not out.get("eeg_names_are_10_20", True):
            warnings.append("EEG channels have neither positions nor 10-20 names: no scalp maps, and no index that needs a site.")
        if rate and rate < 100:
            warnings.append(f"Sampled at {rate} Hz: nothing above {rate / 2:.0f} Hz exists in this file, and beta is at its edge.")
        if duration and duration < 60:
            warnings.append(f"{duration} s of signal: spectra will be rough, and no resting measure is stable under a minute.")
        events = {k: v for k, v in out.get("events", {}).items() if v >= 10}
        if len(events) >= 2:
            fewest = min(events.values())
            possible.append(f"decoding: {len(events)} event types with 10 trials or more, fewest {fewest} (references/decoding.md)")
            if fewest < 30:
                warnings.append(f"Only {fewest} trials in the smallest class: a decoder can score well above chance by luck. Report the chance threshold.")
        elif "events" in out:
            possible.append("no decoding: fewer than two event types with 10 trials")
    for kind, label in (("ecg", "heart from ECG"), ("ppg", "heart from PPG")):
        if kind in present:
            possible.append(f"{label}: beats, heart rate, HRV (references/physiology.md)")
            if duration and duration < 120:
                warnings.append(f"{duration} s: enough for heart rate and RMSSD, not for frequency-domain HRV (5 minutes).")
            if rate and rate < (100 if kind == "ecg" else 25):
                warnings.append(f"{kind.upper()} at {rate} Hz: beat times are too coarse for HRV.")
    for kind, label in (("eda", "electrodermal activity"), ("resp", "respiration"), ("emg", "muscle activity")):
        if kind in present:
            possible.append(f"{label} (references/physiology.md)")
    if "unknown" in present:
        warnings.append("Some channels could not be identified from their names: ask what they are before using them.")
    out["warnings"], out["possible"] = warnings, possible
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("file")
    parser.add_argument("--stream", help="XDF: the stream to describe")
    parser.add_argument("--out", help="folder for inspect.json; the dashboard in the folder above is rebuilt")
    args = parser.parse_args()
    path = Path(args.file).expanduser()
    if not path.exists():
        sys.exit(f"no such file: {path}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".xdf":
            out, kinds = inspect_xdf(path, args.stream)
        elif suffix in TABLES:
            out, kinds = inspect_table(path)
        elif suffix in HDF5:
            out, kinds = inspect_hdf5(path)
        else:
            out, kinds = inspect_mne(path)
    except ImportError as error:
        sys.exit(f"missing library: {error.name}. Run check_env.py for the install line.")
    out = {"file": str(path), "size_mb": round(path.stat().st_size / 1e6, 2), **out}
    from _signals import save
    save(advise(out, kinds), "inspect", args.out, "inspect.json")


if __name__ == "__main__":
    main()
