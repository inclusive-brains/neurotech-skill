#!/usr/bin/env python3
"""A first look at an EEG recording: quality, mains, spectrum, band power, and an HTML report (MNE-Python).

    python eeg_report.py FILE --out DIR [--events a,b --tmin -0.2 --tmax 0.8] [--no-html]

Writes DIR/summary.json (read this) and DIR/report.html (give this to the person).
Nothing is cleaned or corrected: the point is to see the recording as it is.
"""

import argparse
from pathlib import Path

from _signals import load_raw, need, recorded, save, tidy_eeg

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


def summarise(raw):
    import numpy as np

    rate = raw.info["sfreq"]
    data = raw.get_data() * 1e6
    spread = (np.percentile(data, 84, axis=1) - np.percentile(data, 16, axis=1)) / 2   # robust sd, uV
    typical = float(np.median(spread))
    out = {"channels": len(raw.ch_names), "rate_hz": float(rate), "duration_s": round(raw.n_times / rate, 1),
           "typical_amplitude_uv": round(typical, 1)}
    out["suspect_channels"] = {
        "flat": [n for n, s in zip(raw.ch_names, spread) if s < 0.1 * typical or s < 0.5],
        "noisy": [n for n, s in zip(raw.ch_names, spread) if s > 4 * typical],
    }
    top = min(rate / 2 - 1, 70.0)
    spectrum = raw.compute_psd(method="welch", fmin=1.0, fmax=top, n_fft=int(min(raw.n_times, 4 * rate)), verbose="error")
    psd, freqs = spectrum.get_data(), spectrum.freqs
    mean = np.median(psd, axis=0)
    mains = {}
    for line in (50.0, 60.0):
        if line + 3 < top:
            peak = mean[np.abs(freqs - line) <= 0.5].max()
            around = np.median(mean[(np.abs(freqs - line) > 2) & (np.abs(freqs - line) < 6)])
            mains[f"{line:.0f}"] = round(float(10 * np.log10(peak / around)), 1)
    if mains:
        line, strength = max(mains.items(), key=lambda item: item[1])
        out["mains"] = {"db_above_neighbours": mains, "present": line + " Hz" if strength > 6 else "not visible"}
    total = (freqs >= 1) & (freqs <= min(45, top))
    relative = {}
    for band, (low, high) in BANDS.items():
        if high <= top:
            mask = (freqs >= low) & (freqs < high)
            relative[band] = round(float(np.median(psd[:, mask].sum(axis=1) / psd[:, total].sum(axis=1))), 3)
    out["relative_band_power"] = relative
    alpha = (freqs >= 7) & (freqs <= 13)
    posterior = [i for i, n in enumerate(raw.ch_names) if n.upper().startswith(("P", "O"))] or list(range(len(raw.ch_names)))
    back = np.median(psd[posterior], axis=0)
    out["alpha_peak_hz"] = round(float(freqs[alpha][back[alpha].argmax()]), 1)
    out["alpha_peak_is_a_peak"] = bool(back[alpha].max() > 1.5 * np.median(back[(freqs >= 4) & (freqs <= 20)]))
    step = max(1, int(round(0.5 / (freqs[1] - freqs[0]))))          # one point every half hertz: enough to draw
    out["spectrum"] = {"freqs_hz": [round(float(f), 2) for f in freqs[::step]],
                       "db": [round(float(v), 2) for v in 10 * np.log10(mean[::step] * 1e12)], "unit": "dB re 1 uV^2/Hz"}
    return out, spectrum


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("file")
    parser.add_argument("--out", required=True)
    parser.add_argument("--events", help="event types to average, comma separated")
    parser.add_argument("--tmin", type=float, default=-0.2)
    parser.add_argument("--tmax", type=float, default=0.8)
    parser.add_argument("--no-html", action="store_true", help="summary.json only (faster)")
    args = parser.parse_args()
    mne = need("mne")
    need("matplotlib")
    import matplotlib
    matplotlib.use("Agg")

    raw, positions = tidy_eeg(load_raw(args.file))
    if not raw.ch_names:
        raise SystemExit("no EEG channel recognised in this file: see inspect_recording.py")
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    out, spectrum = summarise(raw)
    out = {"file": args.file, "recorded": recorded(raw), "has_positions": positions, **out}
    events, event_id = mne.events_from_annotations(raw, verbose="error") if len(raw.annotations) else (None, {})
    out["events"] = {label: int((events[:, 2] == code).sum()) for label, code in event_id.items()}
    notes = []
    if out["suspect_channels"]["flat"] or out["suspect_channels"]["noisy"]:
        notes.append("Suspect channels are a first guess from amplitude alone: look at them in the report before excluding any.")
    if out.get("mains", {}).get("present", "not visible") != "not visible":
        notes.append(f"Mains at {out['mains']['present']}: notch it before any analysis above 40 Hz.")
    if not out["alpha_peak_is_a_peak"]:
        notes.append("No clear alpha peak: do not report an alpha peak frequency for this recording.")
    if out["duration_s"] < 60:
        notes.append("Under a minute of signal: band powers are rough estimates.")
    out["notes"] = notes
    if not args.no_html:
        report = mne.Report(title=f"EEG: {Path(args.file).name}", verbose="error")
        report.add_raw(raw, title="Recording", psd=False, butterfly=False)
        report.add_figure(spectrum.plot(show=False), title="Spectrum", caption="Welch, 1 Hz to 70 Hz or Nyquist, signal as recorded")
        if positions and len(raw.ch_names) >= 8:
            try:
                report.add_figure(spectrum.plot_topomap(bands={k: v for k, v in BANDS.items() if v[1] <= spectrum.freqs[-1]},
                                                        show=False), title="Band power over the scalp")
            except Exception as error:  # positions too few or overlapping
                notes.append(f"No scalp maps ({type(error).__name__}).")
        if args.events and events is not None:
            wanted = {label: event_id[label] for label in args.events.split(",") if label in event_id}
            if wanted:
                epochs = mne.Epochs(raw, events, wanted, args.tmin, args.tmax, baseline=(None, 0) if args.tmin < 0 else None,
                                    preload=True, verbose="error")
                report.add_epochs(epochs, title="Epochs", psd=False)
                for label in wanted:
                    report.add_evokeds(epochs[label].average(), titles=f"Average: {label} ({len(epochs[label])} trials)")
        report.save(folder / "report.html", overwrite=True, open_browser=False, verbose="error")
        out["report"] = str(folder / "report.html")
    save(out, "eeg", folder, "summary.json")


if __name__ == "__main__":
    main()
