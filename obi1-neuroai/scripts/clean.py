#!/usr/bin/env python3
"""Clean an EEG recording, and say exactly what was taken out: mains, bad channels, eye, muscle and heart components.

    python clean.py FILE --out DIR [--mains auto|50|60|none] [--no-ica]

Writes DIR/cleaned_raw.fif and DIR/clean.json (what was done, and the recording before and
after). Three steps, each skipped when the recording cannot support it:

1. the mains frequency found in the spectrum is notched out;
2. channels that are flat, noisy or unlike their neighbours are found (pyprep) and rebuilt
   from the others when electrode positions are known;
3. an independent component analysis is labelled by ICLabel, and the components it calls
   eye, muscle, heart, line noise or channel noise with more than 80% confidence are removed.
   This needs 16 channels and a minute of signal: under that, components do not separate.

Cleaning removes brain signal too. Use it to describe a recording; for a decoder, run
decode.py on the recording as it is, and keep this for when a known artifact is the problem.
"""

import argparse
import importlib.util
from pathlib import Path

from _signals import load_raw, need, recorded, save, tidy_eeg
from eeg_report import summarise

REMOVE = ("eye blink", "muscle artifact", "heart beat", "line noise", "channel noise")


def power(raw):
    """Total power of the recording, and the size of the signal at the front of the head, where the eyes show (uV)."""
    import re

    import numpy as np
    data = raw.get_data() * 1e6
    data = data - data.mean(axis=1, keepdims=True)
    front = [i for i, name in enumerate(raw.ch_names) if re.match(r"^(FP|AF)", name, re.IGNORECASE)]
    spread = lambda rows: float(np.median(np.percentile(data[rows], 97.5, axis=1) - np.percentile(data[rows], 2.5, axis=1)) / 2)
    return float((data ** 2).sum()), (round(spread(front), 1) if front else None)


def bad_channels(raw, first_guess):
    """Channels to set aside, and how they were found."""
    if importlib.util.find_spec("pyprep") is None:
        return sorted(set(first_guess)), "amplitude alone (install pyprep for a better search)"
    from pyprep.find_noisy_channels import NoisyChannels
    import contextlib
    import sys
    with contextlib.redirect_stdout(sys.stderr):     # pyprep prints as it goes: only the result goes to stdout
        finder = NoisyChannels(raw.copy().filter(1.0, None, verbose="error"), random_state=0)
        finder.find_all_bads(ransac=False)
    return sorted(set(finder.get_bads())), "pyprep: deviation, correlation with neighbours, high-frequency noise"


def remove_components(raw, notes):
    """Fit, label and remove artifact components. Returns the cleaned recording and what was removed."""
    if importlib.util.find_spec("mne_icalabel") is None:
        notes.append("Eye and muscle components were not removed: that needs mne-icalabel (pip install mne-icalabel onnxruntime).")
        return raw, None
    from mne.preprocessing import ICA
    from mne_icalabel import label_components

    rate = raw.info["sfreq"]
    good = [c for c in raw.ch_names if c not in raw.info["bads"]]
    top = 100.0 if rate > 220 else None        # ICLabel was trained on 1-100 Hz, average reference
    for_ica = raw.copy().filter(1.0, top, verbose="error").set_eeg_reference("average", verbose="error")
    # No more components than the signal holds: a rebuilt channel adds none, and the average reference takes one away.
    # Asking for more makes the separation unstable and can blow the signal up.
    import mne
    rank = int(mne.compute_rank(for_ica, tol=1e-6, tol_kind="relative", verbose="error")["eeg"])
    if rank < 8:
        notes.append(f"Only {rank} independent signals in this recording: too few to separate eye and muscle activity. Components not searched.")
        return raw, None
    ica = ICA(n_components=min(20, rank - 1, len(good) - 1), method="infomax", fit_params=dict(extended=True), random_state=0, max_iter="auto")
    ica.fit(for_ica, verbose="error")
    labels = label_components(for_ica, ica, method="iclabel")
    removed = [{"component": int(i), "label": label, "confidence": round(float(p), 2)}
               for i, (label, p) in enumerate(zip(labels["labels"], labels["y_pred_proba"])) if label in REMOVE and p > 0.8]
    ica.exclude = [r["component"] for r in removed]
    cleaned = ica.apply(raw.copy(), verbose="error") if removed else raw
    import numpy as np
    if removed and not np.sqrt(np.mean(cleaned.get_data() ** 2)) <= 1.5 * np.sqrt(np.mean(raw.get_data() ** 2)):
        # Removing something cannot make the signal larger: the separation failed, keep the recording as it was
        notes.append("Removing the components made the signal larger, which cannot be right: they were left in.")
        ica.exclude, removed, cleaned = [], [], raw
    kept = {}
    for label in labels["labels"]:
        kept[label] = kept.get(label, 0) + 1
    return cleaned, {"components": int(ica.n_components_), "labelled": kept, "removed": removed}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("file")
    parser.add_argument("--out", required=True)
    parser.add_argument("--mains", default="auto", help="auto (found in the spectrum), 50, 60 or none")
    parser.add_argument("--no-ica", action="store_true", help="mains and bad channels only")
    args = parser.parse_args()
    import numpy as np
    need("mne")

    raw, positions = tidy_eeg(load_raw(args.file))
    if not raw.ch_names:
        raise SystemExit("no EEG channel recognised in this file: see inspect_recording.py")
    rate, duration = raw.info["sfreq"], raw.n_times / raw.info["sfreq"]
    before, _ = summarise(raw)
    total_before, front_before = power(raw)
    notes, steps = [], []
    out = {"file": args.file, "recorded": recorded(raw), "channels": len(raw.ch_names), "rate_hz": float(rate), "duration_s": round(duration, 1)}

    # 1. mains
    found = before.get("mains", {}).get("present", "not visible")
    mains = None if args.mains == "none" else float(args.mains) if args.mains in ("50", "60") else (float(found.split()[0]) if found != "not visible" else None)
    if mains and mains + 2 < rate / 2:
        raw.notch_filter([f for f in (mains, 2 * mains) if f + 2 < rate / 2], verbose="error")
        steps.append(f"Mains at {mains:g} Hz notched out.")
    else:
        steps.append("No mains found in the spectrum: nothing notched.")
    out["mains_hz"] = mains

    # 2. bad channels
    suspects = before["suspect_channels"]["flat"] + before["suspect_channels"]["noisy"]
    bads, how = bad_channels(raw, suspects)
    out["bad_channels"] = {"found": bads, "how": how, "rebuilt": False}
    if len(bads) > 0.25 * len(raw.ch_names):
        notes.append(f"{len(bads)} of {len(raw.ch_names)} channels look bad: too many to rebuild from the others. They were left as they are; the recording itself is in doubt.")
        steps.append(f"{len(bads)} channels flagged, none rebuilt.")
    elif bads:
        raw.info["bads"] = bads
        if positions:
            raw.interpolate_bads(reset_bads=True, verbose="error")
            out["bad_channels"]["rebuilt"] = True
            steps.append(f"{len(bads)} channel(s) rebuilt from their neighbours: {', '.join(bads)}.")
            notes.append("A rebuilt channel carries no information of its own: do not interpret it by itself.")
        else:
            steps.append(f"{len(bads)} channel(s) marked bad, not rebuilt (no electrode positions): {', '.join(bads)}.")
    else:
        steps.append("No bad channel found.")

    # 3. components
    out["ica"] = None
    if args.no_ica:
        steps.append("Components not searched (--no-ica).")
    elif len(raw.ch_names) < 16 or duration < 60:
        steps.append("Components not searched.")
        notes.append(f"{len(raw.ch_names)} channels and {duration:.0f} s: eye and muscle activity cannot be separated from the brain's with under 16 channels "
                     "or a minute of signal. Leave out the contaminated moments instead.")
    else:
        raw, out["ica"] = remove_components(raw, notes)
        if out["ica"]:
            removed = out["ica"]["removed"]
            steps.append(f"{len(removed)} of {out['ica']['components']} components removed" +
                         (": " + ", ".join(f"{r['label']} ({r['confidence']:.0%})" for r in removed) + "." if removed else ": none was an artifact with enough confidence."))

    after, _ = summarise(raw)
    out["steps"] = steps
    for name, stats in (("before", before), ("after", after)):
        out[name] = {k: stats[k] for k in ("typical_amplitude_uv", "relative_band_power", "spectrum")}
    total_after, front_after = power(raw)
    out["power_removed_share"] = round(float(np.clip(1.0 - total_after / total_before, -1, 1)), 3)
    if front_before is not None:
        out["frontal_range_uv"] = {"before": front_before, "after": front_after}     # where blinks show
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    raw.save(folder / "cleaned_raw.fif", overwrite=True, verbose="error")
    out["cleaned"] = str(folder / "cleaned_raw.fif")
    if out["power_removed_share"] > 0.5:
        notes.append(f"{out['power_removed_share']:.0%} of the signal's power was removed: most of what was recorded was not brain signal. Look at what is left before trusting it.")
    notes.append("Cleaning takes out some brain signal with the artifacts. Say that it was done, and how, with any result computed on the cleaned file.")
    notes.append("The components were found on the whole recording: a decoder cross-validated on the cleaned file has seen a little of its test trials.")
    out["notes"] = notes
    save(out, "clean", folder, "clean.json")


if __name__ == "__main__":
    main()
