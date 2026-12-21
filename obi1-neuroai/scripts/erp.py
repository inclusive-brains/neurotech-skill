#!/usr/bin/env python3
"""Evoked responses: the average of the EEG after each kind of event, and whether two kinds differ.

    python erp.py FILE... --events target,standard --picks Pz [--tmin -0.2 --tmax 0.8] [--out DIR]

For each event type: the average over trials at the chosen site, with its standard error.
For the first two: their difference, and a cluster permutation test over time that says
when they differ, without choosing a window by eye. Choose --picks before looking at the
result (Pz or `parietal` for a P300, Cz for an N100, `central` for motor potentials):
picking the site where the difference looks largest and then testing it there is the
classic way to find an effect that is not one. Prints JSON.
"""

import argparse

from _signals import load_raw, need, pick, recorded, save, tidy_eeg


def trials_of(path, events, tmin, tmax, picks, band, reject_uv):
    mne = need("mne")
    raw, _ = tidy_eeg(load_raw(path))
    when = recorded(raw)
    raw.filter(band[0], band[1], verbose="error")          # zero-phase: this describes a recording, it does not run online
    raw = pick(raw, picks)
    found, event_id = mne.events_from_annotations(raw, verbose="error")
    wanted = {label: event_id[label] for label in events if label in event_id}
    if not wanted:
        raise SystemExit(f"{path}: none of the events {events}; this file has {sorted(event_id)}")
    epochs = mne.Epochs(raw, found, wanted, tmin, tmax, baseline=(tmin, 0.0) if tmin < 0 else None, preload=True, verbose="error",
                        reject=dict(eeg=reject_uv * 1e-6) if reject_uv else None)
    names = {code: label for label, code in epochs.event_id.items()}
    before = {label: int((found[:, 2] == code).sum()) for label, code in wanted.items()}
    data = epochs.get_data(copy=True).mean(axis=1) * 1e6          # the chosen sites averaged: trials x times, uV
    return data, [names[code] for code in epochs.events[:, 2]], epochs.times, raw.ch_names, before, when


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--events", required=True, help="event types, comma separated; the first two are compared")
    parser.add_argument("--picks", required=True, help="a site (Pz), several (Cz,Pz), or a region: parietal, central, posterior, frontal, all")
    parser.add_argument("--tmin", type=float, default=-0.2)
    parser.add_argument("--tmax", type=float, default=0.8)
    parser.add_argument("--band", default="0.1,30", help="filter, Hz (default 0.1,30; a high-pass above 0.3 distorts slow components)")
    parser.add_argument("--reject-uv", type=float, default=150.0, help="drop trials whose range exceeds this, in microvolts; 0 keeps all")
    parser.add_argument("--out")
    args = parser.parse_args()
    import numpy as np
    mne = need("mne")

    events = [e.strip() for e in args.events.split(",")]
    band = tuple(float(v) for v in args.band.split(","))
    data, labels, times, channels, offered, dates = [], [], None, None, {}, []
    for path in args.files:
        d, l, t, names, before, when = trials_of(path, events, args.tmin, args.tmax, args.picks, band, args.reject_uv)
        if times is not None and (len(t) != len(times) or names != channels):
            raise SystemExit("the files do not have the same channels or sampling rate")
        times, channels = t, names
        data.append(d); labels += l; dates.append(when)
        for label, count in before.items():
            offered[label] = offered.get(label, 0) + count
    data, labels = np.concatenate(data), np.array(labels)
    step = max(1, int(np.ceil(len(times) / 250)))           # 250 points at most: enough to draw
    out = {"files": args.files, "recorded": max((d for d in dates if d), default=None), "channels": channels, "window_s": [args.tmin, args.tmax],
           "band_hz": list(band), "filter": "zero-phase", "baseline_s": [args.tmin, 0.0] if args.tmin < 0 else None,
           "times_ms": [round(float(t) * 1000, 1) for t in times[::step]], "conditions": {}, "notes": []}
    kept = [e for e in events if (labels == e).any()]
    for event in kept:
        trials = data[labels == event]
        out["conditions"][event] = {
            "trials": int(len(trials)), "dropped": int(offered.get(event, len(trials)) - len(trials)),
            "mean_uv": [round(float(v), 3) for v in trials.mean(axis=0)[::step]],
            "sem_uv": [round(float(v), 3) for v in (trials.std(axis=0, ddof=1) / np.sqrt(len(trials)))[::step]] if len(trials) > 1 else None}
        if len(trials) < 30:
            out["notes"].append(f"{len(trials)} trials of '{event}': for small components, an average of fewer than about 30 is mostly noise.")
        dropped = out["conditions"][event]["dropped"]
        if dropped > 0.33 * offered.get(event, 1):
            out["notes"].append(f"{dropped} of {offered[event]} '{event}' trials were dropped for exceeding {args.reject_uv:g} uV: the recording is the problem, not the threshold.")
    if len(kept) >= 2:
        a, b = data[labels == kept[0]], data[labels == kept[1]]
        difference = a.mean(axis=0) - b.mean(axis=0)
        after = times >= 0
        peak = int(np.flatnonzero(after)[np.abs(difference[after]).argmax()])
        out["difference"] = {"of": f"{kept[0]} minus {kept[1]}", "uv": [round(float(v), 3) for v in difference[::step]],
                             "largest": {"ms": round(float(times[peak]) * 1000), "uv": round(float(difference[peak]), 2)}}
        if min(len(a), len(b)) >= 5:
            _, clusters, p_values, _ = mne.stats.permutation_cluster_test([a, b], n_permutations=2000, seed=0, out_type="mask", verbose="error")
            found = [{"from_ms": round(float(times[mask][0]) * 1000), "to_ms": round(float(times[mask][-1]) * 1000), "p": round(float(p), 4),
                      "mean_difference_uv": round(float(difference[mask].mean()), 2)}
                     for mask, p in zip(clusters, p_values) if p < 0.05 and times[mask][-1] > 0]
            out["difference"]["clusters_p05"] = found
            out["difference"]["test"] = "cluster permutation over time, 2000 permutations, at the chosen sites"
            if not found:
                out["notes"].append(f"No stretch of time where '{kept[0]}' and '{kept[1]}' differ beyond what shuffling the trials gives: no difference found.")
            else:
                out["notes"].append("A cluster says the conditions differ somewhere in that stretch, not exactly when the difference begins or ends.")
        else:
            out["notes"].append("Fewer than 5 trials in a condition: no test.")
        out["notes"].append("Latencies are relative to the markers: a display or transmission delay shifts them all by the same unknown amount unless it was measured.")
    out["notes"].append(f"Averaged over {', '.join(channels)}, chosen before the analysis. Trying several sites and keeping the best one makes the test meaningless.")
    save(out, "erp", args.out, "erp.json")


if __name__ == "__main__":
    main()
