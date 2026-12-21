#!/usr/bin/env python3
"""Can the event types of a recording be told apart from the EEG? Cross-validated decoders with their chance threshold.

    python decode.py FILE [FILE ...] --classes a,b [--tmin 0.5 --tmax 2.5] [--band 8,30]
                     [--picks all|central|posterior|C3,Cz,C4] [--pipelines riemann,csp] [--out DIR]

Several files are several sessions: scores are then also given trained on some sessions and
tested on another, which is the number that says what a model will do tomorrow.
Filtering is causal, as it would be online. Prints JSON.
"""

import argparse

from _signals import chance_threshold, load_raw, need, save, tidy_eeg

REGIONS = {"central": ("FC", "C", "CP"), "posterior": ("P", "PO", "O"), "frontal": ("FP", "AF", "F")}


def pick(raw, picks):
    import re
    if picks == "all":
        return raw
    if picks in REGIONS:
        names = [n for n in raw.ch_names if (m := re.match(r"^([A-Za-z]+)", n)) and m.group(1).upper() in REGIONS[picks]]
    else:
        wanted = {p.strip().lower() for p in picks.split(",")}
        names = [n for n in raw.ch_names if n.lower() in wanted]
    if len(names) < 2:
        raise SystemExit(f"fewer than two channels for --picks {picks}; channels: {raw.ch_names}")
    return raw.pick(names)


def epochs_of(path, classes, tmin, tmax, band, picks):
    mne = need("mne")
    raw, _ = tidy_eeg(load_raw(path))
    raw = pick(raw, picks)
    raw.filter(band[0], band[1], method="iir", phase="forward", iir_params=dict(order=4, ftype="butter"), verbose="error")
    events, event_id = mne.events_from_annotations(raw, verbose="error")
    wanted = {label: event_id[label] for label in classes if label in event_id}
    if len(wanted) < 2:
        raise SystemExit(f"{path}: needs two of the classes {classes}; this file has {sorted(event_id)}")
    epochs = mne.Epochs(raw, events, wanted, tmin, tmax, baseline=None, preload=True, verbose="error")
    names = {code: label for label, code in epochs.event_id.items()}
    return epochs.get_data(copy=True) * 1e6, [names[code] for code in epochs.events[:, 2]], raw.ch_names


def pipelines(names):
    need("pyriemann")
    from pyriemann.estimation import Covariances
    from pyriemann.spatialfilters import CSP
    from pyriemann.tangentspace import TangentSpace
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    known = {
        "riemann": ("covariances, tangent space, logistic regression",
                    lambda: make_pipeline(Covariances("oas"), TangentSpace(), LogisticRegression(max_iter=1000))),
        "csp": ("common spatial patterns, linear discriminant analysis",
                lambda: make_pipeline(Covariances("oas"), CSP(nfilter=6), LinearDiscriminantAnalysis())),
    }
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f"unknown pipeline {unknown}; known: {sorted(known)}. Deep networks: references/decoding.md")
    return {n: known[n] for n in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--classes", required=True)
    parser.add_argument("--tmin", type=float, default=0.5)
    parser.add_argument("--tmax", type=float, default=2.5)
    parser.add_argument("--band", default="8,30")
    parser.add_argument("--picks", default="all")
    parser.add_argument("--pipelines", default="riemann,csp")
    parser.add_argument("--out")
    args = parser.parse_args()
    import numpy as np
    from sklearn.model_selection import LeaveOneGroupOut, RepeatedStratifiedKFold, cross_val_score

    classes = args.classes.split(",")
    band = tuple(float(v) for v in args.band.split(","))
    X, y, groups, channels = [], [], [], None
    for index, path in enumerate(args.files):
        Xs, ys, names = epochs_of(path, classes, args.tmin, args.tmax, band, args.picks)
        if channels is not None and names != channels:
            raise SystemExit(f"the files do not have the same channels: {channels} and {names}")
        channels = names
        X.append(Xs); y += ys; groups += [index] * len(ys)
    X, y, groups = np.concatenate(X), np.array(y), np.array(groups)
    counts = {label: int((y == label).sum()) for label in sorted(set(y))}
    fewest = min(counts.values())
    # Kept exact for the comparisons: a score equal to the threshold is not above it, and rounding must not make it so
    threshold = chance_threshold(len(y), len(counts))
    out = {"files": args.files, "trials": counts, "channels": channels, "window_s": [args.tmin, args.tmax], "band_hz": list(band),
           "filter": "causal", "chance": round(max(counts.values()) / len(y), 3),
           "chance_threshold_p05": round(threshold, 3), "scores": {}, "notes": []}
    if fewest < 5:
        raise SystemExit(f"a class has {fewest} trials: nothing can be cross-validated")
    folds = min(5, fewest)
    for name, (description, make) in pipelines(args.pipelines.split(",")).items():
        cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=10, random_state=0)
        scores = cross_val_score(make(), X, y, cv=cv).reshape(10, folds).mean(axis=1)
        entry = {"pipeline": description, "accuracy": round(float(scores.mean()), 3), "sd_over_repeats": round(float(scores.std()), 3),
                 "above_chance_threshold": bool(scores.mean() > threshold + 1e-9)}
        if len(args.files) > 1:
            across = cross_val_score(make(), X, y, groups=groups, cv=LeaveOneGroupOut())
            # Each trial is tested once, by a model that never saw its session: all of them count against the threshold
            pooled = float(np.average(across, weights=np.bincount(groups)))
            entry["trained_on_other_sessions"] = {
                "accuracy": round(pooled, 3), "per_session": [round(float(s), 3) for s in across],
                "above_chance_threshold": bool(pooled > threshold + 1e-9)}
        out["scores"][name] = entry
    carried = [e["trained_on_other_sessions"] for e in out["scores"].values() if "trained_on_other_sessions" in e]
    if carried and not any(c["above_chance_threshold"] for c in carried):
        out["notes"].append("Trained on the other sessions, no pipeline beats chance on a session it has not seen: "
                            "whatever separates the classes within a session does not carry over to another one.")
    if len(args.files) == 1:
        out["notes"].append("One session: cross-validation within it says whether the classes differ in this recording, not how a model will do on another day.")
    if fewest < 30:
        out["notes"].append(f"{fewest} trials in the smallest class: the chance threshold is wide, and a score near it proves nothing.")
    if args.tmin < 0.3:
        out["notes"].append("The window starts under 0.3 s after the event: what is decoded may be the response to the cue (eyes, evoked potential), not the task.")
    if not any(s["above_chance_threshold"] for s in out["scores"].values()):
        out["notes"].append("No pipeline beats the chance threshold: these classes are not distinguishable here.")
    save(out, "decoding", args.out, "decoding.json")


if __name__ == "__main__":
    main()
