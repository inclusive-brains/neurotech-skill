#!/usr/bin/env python3
"""Does a pretrained brain model tell the conditions apart better than a classical decoder? A linear probe, side by side.

    python probe.py FILE... --classes a,b [--model cbramod|ubm-tiny|ubm-small|ubm-base]
                    [--tmin 0.5 --tmax 2.5] [--picks all] [--out DIR]

The pretrained model is frozen: each trial goes through it once and comes out as a vector
(its embedding), and a logistic regression is cross-validated on those vectors. The same
trials, in the same splits, go through the classical Riemannian decoder. Both scores are
printed with the chance threshold: a foundation model that does not beat the baseline on
this recording is a finding, not a failure.

Models:
  cbramod    CBraMod (Wang et al., 2024), through braindecode. Any channels; 200 Hz; whole
             seconds. Weights: 20 MB from Hugging Face, BSD-3-Clause.
  ubm-SIZE   Meta's Universal Brain Model (xtiny, tiny, small, base). Python 3.12 or later.
             Weights from Hugging Face, CC BY-NC 4.0: non-commercial use only.

The first use of a model downloads its weights: say which, and how large, before running.
"""

import argparse
import contextlib
import sys

from _signals import chance_threshold, load_raw, need, pick, recorded, save, tidy_eeg

MODELS = {
    "cbramod": {"name": "CBraMod", "weights": "braindecode/cbramod-pretrained", "licence": "BSD-3-Clause", "commercial_use": True,
                "reference": "Wang et al., 2024, arXiv:2412.07236"},
    "ubm": {"name": "Universal Brain Model", "weights": "facebook/universal-brain-{size}", "licence": "CC BY-NC 4.0", "commercial_use": False,
            "reference": "Meta, 2026"},
}


def trials(path, classes, tmin, tmax, picks):
    """The recording (broad band, for the pretrained model), its trial onsets in seconds, their labels."""
    mne = need("mne")
    raw, _ = tidy_eeg(load_raw(path))
    raw = pick(raw, picks)
    events, event_id = mne.events_from_annotations(raw, verbose="error")
    wanted = {label: event_id[label] for label in classes if label in event_id}
    if len(wanted) < 2:
        raise SystemExit(f"{path}: needs two of the classes {classes}; this file has {sorted(event_id)}")
    names = {code: label for label, code in wanted.items()}
    keep = [e for e in events if e[2] in names and (e[0] - raw.first_samp) / raw.info["sfreq"] + tmax <= raw.times[-1]]
    onsets = [(e[0] - raw.first_samp) / raw.info["sfreq"] + tmin for e in keep]
    return raw, onsets, [names[e[2]] for e in keep]


def cut(raw, onsets, seconds, band, rate=None, causal=False):
    """Trials as an array (trials x channels x times, uV), filtered, at `rate` when given."""
    import numpy as np
    work = raw.copy()
    if causal:
        work.filter(band[0], band[1], method="iir", phase="forward", iir_params=dict(order=4, ftype="butter"), verbose="error")
    else:
        work.filter(band[0], min(band[1], work.info["sfreq"] / 2 - 1), verbose="error")
    if rate and abs(work.info["sfreq"] - rate) > 1e-6:
        work.resample(rate, verbose="error")
    n = int(round(seconds * work.info["sfreq"]))
    data = work.get_data() * 1e6
    return np.stack([data[:, int(round(o * work.info["sfreq"])):int(round(o * work.info["sfreq"])) + n] for o in onsets])


def embed_cbramod(raw, onsets, seconds):
    """One vector per trial: CBraMod's tokens (one per channel and second), averaged over time and kept per channel."""
    import numpy as np
    torch = need("torch")
    need("braindecode", "braindecode[hub]")
    from braindecode.models import CBraMod

    whole = int(seconds)                      # the model reads patches of one second at 200 Hz
    if whole < 1:
        raise SystemExit("CBraMod reads whole seconds: the window (--tmax minus --tmin) must be 1 s or more")
    x = cut(raw, onsets, whole, (0.3, 75.0), rate=200.0) / 100.0      # in units of 100 uV, as the model was trained
    with contextlib.redirect_stdout(sys.stderr):
        model = CBraMod.from_pretrained(MODELS["cbramod"]["weights"], n_chans=x.shape[1], n_times=x.shape[2], n_outputs=2).eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(x), 16):
            tokens = model(torch.as_tensor(x[start:start + 16], dtype=torch.float32), return_features=True)["features"]
            out.append(tokens.mean(dim=2).flatten(1).numpy())          # trials x (channels * 200)
    return np.concatenate(out).astype(np.float64), whole


def embed_ubm(raw, onsets, seconds, size):
    """One vector per trial from Meta's Universal Brain Model: its tokens averaged over time, kept per channel."""
    import numpy as np
    torch = need("torch")
    ub = need("universal_brain", "universal-brain")
    with contextlib.redirect_stdout(sys.stderr):
        processor = ub.load_processor(size, device="eeg")
        encoder = ub.load_encoder(size, device="eeg", progress=False)
    inputs = processor(raw, starts=[float(o) for o in onsets], duration=float(seconds))
    with torch.no_grad():
        tokens = encoder(**inputs)
    n, channels, width = tokens.shape[0], inputs["x"].shape[1], tokens.shape[-1]
    if tokens.numel() % (n * channels * width) == 0:
        tokens = tokens.reshape(n, channels, -1, width).mean(dim=2).reshape(n, -1)
    else:
        tokens = tokens.reshape(n, -1, width).mean(dim=1)
    return tokens.cpu().numpy().astype(np.float64), seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--classes", required=True)
    parser.add_argument("--model", default="cbramod", choices=["cbramod", "ubm-xtiny", "ubm-tiny", "ubm-small", "ubm-base"])
    parser.add_argument("--tmin", type=float, default=0.5)
    parser.add_argument("--tmax", type=float, default=2.5)
    parser.add_argument("--picks", default="all")
    parser.add_argument("--out")
    args = parser.parse_args()
    import numpy as np
    need("pyriemann")
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    family, _, size = args.model.partition("-")
    card = dict(MODELS[family])
    card["weights"] = card["weights"].format(size=size)
    classes, seconds = args.classes.split(","), args.tmax - args.tmin
    embeddings, baseline, labels, dates, channels = [], [], [], [], None
    for path in args.files:
        raw, onsets, names = trials(path, classes, args.tmin, args.tmax, args.picks)
        if channels is not None and raw.ch_names != channels:
            raise SystemExit("the files do not have the same channels")
        channels = raw.ch_names
        vectors, used = embed_cbramod(raw, onsets, seconds) if family == "cbramod" else embed_ubm(raw, onsets, seconds, size)
        embeddings.append(vectors)
        baseline.append(cut(raw, onsets, seconds, (8.0, 30.0), causal=True))
        labels += names
        dates.append(recorded(raw))
    X, B, y = np.concatenate(embeddings), np.concatenate(baseline), np.array(labels)
    counts = {label: int((y == label).sum()) for label in sorted(set(y))}
    fewest = min(counts.values())
    if fewest < 5:
        raise SystemExit(f"a class has {fewest} trials: nothing can be cross-validated")
    folds, threshold = min(5, fewest), chance_threshold(len(y), len(counts))
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=10, random_state=0)       # the same splits for both
    pipelines = {
        "pretrained": (f"{card['name']} embeddings, logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X),
        "riemann": ("covariances (8-30 Hz), tangent space, logistic regression",
                    make_pipeline(Covariances("oas"), TangentSpace(), LogisticRegression(max_iter=1000)), B),
    }
    out = {"files": args.files, "recorded": max((d for d in dates if d), default=None), "model": card, "model_key": args.model,
           "trials": counts, "channels": channels, "window_s": [args.tmin, args.tmin + used], "embedding_size": int(X.shape[1]),
           "chance": round(max(counts.values()) / len(y), 3), "chance_threshold_p05": round(threshold, 3), "scores": {}, "notes": []}
    for name, (description, pipeline, data) in pipelines.items():
        scores = cross_val_score(pipeline, data, y, cv=cv).reshape(10, folds).mean(axis=1)
        out["scores"][name] = {"pipeline": description, "accuracy": round(float(scores.mean()), 3), "sd_over_repeats": round(float(scores.std()), 3),
                               "above_chance_threshold": bool(scores.mean() > threshold + 1e-9)}
    gap = out["scores"]["pretrained"]["accuracy"] - out["scores"]["riemann"]["accuracy"]
    noise = 2 * max(out["scores"]["pretrained"]["sd_over_repeats"], out["scores"]["riemann"]["sd_over_repeats"], 0.01)
    out["verdict"] = ("the pretrained model does better" if gap > noise else "the classical decoder does better" if gap < -noise
                      else "no difference between the two beyond what repeating the analysis changes")
    if not card["commercial_use"]:
        out["notes"].append(f"The weights of {card['name']} are under {card['licence']}: research and other non-commercial use only.")
    out["notes"].append("A linear probe on a frozen model: the model was not trained on this person. Fine-tuning it on so few trials would overfit.")
    if fewest < 30:
        out["notes"].append(f"{fewest} trials in the smallest class: a difference of a few points between the two means nothing.")
    if len(args.files) == 1:
        out["notes"].append("One session: this says whether the classes differ in this recording, not how either would do on another day.")
    if used != seconds:
        out["notes"].append(f"The model read {used:g} s of each trial (whole seconds), the classical decoder {seconds:g} s.")
    save(out, "probe", args.out, "probe.json")


if __name__ == "__main__":
    main()
