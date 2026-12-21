#!/usr/bin/env python3
"""Which libraries are installed here, and the line that installs the missing ones.

    python check_env.py [--for eeg|decoding|benchmark|deep|heart|sleep|all]

Prints JSON. Install only what the task at hand needs, in the person's own environment
(a virtual environment if they have none), and say what you install before doing it.
"""

import argparse
import importlib.metadata as metadata
import json
import platform

# pip name, why it is there; grouped by task
LIBRARIES = {
    "eeg": [("mne", "reading, filtering, epochs, spectra, reports: the base of everything EEG/MEG"),
            ("matplotlib", "figures"),
            ("pyprep", "bad channels: flat, noisy, unlike their neighbours (clean.py)"),
            ("mne-icalabel", "which ICA components are eyes, muscle, heart, line noise (clean.py)"),
            ("onnxruntime", "what mne-icalabel runs its labelling network on"),
            ("autoreject", "bad epochs and channels, thresholds learnt from the data"),
            ("specparam", "periodic peaks apart from the 1/f background of a spectrum"),
            ("mne-connectivity", "coherence, phase locking between channels"),
            ("pyxdf", "XDF files from LabRecorder"),
            ("mne-bids", "BIDS datasets")],
    "decoding": [("scikit-learn", "cross-validation, classifiers"),
                 ("pyriemann", "covariance and Riemannian decoders: the strong baseline for BCI")],
    "benchmark": [("moabb", "public BCI datasets and fair evaluations")],
    "deep": [("braindecode", "deep networks and pretrained EEG models, scikit-learn style"),
             ("torch", "what braindecode runs on")],
    "foundation": [("universal-brain", "Meta's Universal Brain Model, embeddings of EEG; Python 3.12 or later")],
    "neuroai": [("neuralfetch", "Meta's NeuroAI suite: curated public datasets; Python 3.12 or later"),
                ("neuralset", "recordings and their stimuli as tensors"),
                ("neuraltrain", "models, objectives and pretraining for brain data"),
                ("neuralbench", "one benchmark across tasks and modalities")],
    "heart": [("neurokit2", "ECG, PPG, EDA, respiration, EMG: cleaning, beats, HRV")],
    "sleep": [("yasa", "sleep staging, spindles, slow waves")],
    "experiment": [("pylsl", "Lab Streaming Layer: markers and signals on one clock"),
                   ("pyxdf", "reading what LabRecorder recorded")],
    "statistics": [("pingouin", "effect sizes, repeated measures, corrections")],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--for", dest="task", default="all", choices=[*LIBRARIES, "all"])
    args = parser.parse_args()
    groups = LIBRARIES if args.task == "all" else {args.task: LIBRARIES[args.task]}
    out = {"python": platform.python_version(), "installed": {}, "missing": {}}
    for group, libraries in groups.items():
        for name, why in libraries:
            try:
                out["installed"][name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                out["missing"][name] = {"for": group, "why": why}
    if out["missing"]:
        out["install"] = "pip install " + " ".join(out["missing"])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
