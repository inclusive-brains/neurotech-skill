#!/usr/bin/env python3
"""Score decoders on a public BCI dataset, the way the field compares them (MOABB).

    python benchmark_moabb.py --list [--paradigm left-right]
    python benchmark_moabb.py --dataset BNCI2014_001 --paradigm left-right --subjects 1 2 3
                              [--evaluation within-session|cross-session|cross-subject] [--pipelines riemann,csp] [--out DIR]

The first use of a dataset downloads it (tens of MB to several GB, into MNE's data folder):
tell the person which dataset and how many subjects before running. Prints JSON.
"""

import argparse
import json
from pathlib import Path

from _signals import chance_threshold, need, save

PARADIGMS = {"left-right": "LeftRightImagery", "motor-imagery": "MotorImagery", "p300": "P300", "ssvep": "SSVEP"}
EVALUATIONS = {"within-session": "WithinSessionEvaluation", "cross-session": "CrossSessionEvaluation",
               "cross-subject": "CrossSubjectEvaluation"}


def pipelines(names, paradigm):
    from pyriemann.estimation import Covariances, XdawnCovariances
    from pyriemann.classification import MDM
    from pyriemann.spatialfilters import CSP
    from pyriemann.tangentspace import TangentSpace
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    covariances = (lambda: XdawnCovariances(nfilter=4, estimator="oas")) if paradigm == "p300" else (lambda: Covariances("oas"))
    known = {
        "riemann": lambda: make_pipeline(covariances(), TangentSpace(), LogisticRegression(max_iter=1000)),
        "mdm": lambda: make_pipeline(covariances(), MDM()),
        "csp": lambda: make_pipeline(Covariances("oas"), CSP(nfilter=6), LinearDiscriminantAnalysis()),
    }
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f"unknown pipeline {unknown}; known: {sorted(known)}")
    return {n: known[n]() for n in names}


def compatible(paradigm):
    import moabb.paradigms
    return getattr(moabb.paradigms, PARADIGMS[paradigm])().datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--list", action="store_true", help="datasets of a paradigm, with their number of subjects; downloads nothing")
    parser.add_argument("--paradigm", default="left-right", choices=list(PARADIGMS))
    parser.add_argument("--dataset")
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--evaluation", default="within-session", choices=list(EVALUATIONS))
    parser.add_argument("--pipelines", default="riemann,csp")
    parser.add_argument("--out")
    args = parser.parse_args()
    moabb = need("moabb")
    need("pyriemann")
    import warnings
    warnings.filterwarnings("ignore")
    moabb.set_log_level("error")
    import moabb.evaluations
    import moabb.paradigms

    datasets = {type(d).__name__: d for d in compatible(args.paradigm)}
    if args.list:
        print(json.dumps({"paradigm": args.paradigm, "datasets": [
            {"name": name, "subjects": len(d.subject_list), "sessions_per_subject": getattr(d, "n_sessions", None)}
            for name, d in sorted(datasets.items())]}, indent=2))
        return
    if args.dataset not in datasets:
        raise SystemExit(f"{args.dataset!r} is not a {args.paradigm} dataset; run with --list")
    dataset = datasets[args.dataset]
    subjects = args.subjects or dataset.subject_list[:3]
    if args.evaluation == "cross-subject" and len(subjects) < 3:
        raise SystemExit("cross-subject needs three subjects at least")
    dataset.subject_list = subjects
    paradigm = getattr(moabb.paradigms, PARADIGMS[args.paradigm])()
    evaluation = getattr(moabb.evaluations, EVALUATIONS[args.evaluation])(
        paradigm=paradigm, datasets=[dataset], overwrite=True, hdf5_path=args.out, suffix="neurotech-skill",
        random_state=0)   # the same splits every time: a benchmark that changes when it is run again compares nothing
    import contextlib
    import sys
    with contextlib.redirect_stdout(sys.stderr):   # MOABB and its downloader print as they go: only the result goes to stdout
        results = evaluation.process(pipelines(args.pipelines.split(","), args.paradigm))
    metric = "accuracy" if results["score"].notna().all() and paradigm.scoring == "accuracy" else paradigm.scoring
    table = results.groupby("pipeline")["score"].agg(["mean", "std", "count"])
    per_subject = results.groupby(["pipeline", "subject"])["score"].mean().unstack(0)
    out = {"dataset": args.dataset, "paradigm": args.paradigm, "evaluation": args.evaluation, "subjects": [int(s) for s in subjects],
           "metric": str(metric),
           "scores": {name: {"mean": round(float(row["mean"]), 3), "sd_across_subjects_and_sessions": round(float(row["std"]), 3),
                             "evaluations": int(row["count"])} for name, row in table.iterrows()},
           "per_subject": {str(subject): {name: round(float(value), 3) for name, value in row.items()} for subject, row in per_subject.iterrows()},
           "trials_per_evaluation_median": int(results["samples"].median()), "notes": []}
    if metric == "accuracy":
        classes = len(paradigm.used_events(dataset))
        out["chance"] = round(1.0 / classes, 3)
        out["chance_threshold_p05_per_evaluation"] = round(chance_threshold(out["trials_per_evaluation_median"], classes), 3)
    else:
        out["notes"].append(f"The metric is {metric} (chance 0.5): MOABB uses it when classes are two or unbalanced.")
    if len(subjects) < 5:
        out["notes"].append(f"{len(subjects)} subjects: a difference between pipelines here is an anecdote. Published comparisons use every subject and a paired test.")
    if args.evaluation == "within-session":
        out["notes"].append("Within-session scores are the most favourable ones: cross-session is what a user meets on another day.")
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        results.to_csv(Path(args.out) / "benchmark_results.csv", index=False)
    save(out, "benchmark", args.out, "benchmark.json")


if __name__ == "__main__":
    main()
