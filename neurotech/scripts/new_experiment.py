#!/usr/bin/env python3
"""Create an experiment that is ready to run: the full list of trials, the page that plays it, and how to record it.

    python new_experiment.py resting        --out DIR [--blocks 4 --block-seconds 60]
    python new_experiment.py oddball        --out DIR [--trials 300 --target-share 0.2]
    python new_experiment.py motor-imagery  --out DIR [--trials-per-class 40 --runs 4]
    python new_experiment.py nback          --out DIR [--levels 1,2 --blocks-per-level 2 --trials-per-block 40]

Every trial is decided here, from --seed, and written to DIR/design.json: the order a person
saw can be regenerated, and nothing is drawn at random in the browser. The page (jsPsych,
MIT) is copied next to it. Run it with run_experiment.py, which records the markers.

Prints a JSON summary: what the person will go through, how long it takes, and what the
design can and cannot show.
"""

import argparse
import itertools
import json
import random
import shutil
import sys
import urllib.request
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "experiment"
JSPSYCH = {  # pinned: an experiment must run the same next year
    "jspsych.js": "https://unpkg.com/jspsych@8.5.0/dist/index.browser.min.js",
    "jspsych.css": "https://unpkg.com/jspsych@8.5.0/css/jspsych.css",
    "plugin-html-keyboard-response.js": "https://unpkg.com/@jspsych/plugin-html-keyboard-response@2.2.0/dist/index.browser.min.js",
    "plugin-html-button-response.js": "https://unpkg.com/@jspsych/plugin-html-button-response@2.1.0/dist/index.browser.min.js",
    "plugin-fullscreen.js": "https://unpkg.com/@jspsych/plugin-fullscreen@2.1.0/dist/index.browser.min.js",
}
BIG = "font-size:120px;line-height:1"
CROSS = f'<div style="{BIG}">+</div>'


def step(kind, html, ms, marker=None, keys=None, **data):
    """One screen: what is shown, for how long, the marker sent when it appears, the keys that answer it."""
    return {"kind": kind, "html": html, "ms": int(ms), "marker": marker, "keys": keys or [], **data}


def message(html, button="Continue"):
    return {"kind": "message", "html": html, "button": button}


def resting(args, rng):
    """Eyes open and eyes closed, alternating: the reference recording of any EEG study."""
    steps, order = [], ["eyes_open", "eyes_closed"]
    if args.start == "closed":
        order.reverse()
    for block in range(args.blocks):
        state = order[block % 2]
        if state == "eyes_open":
            steps.append(message("<p>Next: <b>eyes open</b>.</p><p>Look at the cross, relax, blink as little as is comfortable.</p>", "Start"))
            steps.append(step("rest", CROSS, args.block_seconds * 1000, "eyes_open", block=block + 1))
        else:
            steps.append(message("<p>Next: <b>eyes closed</b>.</p><p>Close your eyes after pressing the button. A tone tells you when to open them.</p>", "Start"))
            steps.append(step("rest", "<p>Close your eyes</p>", args.block_seconds * 1000, "eyes_closed", block=block + 1, tone_at_end=True))
        steps.append(step("pause", "", 500, "block_end"))
    return steps, {
        "markers": {state: sum(s.get("marker") == state for s in steps) for state in ("eyes_open", "eyes_closed")},
        "can_show": "Alpha power rising when the eyes close (the simplest check that a headset records brain signal), band powers at rest.",
        "cannot_show": "Anything about attention, stress or a condition: rest is a reference, compared within the person.",
        "notes": [f"{args.block_seconds} s blocks: under 60 s, band powers are rough estimates."] if args.block_seconds < 60 else [],
    }


def oddball(args, rng):
    """Rare targets among frequent standards: the P300."""
    n_targets = round(args.trials * args.target_share)
    # Targets are separated by two standards at least: a P300 needs the standards before it, and
    # two targets in a row give a smaller one
    gaps = [2] * n_targets
    spare = args.trials - n_targets - 2 * n_targets
    if spare < 0:
        sys.exit(f"--target-share {args.target_share} leaves no room for two standards between targets: use 0.3 or less")
    for _ in range(spare):
        gaps[rng.randrange(n_targets)] += 1
    kinds = []
    for gap in gaps:
        kinds += ["standard"] * gap + ["target"]
    kinds = kinds[:args.trials]
    look = {"standard": '<div style="width:160px;height:160px;border-radius:50%;background:#3b6fd4;margin:auto"></div>',
            "target": '<div style="width:160px;height:160px;background:#e0a526;margin:auto"></div>'}
    steps = [message("<p>Blue circles will appear, and now and then a <b>yellow square</b>.</p>"
                     f"<p>{'Press the space bar each time you see the yellow square.' if args.respond else 'Count the yellow squares silently. Do not move.'}</p>"
                     "<p>Keep your eyes on the centre and try not to blink while a shape is on.</p>", "Start")]
    for index, kind in enumerate(kinds):
        if index and index % args.break_every == 0:
            steps.append(message(f"<p>Break. {index} of {len(kinds)} done.</p><p>Move, blink, then continue when ready.</p>"))
        steps.append(step("stimulus", look[kind], args.stimulus_ms, kind, [" "] if args.respond else [], trial=index + 1,
                          correct_key=" " if (kind == "target" and args.respond) else None))
        steps.append(step("gap", CROSS.replace("120px", "60px"), rng.randint(args.gap_min_ms, args.gap_max_ms), None,
                          [" "] if args.respond else [], answers="previous"))
    counted = sum(k == "target" for k in kinds)
    notes = []
    if counted < 30:
        notes.append(f"{counted} targets: an average of fewer than about 30 clean trials is mostly noise. Raise --trials.")
    notes.append("The marker leads the picture by up to a screen frame (17 ms at 60 Hz) plus the display's own delay: fine for seeing a P300, "
                 "not for reporting its latency. Measure the delay with a photodiode for that.")
    return steps, {"markers": {"standard": len(kinds) - counted, "target": counted},
                   "can_show": "A larger positive wave around 300 to 500 ms after targets than after standards, at central and parietal sites.",
                   "cannot_show": "Its exact latency without a measured display delay; anything from frontal dry electrodes alone.",
                   "analysis": "eeg_report.py FILE --events standard,target --tmin -0.2 --tmax 0.8, then decode.py --classes standard,target --band 1,20 --tmin 0 --tmax 0.8",
                   "notes": notes}


def motor_imagery(args, rng):
    """A cue to the left or to the right, then several seconds of imagining that hand moving."""
    per_run = 2 * args.trials_per_class // args.runs
    if per_run % 2 or per_run * args.runs != 2 * args.trials_per_class:
        sys.exit("--trials-per-class times two must divide evenly into --runs, with as many left as right in each run")
    arrow = {"left": f'<div style="{BIG}">&larr;</div>', "right": f'<div style="{BIG}">&rarr;</div>'}
    doing = ("really open and close that hand, gently" if args.movement
             else "imagine opening and closing that hand, without moving it")
    steps = [message("<p>An arrow will point <b>left</b> or <b>right</b>.</p>"
                     f"<p>From the arrow until the cross disappears, {doing}.</p>"
                     "<p>Keep your eyes on the centre: do not look towards the side of the arrow. Stay still, jaw relaxed.</p>", "Start")]
    counts = {"left": 0, "right": 0}
    for run in range(args.runs):
        if run:
            steps.append(message(f"<p>Break. Run {run} of {args.runs} done.</p><p>Move, blink, then continue when ready.</p>"))
        sides = ["left", "right"] * (per_run // 2)
        while True:   # shuffled, but never the same side more than --max-repeat times in a row: long runs can be anticipated
            rng.shuffle(sides)
            longest = max(len(list(group)) for _, group in itertools.groupby(sides))
            if longest <= args.max_repeat:
                break
        for side in sides:
            counts[side] += 1
            steps.append(step("ready", CROSS, args.ready_ms, None))
            steps.append(step("cue", arrow[side], args.cue_ms, side, run=run + 1))
            steps.append(step("imagine", CROSS, args.imagine_ms, None))
            steps.append(step("rest", "", rng.randint(args.rest_min_ms, args.rest_max_ms), "rest"))
    notes = ["The arrow is at the centre and the window to analyse starts 0.5 s after it, so that what is decoded is not the eyes moving to a cue."]
    if args.movement:
        notes.append("Real movement: a control, not the experiment. If moving the hands cannot be decoded with this headset, "
                     "a negative result for imagery says more about the setup than about imagery.")
    if args.trials_per_class < 40:
        notes.append(f"{args.trials_per_class} trials per class: with so few, only a strong effect clears the chance threshold (plan_trials.py).")
    notes.append("One session says whether the classes differ that day. Record a second one on another day to know whether a model carries over.")
    return steps, {"markers": counts,
                   "can_show": "Whether left and right imagery can be told apart from the 8 to 30 Hz rhythms over central sites.",
                   "cannot_show": "That it is imagery and not small movements, without an EMG; that a model will work on another day, from one session.",
                   "analysis": f"decode.py FILE --classes left,right --picks central --tmin 0.5 --tmax {min(0.5 + args.imagine_ms / 1000, 4.0):.1f}",
                   "notes": notes}


def nback(args, rng):
    """Letters one by one; press when the letter is the one shown n letters before. Working memory load rises with n."""
    letters = "BCDFGHJKLMNPQRSTVWXZ"
    levels = [int(v) for v in str(args.levels).split(",")]
    order = levels * args.blocks_per_level
    rng.shuffle(order)
    steps, counts = [], {}
    for block, n in enumerate(order):
        steps.append(message(f"<p><b>{n}-back</b>.</p><p>Press the space bar when the letter is the same as the one shown "
                             f"{'just before' if n == 1 else f'{n} letters before'}.</p><p>Otherwise do nothing.</p>", "Start"))
        steps.append(step("load", CROSS, 2000, f"block_{n}back", block=block + 1))
        sequence = []
        for position in range(args.trials_per_block):
            is_target = position >= n and rng.random() < args.target_share
            if is_target:
                letter = sequence[position - n]
            else:
                letter = rng.choice([c for c in letters if position < n or c != sequence[position - n]])
            sequence.append(letter)
            kind = "target" if is_target else "nontarget"
            counts[f"{n}back_{kind}"] = counts.get(f"{n}back_{kind}", 0) + 1
            steps.append(step("stimulus", f'<div style="{BIG}">{letter}</div>', args.stimulus_ms, f"{n}back_{kind}", [" "],
                              correct_key=" " if is_target else None, level=n))
            steps.append(step("gap", "", args.gap_ms, None, [" "], answers="previous"))
        steps.append(step("pause", "", 500, "block_end"))
    return steps, {"markers": counts,
                   "can_show": "Accuracy and reaction time falling as n rises; frontal theta and parietal alpha differing between levels, compared within the person.",
                   "cannot_show": "A level of intelligence or a diagnosis. Differences between people at one level mostly reflect practice and strategy.",
                   "analysis": "behaviour.csv gives accuracy and reaction time per level. For the EEG, compare band powers between the blocks of each level "
                               "(each block runs from its block_Nback marker to the next block_end).",
                   "notes": ["Give a practice block first and discard it: the first block measures learning the task."]}


PARADIGMS = {"resting": resting, "oddball": oddball, "motor-imagery": motor_imagery, "nback": nback}


def fetch_engine(folder, offline):
    """jsPsych next to the page, so that the experiment runs without a network and never changes. Returns what was done."""
    vendor = folder / "vendor"
    vendor.mkdir(exist_ok=True)
    if offline:
        return "cdn"
    try:
        for name, url in JSPSYCH.items():
            if not (vendor / name).exists():
                with urllib.request.urlopen(url, timeout=20) as response:
                    (vendor / name).write_bytes(response.read())
        return "local"
    except OSError:
        for path in vendor.iterdir():
            path.unlink()
        return "cdn"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paradigm", choices=list(PARADIGMS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=1, help="the order of trials comes from it: one seed per participant")
    parser.add_argument("--title")
    parser.add_argument("--no-download", action="store_true", help="load jsPsych from its CDN when the page opens, not into the folder now")
    group = parser.add_argument_group("resting")
    group.add_argument("--blocks", type=int, default=4)
    group.add_argument("--block-seconds", type=int, default=60)
    group.add_argument("--start", choices=["open", "closed"], default="open")
    group = parser.add_argument_group("oddball")
    group.add_argument("--trials", type=int, default=300)
    group.add_argument("--target-share", type=float, default=0.2)
    group.add_argument("--no-response", dest="respond", action="store_false", help="count the targets silently: no key press")
    group.add_argument("--break-every", type=int, default=100)
    group.add_argument("--gap-min-ms", type=int, default=700)
    group.add_argument("--gap-max-ms", type=int, default=1100)
    group = parser.add_argument_group("motor-imagery")
    group.add_argument("--trials-per-class", type=int, default=40)
    group.add_argument("--runs", type=int, default=4)
    group.add_argument("--max-repeat", type=int, default=3, help="longest run of the same side")
    group.add_argument("--movement", action="store_true", help="a control: the hand really moves")
    group.add_argument("--ready-ms", type=int, default=2000)
    group.add_argument("--cue-ms", type=int, default=1250)
    group.add_argument("--imagine-ms", type=int, default=2750)
    group.add_argument("--rest-min-ms", type=int, default=1500)
    group.add_argument("--rest-max-ms", type=int, default=2500)
    group = parser.add_argument_group("nback")
    group.add_argument("--levels", default="1,2")
    group.add_argument("--blocks-per-level", type=int, default=2)
    group.add_argument("--trials-per-block", type=int, default=40)
    group = parser.add_argument_group("oddball and nback")
    group.add_argument("--stimulus-ms", type=int, default=None)
    group.add_argument("--gap-ms", type=int, default=1500, help="nback: blank after each letter")
    args = parser.parse_args()
    if args.stimulus_ms is None:
        args.stimulus_ms = 200 if args.paradigm == "oddball" else 500

    rng = random.Random(args.seed)
    steps, about = PARADIGMS[args.paradigm](args, rng)
    seconds = sum(s.get("ms", 0) for s in steps) / 1000
    design = {"paradigm": args.paradigm, "title": args.title or args.paradigm.replace("-", " ").capitalize(), "seed": args.seed,
              "settings": {k: v for k, v in vars(args).items() if k not in ("out", "paradigm")}, "steps": steps}
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "design.json").write_text(json.dumps(design, indent=1))
    for name in ("index.html", "runner.js"):
        shutil.copy(ASSETS / name, folder / name)
    engine = fetch_engine(folder, args.no_download)
    summary = {"experiment": str(folder), "paradigm": args.paradigm, "seed": args.seed,
               "screens": len(steps), "duration_min_without_breaks": round(seconds / 60, 1), **about,
               "engine": "jsPsych 8.5.0 (MIT), " + ("copied into vendor/: runs without a network" if engine == "local"
                                                      else "loaded from unpkg.com when the page opens: needs a network then"),
               "run": f"python run_experiment.py {folder} --participant P01   (add --record to record an EEG stream on Lab Streaming Layer)"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
