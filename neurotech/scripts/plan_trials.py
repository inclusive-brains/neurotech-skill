#!/usr/bin/env python3
"""How many trials does a decoding experiment need? Exact, from the binomial distribution.

    python plan_trials.py --classes 2 --accuracy 0.70            # trials needed to show 70% is not chance
    python plan_trials.py --classes 2 --trials 80                 # what 80 trials can and cannot show

A decoder is "above chance" when it gets more trials right than guessing would 95 times in
100. With few trials that bar is high, and a decoder that truly works can still miss it:
the power is the chance that it clears the bar. Counts are trials scored on data the
decoder has not seen (all of them, under cross-validation). Prints JSON.
"""

import argparse
import json

from scipy.stats import binom


def bar(trials, classes, alpha):
    """Fewest correct answers that guessing reaches less than `alpha` of the time."""
    return int(binom.isf(alpha, trials, 1.0 / classes)) + 1


def power(trials, classes, accuracy, alpha):
    return float(binom.sf(bar(trials, classes, alpha) - 1, trials, accuracy))


def needed(classes, accuracy, alpha, wanted):
    """Smallest number of trials, a multiple of the classes, from which a decoder this accurate clears the bar
    `wanted` of the time. The power wobbles from one count to the next: it must hold for the ten counts that follow."""
    if accuracy <= 1.0 / classes:
        return None
    for trials in range(classes * 2, 20001, classes):
        if all(power(trials + k * classes, classes, accuracy, alpha) >= wanted for k in range(10)):
            return trials
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--classes", type=int, default=2)
    parser.add_argument("--accuracy", type=float, help="the accuracy you expect the decoder to have")
    parser.add_argument("--trials", type=int, help="the number of trials you have or plan, all classes together")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.8)
    args = parser.parse_args()
    chance = 1.0 / args.classes
    out = {"classes": args.classes, "chance": round(chance, 3), "alpha": args.alpha, "notes": []}
    if args.trials:
        correct = bar(args.trials, args.classes, args.alpha)
        out["with_trials"] = {"trials": args.trials, "correct_needed": correct, "accuracy_needed": round(correct / args.trials, 3),
                              "power_if_true_accuracy_is": {f"{a:.2f}": round(power(args.trials, args.classes, a, args.alpha), 2)
                                                           for a in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9) if a > chance}}
        if args.trials < 20 * args.classes:
            out["notes"].append("Under 20 trials per class, cross-validation itself is unstable: scores move by 10 points from one split to the next.")
    accuracies = [args.accuracy] if args.accuracy else [a for a in (0.6, 0.65, 0.7, 0.75, 0.8, 0.9) if a > chance]
    out["trials_needed"] = {}
    for accuracy in accuracies:
        total = needed(args.classes, accuracy, args.alpha, args.power)
        out["trials_needed"][f"{accuracy:.2f}"] = None if total is None else {"total": total, "per_class": total // args.classes}
    out["notes"] += [
        f"Trials needed are for a {args.power:.0%} chance of clearing the bar when the decoder truly has that accuracy.",
        "These are trials that survive: plan a fifth more for the ones lost to movement and blinks.",
        "This says whether a decoder beats guessing, not whether it is usable. Controlling a BCI usually takes 70% on two classes.",
    ]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
