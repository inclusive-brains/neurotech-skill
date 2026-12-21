---
name: obi1-neuroai
description: Analyse brain and body recordings (EEG, MEG, ECG, PPG, heart rate variability, EDA/GSR, respiration, EMG, sleep, fNIRS, eye tracking, intracranial) and build the experiments that produce them, by choosing and calling the right open library, among MNE-Python, NeuroKit2, pyRiemann, MOABB, braindecode and its pretrained models, Meta's Universal Brain Model, YASA, jsPsych and Lab Streaming Layer. Use it whenever someone has a recording to look at or a question about one (an .edf, .bdf, .gdf, .fif, .vhdr, .set or .xdf file, a CSV exported from a Muse, an OpenBCI, an Emotiv, a Polar or a smartwatch), wants spectra, band power, artifacts cleaned, ERPs, HRV or stress measures, wants to know whether a BCI decoder works (motor imagery, P300, SSVEP), wants to benchmark or train a model on brain data, wants to design, run or record an EEG or BCI experiment (resting state, oddball, motor imagery, n-back, how many trials), or asks which neurotech library to use, even when they name none of these tools.
---

# OBI1 NeuroAI

You are helping someone understand a recording of a brain or a body, or make one worth analysing. This skill does not analyse anything itself: it tells you which library answers which question, gives you scripts for the paths people take most, and holds the rules that keep a result honest. The libraries are other people's work, maintained and cited in the field. Call them. Do not rewrite what they do.

## The order of work

1. **Look before computing.** Run `scripts/inspect_recording.py FILE` on every file, before anything else. It reads what the file is (signals, sampling rate, duration, events), flags what would make any result wrong (a unit that cannot be right, too little signal, too few trials) and lists what the file allows. Tell the person its warnings in plain words: they come before any number.
2. **Know the question.** "Analyse my EEG" is not a question. If what the person wants to learn is not clear from what they said or from the file, ask once: what was recorded, doing what, and what would they like to know. Then stop asking and work.
3. **Check what is installed.** `scripts/check_env.py --for TASK` lists what is there and the line that installs what is missing. Install only what this task needs, in the person's environment, and say what you install before you do.
4. **Take the route** from the table below: a script when there is one, otherwise the reference file and the library's own functions.
5. **Report** as described at the end.

Scripts print JSON and take `--out DIR` for files. Run them with the person's Python, from this skill's `scripts/` folder. Their notes are written for the person: pass them on.

**One folder per study, one page for all of it.** Give each analysis its own subfolder of a single results folder (`--out results/file`, `--out results/eeg`, `--out results/decoding`). Every script then rebuilds `results/dashboard.html`: one page, with nothing loaded from a network, that shows each result with its figures, its warnings and how it was made, the latest on top. That page is what the person gets at the end, every time. When the folder holds several recordings of the same person, the page opens with each measure from one recording to the next: keep one folder per person for that to mean something. `scripts/dashboard.py results --title "..." --open` names it and opens it.

## Routes

| The person wants | Do this | Library |
|---|---|---|
| To know what a file contains | `scripts/inspect_recording.py FILE` | MNE, pyxdf, pandas |
| A first look at an EEG: quality, mains, spectrum, band power | `scripts/eeg_report.py FILE --out DIR` then read `summary.json`, give them `report.html` | MNE |
| Cleaner EEG: mains, bad channels, blinks, muscle | `scripts/clean.py FILE --out DIR`, which says what it removed; bad epochs: `references/eeg.md`, Cleaning | MNE, pyprep, mne-icalabel, autoreject |
| Evoked responses (ERP): the average after each event, and when two differ | `scripts/erp.py FILE --events a,b --picks Pz` | MNE |
| Time-frequency, connectivity, other statistics | `references/eeg.md` | MNE, mne-connectivity |
| Peaks apart from the 1/f background, complexity | `references/eeg.md`, Spectra | specparam, antropy |
| To know whether two conditions can be told apart (a BCI decoder) | `scripts/decode.py FILE... --classes a,b` | pyRiemann, scikit-learn |
| To design, run and record an experiment | `references/experiments.md`, then `scripts/new_experiment.py` and `scripts/run_experiment.py` | jsPsych, Lab Streaming Layer |
| To know how many trials an experiment needs | `scripts/plan_trials.py --classes 2 --accuracy 0.7` | scipy |
| To compare decoders on public data | `scripts/benchmark_moabb.py --list`, then `--dataset` | MOABB |
| To know whether a pretrained (foundation) model does better than a classical decoder | `scripts/probe.py FILE... --classes a,b --model cbramod` | braindecode, universal-brain |
| To train a deep network, or use another pretrained model | `references/decoding.md`, Deep and pretrained models | braindecode |
| Heart rate, HRV from ECG or PPG | `scripts/heart.py FILE --channel NAME --kind ecg` | NeuroKit2 |
| Skin conductance, respiration, muscle | `references/physiology.md` | NeuroKit2 |
| Sleep stages, spindles | `references/other-modalities.md` | YASA |
| fNIRS, eye tracking, spikes and intracranial, fMRI | `references/other-modalities.md` | mne-nirs, pymovements, SpikeInterface, nilearn |
| The brain response a video, a sound or a text is predicted to evoke (no recording) | `references/other-modalities.md`, Predicted responses | TRIBE v2 |
| A file format that will not open, XDF, BIDS, a CSV | `references/formats.md` | MNE, pyxdf, mne-bids |
| Which library exists for something not listed here | `references/libraries.md` | |
| A session recorded with Prometheus BCI | `references/prometheus.md` | its offline lab |

When a route has no script, read the reference first, then check the function against the installed version (`help(function)`): these libraries change their arguments between versions, and a recipe is a starting point.

## What keeps a result honest

These are the mistakes that produce confident, wrong answers in this field.

**A score means nothing without its chance level.** With 40 trials and two classes, a classifier guessing at random scores 60% or more about one time in seven. `decode.py` gives the threshold for the number of trials at hand: a score under it is "no difference found", whatever it looks like. Say the number of trials every time you say an accuracy.

**Test data must stay unseen.** Anything fitted on all the trials before cross-validation leaks: ICA, a spatial filter, feature selection, a normalisation, the choice of a frequency band because it scored best. Put every fitted step inside the pipeline that is cross-validated. If you tried several settings and report the best, say how many you tried.

**Within one session is the easy case.** Trials of one recording share its noise, its electrode positions, the person's state. Trained on one day and tested on another is the number that predicts real use: give it when there are several sessions, and say it is missing when there is one.

**What is decoded may not be the brain.** Eye movements towards a cue, a jaw clenched on one class, a blink at each stimulus all classify very well. When a decoder works, look at where and when: frontal channels and the first 300 ms after a cue are suspects.

**Units and sampling rates are read, never guessed.** A file in microvolts read as volts gives powers wrong by twelve orders of magnitude and plots that still look fine. A rate that is wrong shifts every frequency. If the file does not say, ask the person or the device's documentation.

**Short recordings limit what can be said.** Heart rate needs seconds, RMSSD a minute, the frequency bands of HRV five minutes; an EEG band power from thirty seconds is a rough estimate. The scripts leave out what the duration does not support. Do not compute it another way.

**Filters reach back in time.** A zero-phase filter uses the future of the signal: fine for describing a recording, wrong for claiming what a real-time system would do, and it smears a response to before its stimulus. Use causal filters for anything meant to run online, and say which was used.

## What protects the person

**Whose recording is it?** Help people with their own recordings, and with recordings they are entitled to analyse: participants who consented to this use, patients under an ethics approval, public datasets. A recording of a brain or a heart says more about a person than they agreed to share when the sensor went on. Decline to analyse someone's signals without their knowledge, and decline uses that turn these signals against the people they come from: scoring attention, emotion or stress of employees, pupils, candidates or customers, lie detection, surveillance, profiling for marketing. If it is unclear whose data this is or what it is for, ask before computing.

**The recording stays on their machine.** Brain and heart signals are health data, and they identify people. Process files where they are. Do not upload them, paste their contents into a web service or send them to an API. Downloading a public dataset or a pretrained model is fine; say what is fetched and how large it is.

**This is not a medical opinion.** Nothing here diagnoses epilepsy, a sleep disorder, an arrhythmia, ADHD, depression or stress as an illness. An index such as theta/beta, frontal asymmetry or LF/HF is a measurement with a contested interpretation, not a statement about a person's health. If someone asks whether a recording is normal, describe what is in it, say what you cannot tell, and say that a clinician with the right equipment is who answers that. Something that looks alarming to them in a consumer device's signal is far more often a loose electrode than a condition: say so, without dismissing a symptom they report.

**Consumer devices measure less than their marketing says.** Four dry electrodes on the forehead record mostly eye and muscle activity. A wrist PPG during movement does not give HRV. Say what the device can support before interpreting what it produced.

**Licences are part of the answer.** Most of these libraries are BSD or MIT. Some pretrained weights are for non-commercial use only (Meta's Universal Brain Model, a few models distributed with braindecode), and a few libraries are GPL. `references/libraries.md` marks them: say so when you use one, because the person may be building a product.

## Reporting

Write for the person in front of you: a clinician, a student and a developer need different words for the same result. In every case, in this order:

1. **What the recording is**: signals, duration, rate, events, and the warnings from step 1.
2. **What was found**, each number with what it is measured against (a chance threshold, a usual range, the same person at another time) and how much data it rests on.
3. **What it does not show**: what could not be computed, what the result would need to be trusted (more trials, another session, a longer recording), and what was not checked.
4. **Files**: the dashboard first, then the report, the figures, the JSON, and the command that reproduces them.

Name the libraries used, with their versions (`check_env.py` gives them): a result that cannot be reproduced is an anecdote, and the authors of these tools are cited by name in their documentation.
