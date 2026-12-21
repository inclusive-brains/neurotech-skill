# OBI1 NeuroAI

Design an experiment, record it, analyse the result. One skill for AI coding agents (Claude Code and others that read `SKILL.md`), built on the open libraries of the field.

- **Create experiments**: resting state, oddball (P300), motor imagery, n-back. The number of trials is computed, every trial is fixed in advance, and markers are recorded on the same clock as the EEG (jsPsych, Lab Streaming Layer).
- **Analyse almost any recording**: EEG, ECG, PPG, skin conductance, from EDF, BDF, BrainVision, EEGLAB, FIF, XDF or a CSV exported by a headband or a watch. Quality, spectra, cleaning, evoked responses, connectivity (MNE-Python, autoreject, ICLabel, specparam, NeuroKit2).
- **Test decoders**: cross-validated scores with their chance threshold, across sessions, on your data or on public datasets; deep networks and pretrained models (pyRiemann, MOABB, braindecode, Meta's Universal Brain Model).
- **See it all in one dashboard**, rebuilt after every analysis.
- **Stay honest**: no diagnosis, no data leaving your machine, no score without its chance level, no measure the recording is too short to support.

The skill contains no analysis of its own. It knows which library answers which question, has scripts for the paths people take most, and holds the rules that keep a result honest.

## What it does

| You have | The agent can |
|---|---|
| An EEG file (EDF, BDF, BrainVision, EEGLAB, FIF, XDF, a CSV from a headband) | Say what is in it and what would make any result wrong; report quality, mains, spectrum and band power; clean it and say what was removed; average the response to each event and test when two differ |
| Trials of two or more conditions | Say whether they can be told apart, with the chance threshold for that number of trials, and whether a model carries over to another session |
| An ECG or a PPG | Find the beats, give heart rate and the HRV measures the duration supports |
| A question about decoders | Benchmark them on public datasets (MOABB); probe a pretrained model (CBraMod, Meta's Universal Brain Model) next to the classical decoder, on the same trials |
| Several recordings of one person | Follow each measure from one recording to the next, on the dashboard |
| A question to test | Plan the number of trials, build a resting, oddball, motor imagery or n-back experiment, run it in a browser and record the markers with the signal on one clock |

It routes to MNE-Python, NeuroKit2, pyRiemann, scikit-learn, MOABB, braindecode, autoreject, mne-icalabel, pyprep, specparam, mne-connectivity, antropy, YASA, jsPsych, Lab Streaming Layer and others. [`obi1-neuroai/references/libraries.md`](obi1-neuroai/references/libraries.md) lists them with their licences, and marks the ones that are not permissive.

## The dashboard

Every script run with `--out results/<name>` rebuilds `results/dashboard.html`: one self-contained page, in light and dark, with a card per analysis (what the file contains, the EEG at a glance, decoding against its chance threshold, heart, benchmarks, experiment sessions), its warnings, a table behind every chart and the command that made it. Nothing is loaded from a network and the page holds results only: recordings stay where they are.

```bash
python obi1-neuroai/scripts/eeg_report.py recording.edf --out results/eeg
python obi1-neuroai/scripts/decode.py day1.fif day2.fif --classes left,right --out results/decoding
python obi1-neuroai/scripts/dashboard.py results --title "My study" --open
```

## Install

Copy the `obi1-neuroai` folder where your agent looks for skills. For Claude Code:

```bash
git clone https://github.com/inclusive-brains/obi1-neuroai
cp -r obi1-neuroai/obi1-neuroai ~/.claude/skills/         # for you, in every project
# or: cp -r obi1-neuroai/obi1-neuroai your-project/.claude/skills/
```

The scripts need Python 3.10 or later. The agent installs what a task needs and says so first; `python obi1-neuroai/scripts/check_env.py` lists what is there and what is missing. To start: `pip install mne neurokit2 pyriemann scikit-learn matplotlib`.

## What it will not do

- **Diagnose.** Nothing here says whether someone has epilepsy, ADHD, a sleep disorder or an arrhythmia. It describes a recording and says who answers the medical question.
- **Send your data anywhere.** Recordings are processed where they are.
- **Analyse someone's signals behind their back**, or score the attention, emotion or stress of employees, pupils, candidates or customers.
- **Give a score without its chance level**, or a measure the recording is too short to support.

## How far to trust it

- The scripts are tested (`pytest tests`, 49 tests) on recordings made for the tests. Each was also run on public EEG recordings: cleaning found a blink and a muscle component in a 64-channel recording, and the two pretrained models (CBraMod, Meta's Universal Brain Model, tiny) were probed next to the classical decoder on real motor imagery trials.
- The recipes for EEG cleaning, spectra, connectivity, statistics, deep networks and body signals were each run once against the library versions listed in `references/libraries.md`. Those for sleep, fNIRS, eye tracking, intracranial recordings, fMRI, TRIBE v2, Meta's NeuroAI suite and the other pretrained models are taken from each library's documentation and were not run.
- The experiment page was run in Chrome. Its timing is good to a screen frame: enough to see a P300 or decode motor imagery, not to report a latency in milliseconds. Full screen and the tone that ends eyes-closed blocks were not checked under automation.
- No headset was used: recording was tested against a simulated stream on Lab Streaming Layer.
- In trials on three analysis tasks, an agent with the skill and one without reached the same scientific conclusions. What the skill changed was the rigour of the report (libraries and versions named, measures the data cannot support left out) and the time taken where a script exists. Asked to build a motor imagery study, the agent with the skill assembled it from these scripts and two small files of its own; the one without wrote a program of some 1,600 lines.

## Develop

```bash
pip install -r requirements-dev.txt
pytest tests
```

`obi1-neuroai/evals/` holds the trial cases (a prompt, input files, what a good answer contains).

## Licence

MIT for the skill: its text and its scripts. Each library it calls has its own licence, and some pretrained weights are for non-commercial use only: the skill says so when it uses one.

The Inclusive Brains name and logo (`obi1-neuroai/assets/dashboard/logo.png`) are not covered by the MIT licence: replace that file to put your own on the dashboard.
