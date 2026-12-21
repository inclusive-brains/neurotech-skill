# neurotech

A skill for AI coding agents (Claude Code and others that read `SKILL.md`): it lets an agent analyse recordings of a brain or a body, and build the experiments that produce them, by calling the open libraries of the field. It contains no analysis of its own. It knows which library answers which question, has scripts for the paths people take most, and holds the rules that keep a result honest.

## What it does

| You have | The agent can |
|---|---|
| An EEG file (EDF, BDF, BrainVision, EEGLAB, FIF, XDF, a CSV from a headband) | Say what is in it and what would make any result wrong; report quality, mains, spectrum and band power; clean it; compute evoked responses, connectivity, statistics |
| Trials of two or more conditions | Say whether they can be told apart, with the chance threshold for that number of trials, and whether a model carries over to another session |
| An ECG or a PPG | Find the beats, give heart rate and the HRV measures the duration supports |
| A question about decoders | Benchmark them on public datasets (MOABB), train a deep network or probe a pretrained model (braindecode, Meta's Universal Brain Model) |
| A question to test | Plan the number of trials, build a resting, oddball, motor imagery or n-back experiment, run it in a browser and record the markers with the signal on one clock |

It routes to MNE-Python, NeuroKit2, pyRiemann, scikit-learn, MOABB, braindecode, autoreject, mne-icalabel, pyprep, specparam, mne-connectivity, antropy, YASA, jsPsych, Lab Streaming Layer and others. [`neurotech/references/libraries.md`](neurotech/references/libraries.md) lists them with their licences, and marks the ones that are not permissive.

## Install

Copy the `neurotech` folder where your agent looks for skills. For Claude Code:

```bash
git clone https://github.com/inclusive-brains/neurotech-skill
cp -r neurotech-skill/neurotech ~/.claude/skills/          # for you, in every project
# or: cp -r neurotech-skill/neurotech your-project/.claude/skills/
```

The scripts need Python 3.10 or later. The agent installs what a task needs and says so first; `python neurotech/scripts/check_env.py` lists what is there and what is missing. To start: `pip install mne neurokit2 pyriemann scikit-learn matplotlib`.

## What it will not do

- **Diagnose.** Nothing here says whether someone has epilepsy, ADHD, a sleep disorder or an arrhythmia. It describes a recording and says who answers the medical question.
- **Send your data anywhere.** Recordings are processed where they are.
- **Analyse someone's signals behind their back**, or score the attention, emotion or stress of employees, pupils, candidates or customers.
- **Give a score without its chance level**, or a measure the recording is too short to support.

## How far to trust it

- The scripts are tested (`pytest tests`, 35 tests) on recordings made for the tests, on public EEG recordings, and on simulated heart signals.
- The recipes for EEG cleaning, spectra, connectivity, statistics, deep networks and body signals were each run once against the library versions listed in `references/libraries.md`. Those for sleep, fNIRS, eye tracking, intracranial recordings, fMRI, TRIBE v2 and most pretrained models are taken from each library's documentation and were not run.
- The experiment page was run in Chrome. Its timing is good to a screen frame: enough to see a P300 or decode motor imagery, not to report a latency in milliseconds. Full screen and the tone that ends eyes-closed blocks were not checked under automation.
- No headset was used: recording was tested against a simulated stream on Lab Streaming Layer.
- In trials on three analysis tasks, an agent with the skill and one without reached the same scientific conclusions. What the skill changed was the rigour of the report (libraries and versions named, measures the data cannot support left out) and the time taken where a script exists. Asked to build a motor imagery study, the agent with the skill assembled it from these scripts and two small files of its own; the one without wrote a program of some 1,600 lines.

## Develop

```bash
pip install mne neurokit2 pyriemann scikit-learn matplotlib pandas pylsl pytest
pytest tests
```

`neurotech/evals/` holds the trial cases (a prompt, input files, what a good answer contains).

## Licence

MIT for the skill: its text and its scripts. Each library it calls has its own licence, and some pretrained weights are for non-commercial use only: the skill says so when it uses one.
