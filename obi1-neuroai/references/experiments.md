# Building and running an experiment

The skill can take someone from a question to a recording that the other routes analyse. Four paradigms are ready; anything else is built on the same pieces.

## Contents
- Before anything is built
- The three commands
- The paradigms
- What gets recorded, and how well timed
- Getting the headset's signal
- Controls worth their few minutes
- When to use PsychoPy
- A paradigm that is not in the list
- What goes wrong

## Before anything is built

An experiment is an argument: if the recording shows X, the person will conclude Y. Get that sentence from them first. Then:

- **Who is recorded, and did they agree?** For themselves: nothing more. For anyone else, they need that person's informed consent, and in a university or a hospital an ethics approval. Ask; do not assume. Children, patients and employees are never recorded on a manager's or a teacher's say-so.
- **How many trials?** `python scripts/plan_trials.py --classes 2 --accuracy 0.7` says how many a decoder needs to be told from guessing; `--trials 80` says what a planned number can show. For averaged responses, a small component needs dozens of clean trials per condition, and a fifth are usually lost to blinks and movement.
- **What will it be compared with?** A condition against another in the same session, or the same person on another day. One recording with nothing to compare it to answers no question.
- **What will be thrown away?** Decide the rejection rule (movement, blinks, a noisy channel) before looking at the results, and write it down. Decide the analysis too: `new_experiment.py` prints the command that goes with each paradigm.
- **Try the analysis on someone else's data first.** `scripts/benchmark_moabb.py` runs the same decoders on public recordings of the same paradigm: it shows what a good recording gives, and that the planned analysis works, before a minute is recorded.
- **Rehearse.** `run_experiment.py DIR --participant test --fast 10` plays it ten times faster. Then run it once for real on yourself.

## The three commands

```bash
python scripts/new_experiment.py motor-imagery --out study/mi --seed 1          # the trials, the page, the summary
python scripts/run_experiment.py study/mi --participant P01 --record            # the session: page, markers, signal
python scripts/decode.py study/mi/data/P01_*/recording_raw.fif --classes left,right --picks central
```

`new_experiment.py` draws every trial from `--seed` and writes them to `design.json`: use one seed per participant, and the order each one saw can always be regenerated. It prints what the design can show, what it cannot, how long it lasts, and notes for the person. It copies jsPsych (MIT) into the folder so that the experiment runs without a network and does not change with time.

`run_experiment.py` serves the page on this machine only, opens it, and saves everything in `DIR/data/<participant>_<date>/`. Use a code for the participant, never a name.

## The paradigms

| Paradigm | What the person does | Markers | Shows |
|---|---|---|---|
| `resting` | Eyes open, then closed, in blocks; a tone ends the closed ones | `eyes_open`, `eyes_closed`, `block_end` | Alpha rising with eyes closed: the first check that a headset records a brain |
| `oddball` | Watches frequent circles and rare squares, presses or counts the squares | `standard`, `target`, `response` | The P300: `erp.py FILE --events target,standard --picks Pz` |
| `motor-imagery` | Imagines moving the left or right hand after an arrow | `left`, `right`, `rest` | Whether the two can be decoded |
| `nback` | Presses when a letter repeats the one n back | `block_1back`, `1back_target`, `1back_nontarget`... | Load on working memory: behaviour, and band powers between levels |

Each has options (`--help`): number of trials, durations, breaks. Design rules already built in: no two targets in a row and two standards at least between them; as many left as right in each run, in shuffled order; a random pause between trials so that nothing can be anticipated; the motor imagery arrow at the centre, so that eyes do not move to a side.

Not included: SSVEP and other flicker (a browser cannot guarantee the frame timing they need, and flicker can trigger seizures in people with photosensitive epilepsy), sounds as stimuli (audio latency in a browser is tens of milliseconds and varies).

## What gets recorded, and how well timed

In the session folder: `events.csv` (every marker with its time), `behaviour.csv` (one row per scored trial: answer, reaction time, correct), `trials.json` (everything jsPsych logged), `session.json` (the summary, with notes for the person), and with `--record`, `recording_raw.fif`.

An answer given after a stimulus has left the screen is credited to that stimulus, with its reaction time counted from the stimulus.

Timing, measured in Chrome on a laptop:
- A marker leaves the page when the browser has drawn the screen, and reaches the recorder with under a millisecond of jitter (`marker_transport` in `session.json` reports it for each session).
- The picture itself reaches the eyes up to one frame later (17 ms at 60 Hz), plus the display's own delay, which is constant for a given screen and unknown without measuring it.
- Durations are those of the design to within a frame or two (onsets 4 ms late on average, 9 ms of spread, in a 30-trial test).
- With `--record`, each sample is dated when it reaches this computer. A headset's own transmission delay (a few milliseconds by cable, tens over Bluetooth) therefore places every marker that much early against the signal. It is constant: it does not blur an average or hurt a decoder, it shifts latencies.

This is good enough to see a P300, to decode motor imagery, to compare blocks. It is not good enough to report the latency of a component in milliseconds: that needs the display delay measured with a photodiode taped to the screen, or PsychoPy.

`session.json` says when stimuli were shown while the page was not full screen or not in front. Those trials are to be discarded: the person was looking at something else.

## Getting the headset's signal

Markers and signal must share a clock. Lab Streaming Layer gives them one.

- **With `--record`**: the script records the first EEG stream on the network with the markers, into one file the other scripts read. Enough for one headset. It reads the channel names and the unit from the stream. Many streams give neither: pass `--channels C3,Cz,C4,...` (the site of each input, in order), or nothing that needs a site will work; without a unit it assumes microvolts and says so. When several streams share a type (the OpenBCI GUI can send three typed EEG), choose with `--stream-name`.
- **With LabRecorder** (several devices: EEG and a heart strap, two headsets): start it, tick the device's streams and `obi1-neuroai-markers`, record. The `.xdf` it writes is read directly by `inspect_recording.py`, `eeg_report.py` and `decode.py`.
- **How a headset gets onto Lab Streaming Layer** depends on the device: its own software often has an option (the OpenBCI GUI, EmotivPRO), or a few lines of Python read the board with BrainFlow and push its samples with pylsl. Look it up for the device at hand; do not guess.
- **A headset whose software only saves a file**: the markers in `events.csv` carry this computer's clock, the file carries the device's. They can only be aligned by a shared event (a marker channel, a tap on an electrode at the start), and to no better than the tap. Say so before the person records an hour that way.

## When to use PsychoPy

PsychoPy is the field's standard for stimulus presentation: frame-accurate timing, sound, hardware triggers. Use it when latencies matter to the millisecond, for auditory experiments, or when a lab's procedure requires it. It is **GPL-3**: running it to conduct an experiment puts no constraint on the data or on the person's own analysis code; building it into a product that is distributed does. Say this once, when proposing it.

Markers from PsychoPy go to the same place: a `pylsl.StreamOutlet` of type `Markers`, pushed on the frame the stimulus appears (`win.callOnFlip(outlet.push_sample, ["target"])`). The analysis routes do not change. This skill has no PsychoPy generator: write the script with its documentation, and keep the trial list in a file drawn from a seed, as here.

## A paradigm that is not in the list

`design.json` is a list of screens: what is shown (`html`), for how long (`ms`), the marker sent when it appears, the keys that answer it, and for scored trials the correct key. The page plays any such list. For a new paradigm, write the list (a short Python script that draws the trials from a seed is the right tool), copy `assets/experiment/index.html` and `runner.js` next to it, and run it the same way. Keep the rules: every trial decided in advance, a marker for every event to be analysed, nothing random in the page.

## Controls worth their few minutes

- **The window before the cue** (`decode.py ... --tmin -1.5 --tmax -0.1`): nothing can tell the classes apart yet. A score above the threshold there means the order of trials or a drift is being decoded.
- **Real movement** (`new_experiment.py motor-imagery --movement`): if moving the hands cannot be decoded with this headset, a negative result for imagery says more about the setup than about imagery.
- **A band where the effect should not be** (`--band 35,45` for motor imagery): a score as high as the main one points to muscle.

## What goes wrong

- **The cue is what gets decoded.** A stimulus on one side of the screen, a different sound per class, a key pressed with one hand in one condition only.
- **The order is confounded with the condition.** All of one condition first: drowsiness and electrode drift then look like an effect. Alternate or shuffle.
- **Too long.** After 20 to 30 minutes attention and signal quality fall. Several short runs with breaks.
- **No practice.** The first trials measure learning the task.
- **An experimenter who talks, a phone that rings.** Note what happened and when; `events.csv` has the clock time of every marker.
- **Recording before checking the signal.** Run `resting` for one minute first and look at `eeg_report.py`: no alpha with the eyes closed, or mains everywhere, means fixing the headset, not recording the study.
