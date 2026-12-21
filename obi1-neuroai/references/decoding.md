# Decoding: telling conditions apart from the signal

## Contents
- The question a decoder answers
- The script
- A pipeline that does not leak
- Public benchmarks with MOABB
- Deep networks
- Pretrained and foundation models
- Reading a score

## The question a decoder answers

"Can a classifier tell A from B better than chance, on trials it has not seen?" Nothing more. A yes does not say which part of the brain does it, nor that it is the brain at all, nor that it will hold tomorrow.

## The script

```bash
python scripts/decode.py session.edf --classes left,right                      # one session
python scripts/decode.py day1.edf day2.edf day3.edf --classes left,right       # several: adds trained-on-others scores
python scripts/decode.py s.edf --classes left,right --picks central --band 8,30 --tmin 0.5 --tmax 2.5
```
Defaults suit motor imagery (8 to 30 Hz, 0.5 to 2.5 s after the cue). For other paradigms:

| Paradigm | Band | Window after the event | Channels |
|---|---|---|---|
| Motor imagery | 8-30 Hz | 0.5 to 2.5 s or longer | `central` |
| P300, other evoked responses | 1-20 Hz | 0 to 0.8 s | all; use Xdawn covariances (below), plain covariances do poorly |
| SSVEP | around the stimulation frequencies | the whole stimulation | `posterior`; canonical correlation with sine references needs no training |

Event names are those `inspect_recording.py` lists. The output gives, per pipeline, the accuracy, its spread over ten repetitions of the cross-validation, the chance threshold, and notes meant for the person.

## A pipeline that does not leak

Every step that learns from data goes inside the object that is cross-validated:
```python
from pyriemann.estimation import Covariances, XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

# X: trials x channels x times, band-passed with a causal filter; y: labels
motor = make_pipeline(Covariances("oas"), TangentSpace(), LogisticRegression(max_iter=1000))
evoked = make_pipeline(XdawnCovariances(nfilter=4, estimator="oas"), TangentSpace(), LogisticRegression(max_iter=1000))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
scores = cross_val_score(motor, X, y, cv=cv)
```
Leaks to look for: ICA or a spatial filter fitted on every trial before the split; a scaler fitted on everything; overlapping windows cut from the same trial landing on both sides of a split (use `GroupKFold` with the trial as group); choosing the band, the window or the model by the test score.

With several sessions or people, `LeaveOneGroupOut` with the session or the person as group is the score that matters. Classes unbalanced (a P300 is one target for five standards): report balanced accuracy or ROC AUC, since always answering "standard" already scores 83%.

## Public benchmarks with MOABB

```bash
python scripts/benchmark_moabb.py --list --paradigm left-right            # datasets and their sizes; downloads nothing
python scripts/benchmark_moabb.py --dataset BNCI2014_001 --paradigm left-right --subjects 1 2 3 --evaluation cross-session
```
Paradigms: `left-right`, `motor-imagery` (every class), `p300`, `ssvep`. Evaluations: `within-session`, `cross-session`, `cross-subject`. Pipelines: `riemann`, `mdm`, `csp`.

- The first use of a dataset downloads it into MNE's data folder (`~/mne_data` unless `MNE_DATA` is set), from tens of megabytes to several gigabytes. Say which dataset and how many subjects before running.
- MOABB reports ROC AUC for two classes and accuracy for more. It filters with a zero-phase filter over the whole trial: its scores are for comparing methods with the literature, and run higher than what the same decoder gives online.
- A difference between two pipelines on three subjects is an anecdote. A claim that one method is better needs every subject of the dataset and a paired test across them (`moabb.analysis` has the meta-analysis tools).
- To put a custom pipeline into the benchmark, build the dict `{"name": sklearn_pipeline}` and call the evaluation directly, as the script does.

## Deep networks

braindecode makes a network a scikit-learn estimator, so it goes through the same cross-validation:
```python
import torch
from braindecode import EEGClassifier
from braindecode.models import EEGNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

scale = FunctionTransformer(lambda X: (X / X.std()).astype("float32"))   # networks want values near 1, not volts
net = EEGClassifier(EEGNet, module__n_chans=X.shape[1], module__n_outputs=len(set(y)), module__n_times=X.shape[2],
                    max_epochs=100, batch_size=32, lr=1e-3, optimizer=torch.optim.AdamW, train_split=None, verbose=0)
scores = cross_val_score(make_pipeline(scale, net), X, y_as_integers, cv=cv)
```
Labels must be integers from 0. With `train_split=None` nothing is held out for early stopping, so `max_epochs` is a setting you chose: do not choose it by the test score.

On one person's session of a hundred trials, a deep network rarely beats the Riemannian pipeline and often loses to it. It earns its cost with thousands of trials, or pretraining on other people. Say this before spending someone's afternoon on training.

## Pretrained and foundation models

`scripts/probe.py FILE... --classes a,b --model cbramod` (or `ubm-tiny`) runs a linear probe on a frozen pretrained model next to the Riemannian decoder, on the same trials and splits, and says which does better. Both of its models were run when this was written. For any other model, by hand:

Two families, both recent, both still being evaluated by the field:

**Through braindecode** (`pip install "braindecode[hub]"`), models with weights on the Hugging Face hub:
```python
from braindecode.models import BIOT
model = BIOT.from_pretrained("braindecode/biot-pretrained-prest-16chs")   # downloads the weights on first use
model.n_chans, model.n_times, model.sfreq                                 # 16 channels, 1000 samples, 200 Hz
```
Classes confirmed in braindecode 2.1: `Labram`, `EEGPT`, `BIOT`, `CBraMod`, `REVE`, `BENDR`, `SignalJEPA`, and more in its documentation ("available pre-trained models"). Each expects its own channels, sampling rate, window length and scaling: resample and select channels to what the model card says, or the output is noise. Only the BIOT line above was loaded when this was written; the others are named from the documentation.

**Meta's Universal Brain Model** (`pip install universal-brain`, Python 3.12 or later), one encoder for EEG, MEG, intracranial, fMRI and fNIRS:
```python
import torch, universal_brain as ub
processor = ub.load_processor("tiny", device="eeg")      # sizes: xtiny, tiny, small, base
encoder = ub.load_encoder("tiny", device="eeg", progress=False)
inputs = processor(raw, starts=[1.0, 5.0, 9.0], duration=2.0)             # an MNE Raw, window starts in seconds
with torch.no_grad():
    tokens = encoder(**inputs)                                             # one vector per channel and 0.5 s patch
```
Average the tokens per window to get one embedding per trial, then fit a logistic regression on the embeddings inside a cross-validation (a "linear probe").

The same team's training and benchmarking stack (`neuralset`, `neuraltrain`, `neuralbench`, `neuralfetch`) is in `libraries.md`: use it to train or compare deep models at scale.

What to tell the person about either family:
- **Licence.** Meta's weights are CC BY-NC 4.0: no commercial use. Some braindecode-hosted weights are non-commercial too. Read the model card and say what it says.
- **Compare with the baseline.** Always run the Riemannian pipeline on the same trials and the same splits. On small single-person datasets, a linear probe on a foundation model often does no better. Report both.
- **Downloads.** Weights are tens of megabytes to gigabytes, fetched from Hugging Face on first use.
- Fine-tuning a large model on a few dozen trials overfits. A linear probe is the honest first step.

## Reading a score

- Below the chance threshold: no difference found. Not "a trend".
- Above it, one session: the classes differ in this recording. Look for the non-brain explanations in `eeg.md`, What goes wrong.
- Above it, across sessions: a model that carries over. This is what a BCI needs.
- A spread over repetitions (`sd_over_repeats`) of 0.05 means two runs of the same analysis can differ by 10 points: differences between pipelines smaller than that are noise.
- 70% on two classes is the usual bar for controlling a BCI. Many people do not reach it with motor imagery, whatever the decoder: this is known, and not a fault of theirs.
