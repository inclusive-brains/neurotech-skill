# The libraries, and when each is the right one

Checked on PyPI and GitHub in December 2026. Versions move: `scripts/check_env.py` says what is installed, and `pip index versions NAME` what exists. "Permissive" means BSD, MIT or Apache: usable in a product. The others are marked, because the person may be building one.

## Contents
- Brain signals: reading, cleaning, describing
- Decoding and models
- Body signals
- Other modalities
- Data and formats
- Statistics
- Experiments and acquisition
- Left out on purpose

## Brain signals: reading, cleaning, describing

| Library (pip name) | Use it for | Licence |
|---|---|---|
| `mne` | Reading almost every EEG/MEG format, filtering, epochs, evoked responses, spectra, time-frequency, source estimation, statistics, reports. Start here. | BSD-3 |
| `autoreject` | Rejecting and repairing bad epochs with thresholds learnt from the data | BSD-3 |
| `mne-icalabel` | Saying which ICA components are eye, muscle, heart, line noise or brain | BSD-3 |
| `pyprep` | Finding bad channels and a robust reference (the PREP pipeline) | MIT |
| `meegkit` | Removing line noise without a notch (ZapLine), ASR, DSS | BSD-3 |
| `specparam` | Separating the peaks of a spectrum from its 1/f background. PyPI holds release candidates of 2.0 only: `pip install --pre specparam`. Its older name, `fooof`, is no longer released. | Apache-2.0 |
| `mne-connectivity` | Coherence, phase lag, directed measures between channels or sources | BSD-3 |
| `antropy` | Entropy and complexity of a time series | BSD-3 |
| `pycrostates` | EEG microstates | BSD-3 |
| `mne-features` | Many features per epoch at once, for classical machine learning | BSD-3 |

## Decoding and models

| Library | Use it for | Licence |
|---|---|---|
| `pyriemann` | Decoders on covariance matrices: tangent space, MDM, Xdawn. The baseline to beat on small BCI datasets. | BSD-3 |
| `scikit-learn` | Cross-validation, pipelines, linear classifiers | BSD-3 |
| `moabb` | Public BCI datasets (motor imagery, P300, SSVEP, c-VEP) with fair evaluation schemes | BSD-3 |
| `braindecode` | Deep networks for EEG (EEGNet, ShallowFBCSPNet, ATCNet...) trained like scikit-learn estimators, and pretrained models loaded from the Hugging Face hub: `Labram`, `EEGPT`, `BIOT`, `CBraMod`, `REVE`, `BENDR`, `SignalJEPA` and others, for EEG, MEG, intracranial and fNIRS | Code BSD-3. **Weights vary by model**: most are permissive, some are non-commercial (SleepFM, NeuroRVQ) or no-derivatives (TinyMyo). Read the model card. |
| `universal-brain` | Meta's Universal Brain Model: one encoder for EEG, MEG, intracranial, fMRI and fNIRS. Python 3.12 or later. | Code MIT. **Weights CC BY-NC 4.0: non-commercial.** |
| `tribev2` (from GitHub, not on PyPI) | Meta's TRIBE v2: the fMRI response an average person is predicted to have to a video, a sound or a text. It predicts from a stimulus; it does not read a recording. | **Code and weights CC BY-NC 4.0: non-commercial.** |

### Meta's NeuroAI suite

Four packages from `facebookresearch/neuroai` (MIT, Python 3.12 or later), the stack the Universal Brain Model was built and evaluated on. They cover deep learning on brain data across modalities (EEG, MEG, intracranial, fMRI, fNIRS), with the stimulus alongside the signal. None of them was run when this was written: read their documentation (facebookresearch.github.io/neuroai) before use.

| Library | Use it for |
|---|---|
| `neuralfetch` | Fetching curated public datasets, for training or benchmarking |
| `neuralset` | Turning recordings and the stimuli that go with them into tensors a network can train on |
| `neuraltrain` | Models, objectives and pretraining for brain data |
| `neuralbench` | One benchmark across tasks and modalities, for comparing models |

When to prefer what: for one person's EEG and a classical decoder, `decode.py` and MOABB are lighter and are what the BCI field compares with. Reach for this suite to train or compare deep models at scale, on several datasets or modalities, or to reproduce results reported for the Universal Brain Model.

## Body signals

| Library | Use it for | Licence |
|---|---|---|
| `neurokit2` | ECG, PPG, EDA, respiration, EMG, EOG: cleaning, events, HRV, features. One library for the whole body. | MIT |
| `wfdb` | PhysioNet's formats and annotations | MIT |
| `pyhrv`, `biosppy` | Second opinions on HRV and biosignal processing | BSD-3 |
| `libemg` | EMG features and gesture classifiers | MIT |

## Other modalities

| Library | Use it for | Licence |
|---|---|---|
| `yasa` | Sleep staging, spindles, slow waves, from a polysomnography or a sleep EEG | BSD-3 |
| `mne-nirs` | fNIRS: optical density, haemoglobin, GLM | BSD-3 |
| `pymovements` | Eye tracking: fixations, saccades, public gaze datasets | MIT |
| `pypillometry` | Pupil size: blinks, baseline, modelling | MIT |
| `spikeinterface` | Spike sorting, with preprocessing and quality metrics, across sorters | MIT |
| `neo`, `pynwb` | Electrophysiology file formats; Neurodata Without Borders | BSD-3 |
| `pynapple`, `elephant` | Analysis after sorting: tuning curves, spike trains, LFP | MIT, BSD-3 |
| `nilearn`, `nibabel` | fMRI: GLM, decoding, connectivity; NIfTI files | BSD-3, MIT |

## Data and formats

| Library | Use it for | Licence |
|---|---|---|
| `pyxdf` | XDF files recorded with LabRecorder (Lab Streaming Layer) | BSD-2 |
| `mne-bids` | Reading and writing BIDS datasets for EEG, MEG, intracranial | BSD-3 |
| `eegdash` | Finding and loading several hundred public EEG datasets | BSD-3 |
| `pyEDFlib`, `edfio` | Writing EDF and BDF | BSD-3, Apache-2.0 |

## Statistics

Use `scipy.stats`, `statsmodels`, and MNE's own permutation tests (`mne.stats`): they cover what a biosignal analysis needs and are permissive. `pingouin` is convenient for effect sizes and repeated measures but is **GPL-3**: use it if the person's work can be GPL, and say so.

## Experiments and acquisition

| Library | Use it for | Licence |
|---|---|---|
| jsPsych (JavaScript, copied into each experiment) | Showing stimuli and collecting answers in a browser: what `new_experiment.py` builds on | MIT |
| `pylsl`, LabRecorder | Lab Streaming Layer: markers and signals on one clock, recorded to XDF | MIT |
| `mne-lsl` | LSL streams as MNE objects, for real-time work | BSD-3 |
| `brainflow` | One API for most consumer and research boards; can push their signal to LSL | MIT |
| PsychoPy | Frame-accurate stimuli, sound, hardware triggers: the field's standard | **GPL-3** |

Expyriment and OpenSesame are **GPL-3** too.

## Left out on purpose

| Library | Why |
|---|---|
| `pingouin`, `cvxeda`, `systole` (PyPI), `pyemgpipeline`, `hrv-analysis`, `psychopy`, `kilosort`, `suite2p`, `openneuro-py` | **GPL**: fine for research, a constraint for a product. Use them only when the person knows. |
| `pyPPG` | **AGPL on PyPI, "academic research only" in its repository** |
| `heartpy`, `flirt`, `torcheeg`, `pactools`, `tensorpac`, `fooof` | No release in over 18 months. NeuroKit2 covers heart signals; `mne.time_frequency` and `mne-connectivity` cover coupling; `specparam` replaced `fooof`. |

If the person names a library that is not here, look it up (its PyPI page gives the licence and the date of the last release) before relying on it, and tell them what you found.
