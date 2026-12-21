# Sleep, fNIRS, eye tracking, intracranial recordings, fMRI

No scripts here: these are whole fields. Each entry gives the library to call, the first lines, and what to tell the person. Only what is marked "ran" was executed when this was written; the rest is from each library's documentation, so read `help()` on the installed version first.

## Sleep (YASA)

```python
import mne, yasa
raw = mne.io.read_raw(path, preload=True)
staging = yasa.SleepStaging(raw, eeg_name="C4-M1", eog_name="LOC-M2", emg_name="EMG1-EMG2")   # signature checked on 0.8.1
hypnogram = staging.predict()                          # one stage per 30 s
spindles = yasa.spindles_detect(raw.get_data(picks=["C4-M1"])[0] * 1e6, sf=raw.info["sfreq"])  # microvolts
```
- The automatic staging was trained on polysomnography with a central EEG referenced to a mastoid. It is not validated on a forehead headband.
- Agreement with human scorers is about what two scorers reach between themselves, and lowest for stage N1.
- A night staged by an algorithm is not a sleep study. Suspected apnoea, narcolepsy or insomnia is for a sleep clinic.

## fNIRS (mne-nirs)

MNE reads SNIRF, NIRx and others with `mne.io.read_raw`. The usual chain: optical density (`mne.preprocessing.nirs.optical_density`), a scalp coupling index to find bad optodes, haemoglobin (`beer_lambert_law`), then a GLM (`mne_nirs.statistics.run_glm`). The response peaks about 5 s after the event and takes 15 s or so to return: designs with events closer than that need a GLM, not averaging. Skin blood flow and breathing are in the signal; short-distance channels, when the cap has them, are the correction.

## Eye tracking and pupil size

`pymovements` for gaze (fixations, saccades, public datasets), `pypillometry` for pupil size (blink interpolation, baseline correction). Pupil size follows light before anything cognitive: unless luminance was controlled, a pupil effect is a lighting effect. Sampling under 250 Hz is too slow for saccade dynamics.

## Intracranial and spikes

`neo` reads the acquisition systems' formats, `pynwb` reads Neurodata Without Borders, `spikeinterface` runs and compares spike sorters with quality metrics, `pynapple` and `elephant` analyse what comes out. MNE handles sEEG and ECoG as channel types (`seeg`, `ecog`). These are patients' or animals' recordings, under ethics approvals with their own data rules: ask what the person is allowed to do with the files before anything else.

## fMRI

`nilearn` for GLM, decoding and connectivity; `nibabel` for the files. Preprocessing (fMRIPrep) is its own pipeline and not something to improvise. Meta's Universal Brain Model accepts fMRI too (`decoding.md`).

## Predicted responses to a stimulus (TRIBE v2)

Everything else in this skill reads a recording. TRIBE v2 goes the other way: given a video, a sound or a text, it predicts the fMRI activity an average person would show. Nobody is measured. From its README (not run when this was written):

```python
from tribev2 import TribeModel            # git clone https://github.com/facebookresearch/tribev2 && pip install -e .
model = TribeModel.from_pretrained("facebook/tribev2", cache_folder="./cache")
events = model.get_events_dataframe(video_path="clip.mp4")      # or audio_path=, text_path=
predictions, segments = model.predict(events=events)             # time steps x about 20,000 vertices of fsaverage5
```
Predictions are already shifted by 5 s for the delay of the blood response. `nilearn` plots them on the cortex and averages them by atlas region.

What to tell the person:
- **A prediction, not a measurement.** It is the response of an average subject, learnt from people watching and listening in a scanner. It says nothing about a particular person, and nothing about what anyone feels or will do.
- **fMRI is slow.** One value every second or so, blurred over several: no claim about fast events.
- **Licence**: code and weights are CC BY-NC 4.0, non-commercial. It is not on PyPI; the weights and the language and video models it builds on are large downloads, some behind an access request on Hugging Face.
- **What it is for**: planning an experiment, choosing stimuli that should differ in a region, comparing a model's prediction with real fMRI. Scoring adverts, videos or messages by the brain activity they are predicted to produce, to make them more persuasive, is the use to decline: it is influence without consent, and the model was not validated for it.
