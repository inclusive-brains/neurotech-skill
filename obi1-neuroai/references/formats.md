# Getting a recording open

`scripts/inspect_recording.py` opens most things and says what it found. When it cannot:

## What reads what

| File | Reader |
|---|---|
| `.edf` `.bdf` `.gdf` `.vhdr` (BrainVision, with its `.eeg` and `.vmrk`) `.set` (EEGLAB) `.fif` `.cnt` `.mff` `.snirf` and more | `mne.io.read_raw(path)` |
| `.xdf` (LabRecorder) | `pyxdf` |
| `.csv` `.tsv` `.parquet` (Muse, OpenBCI GUI, Emotiv exports, smartwatches) | `pandas`, then an MNE `RawArray` |
| A BIDS dataset (a folder with `sub-XX/`, `dataset_description.json`) | `mne_bids.read_raw_bids` |
| `.hdf5` from Prometheus BCI | its lab: `prometheus.md` |
| `.mat` | `scipy.io.loadmat`, or `mat73` for v7.3; the structure is the author's, ask what the fields are |
| PhysioNet records (`.dat` + `.hea`) | `wfdb.rdrecord` |

## A table becomes a recording

The two things a table does not say are its sampling rate and its unit. Ask, or read the device's documentation. Then (ran on MNE 1.13):
```python
import mne, pandas as pd
frame = pd.read_csv(path)
names = ["TP9", "AF7", "AF8", "TP10"]                                   # the EEG columns
info = mne.create_info(names, sfreq=256.0, ch_types="eeg")
raw = mne.io.RawArray(frame[names].to_numpy().T * 1e-6, info)           # the file is in microvolts, MNE wants volts
raw.set_montage("standard_1020", on_missing="ignore")
raw.set_annotations(mne.Annotations(onset=[12.0, 20.5], duration=[0, 0], description=["left", "right"]))   # seconds from the start
```
Check the timestamps before trusting the rate: Bluetooth devices drop and bunch samples. If the intervals between timestamps vary by more than a few percent, resample onto a regular grid (interpolating by the timestamps) before filtering, and tell the person samples were lost.

Device exports to know: Muse files hold TP9, AF7, AF8, TP10 at 256 Hz in microvolts, often with gaps; OpenBCI GUI text files start with comment lines (`%`), in microvolts, 250 Hz (Cyton) or 200 Hz (Ganglion); wrist devices export PPG (often called BVP) at 25 to 64 Hz and EDA at 4 Hz.

## XDF

```python
import pyxdf
streams, header = pyxdf.load_xdf(path)                 # resolve_streams(path) lists them without loading
eeg = next(s for s in streams if s["info"]["type"][0] == "EEG")
data, times = eeg["time_series"].T, eeg["time_stamps"]                  # channels x samples, seconds on the shared clock
rate = float(eeg["info"]["nominal_srate"][0])
labels = [c["label"][0] for c in eeg["info"]["desc"][0]["channels"][0]["channel"]]
markers = next(s for s in streams if s["info"]["type"][0] == "Markers") # time_series: the labels, time_stamps: when
```
The scripts do this themselves (`_signals.py:xdf_to_raw`): the first EEG stream is the signal, every stream with rate 0 becomes annotations. Streams share one clock: an event's time minus the EEG's first timestamp is its onset in the recording. The unit is whatever the acquisition software sent, usually microvolts: check the amplitude. Channel labels are missing from some files (`desc` is empty): ask.

## When a file will not open

- **EDF with an invalid header** (dates, non-ASCII labels): `mne.io.read_raw_edf(path, encoding="latin1")`.
- **BrainVision**: the three files must sit together under the names the `.vhdr` gives.
- **Several recordings in one file, or one recording in several files**: `mne.concatenate_raws`, keeping the boundaries (MNE marks them) so that no epoch spans a join.
- **Channels with different sampling rates** in one EDF: MNE resamples them to the highest; the heart script then sees an upsampled ECG, which is fine for beats.
