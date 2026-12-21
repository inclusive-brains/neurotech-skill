# Body signals with NeuroKit2

One library covers heart, skin, breath and muscle. Its `*_process` functions return a table of signals (one row per sample) and a dict of events. Every snippet here ran on NeuroKit2 0.3.

## Contents
- Heart: ECG and PPG
- How long a recording HRV needs
- Skin conductance (EDA, GSR)
- Respiration
- Muscle (EMG)
- What goes wrong

## Heart: ECG and PPG

```bash
python scripts/heart.py recording.edf --channel ECG --kind ecg --out out/
python scripts/heart.py wrist.csv --channel BVP --kind ppg --rate 64 --out out/
```
It cleans the signal, finds the beats, corrects the misplaced ones, and gives heart rate, the time-domain HRV when there is a minute of clean beats, the frequency-domain HRV when there are five, and a figure to check that the dots sit on the beats. Its `quality` block says how many beats had to be corrected: over 5%, do not trust the HRV.

The same, by hand:
```python
import neurokit2 as nk
clean = nk.ecg_clean(ecg, sampling_rate=rate)
_, info = nk.ecg_peaks(clean, sampling_rate=rate, correct_artifacts=True)      # info["ECG_R_Peaks"]: sample indices
hrv = nk.hrv_time(info["ECG_R_Peaks"], sampling_rate=rate)                     # HRV_RMSSD, HRV_SDNN, HRV_pNN50...
# PPG: nk.ppg_clean, then nk.ppg_peaks(...)["PPG_Peaks"]
```

What the numbers are: **RMSSD** follows beat-to-beat changes, driven by the vagus nerve, and is the measure that holds up best on short recordings. **SDNN** is overall variability and grows with the length of the recording, so compare it only between recordings of the same length. **LF/HF** is not a "sympathovagal balance": that reading has been refuted repeatedly, and it depends on breathing rate. Report it if asked, with that caveat.

HRV is compared within a person (rest against task, morning against morning). Across people it varies with age, fitness, posture, breathing and time of day far more than with "stress".

## How long a recording HRV needs

| Measure | Signal needed | Note |
|---|---|---|
| Heart rate | 10 s or more | |
| RMSSD, pNN50 | 60 s | usable from one minute at rest |
| SDNN | 5 min, and the same length in everything compared | |
| LF, HF, LF/HF | 5 min | the standard for short-term spectral HRV; less cannot resolve the low band |
| Beat timing | ECG at 250 Hz or more; 100 Hz is a floor | at 25 Hz a beat is timed to 40 ms, about the RMSSD of many adults |

The script enforces the first four. A wearable's PPG during movement fails differently: beats are missed or invented, and no window length repairs that.

## Skin conductance (EDA, GSR)

```python
signals, info = nk.eda_process(eda, sampling_rate=rate)
signals[["EDA_Tonic", "EDA_Phasic"]]; signals["SCR_Peaks"].sum()       # slow level, fast responses, their count
features = nk.eda_intervalrelated(signals, sampling_rate=rate)         # SCR_Peaks_N, SCR_Peaks_Amplitude_Mean, EDA_Tonic_SD...
```
The tonic level drifts with temperature, electrode gel and time: interpret changes, not levels. Responses follow a stimulus by 1 to 3 s and last several seconds: events closer together than that cannot be separated. Some people, often said to be about one in ten, show almost no responses. EDA says arousal, never whether it is pleasant or not.

## Respiration

```python
signals, info = nk.rsp_process(rsp, sampling_rate=rate)
signals["RSP_Rate"].mean()                                              # breaths per minute; RSP_Amplitude, RSP_Phase
```
Breathing drives heart rate (respiratory sinus arrhythmia): when HRV differs between two conditions, check whether breathing rate did too.

## Muscle (EMG)

```python
signals, info = nk.emg_process(emg, sampling_rate=rate)
signals["EMG_Amplitude"]; signals["EMG_Onsets"].sum()                   # envelope, number of activations
```
Surface EMG needs 1000 Hz or so. Amplitudes are comparable only within one electrode placement: normalise by a maximal contraction to compare sessions.

## What goes wrong

- **The channel is not what its label says.** Plot ten seconds before trusting a name.
- **PPG from a moving wrist.** Motion produces pulses that look like beats.
- **A table with no sampling rate.** Ask; do not infer it from the row count.
- **Ectopic beats and arrhythmias** inflate HRV enormously. The script corrects isolated ones; frequent ones are a reason to say HRV cannot be computed, and that irregular beats are a question for a doctor, with an ECG.
- **One short recording interpreted as a trait.** A two-minute measurement after climbing stairs says nothing about someone's health.
