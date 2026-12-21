# EEG with MNE-Python and its companions

Every snippet here ran on MNE 1.13 with the versions `check_env.py` reports. Arguments change between versions: check with `help()` when one is refused.

## Contents
- Loading and the three things to fix first
- Cleaning
- Spectra
- Evoked responses and time-frequency
- Connectivity and complexity
- Statistics
- What goes wrong

## Loading and the three things to fix first

```python
import mne
raw = mne.io.read_raw(path, preload=True)          # picks the reader from the extension
```

1. **Units.** MNE holds volts. `raw.get_data() * 1e6` should give tens of microvolts for scalp EEG. If it gives millions or millionths, the file was saved in another unit: rescale with `raw.apply_function(lambda x: x * factor)` and tell the person.
2. **Names and positions.** Scalp maps and site-based measures need 10-20 names. Many files write `EEG Fp1-Ref` or `Fc5.`:
   ```python
   raw.rename_channels(lambda n: n.replace("EEG ", "").split("-")[0].strip(". "))
   raw.set_montage("standard_1020", match_case=False, on_missing="ignore")
   ```
   `scripts/_signals.py:tidy_eeg` does this and keeps the EEG channels only.
3. **Channel types.** ECG, EOG or trigger channels typed as EEG pollute every average: `raw.set_channel_types({"ECG": "ecg", "VEOG": "eog"})`.

A table (CSV) becomes a recording once you know its rate and unit: see `formats.md`.

## Cleaning

Clean as little as the question needs, and say what was done: each step can remove brain signal. `scripts/clean.py FILE --out DIR` runs the first three steps below, writes the cleaned recording and reports what it took out; the snippets are for doing one step alone or differently.

**Filter and reference.** For describing a recording:
```python
clean = raw.copy().notch_filter(50.0).filter(1.0, 40.0).set_eeg_reference("average")
```
Use the mains frequency `eeg_report.py` found (50 or 60 Hz). A 1 Hz high-pass suits spectra and ICA; evoked responses want 0.1 Hz, because 1 Hz distorts slow components. With fewer than about 16 channels an average reference is poor: keep the recording's own.

**Bad channels** (pyprep):
```python
from pyprep.find_noisy_channels import NoisyChannels
finder = NoisyChannels(raw.copy().filter(1.0, None), random_state=0)
finder.find_all_bads(ransac=False)                  # ransac=True is slower and needs positions
raw.info["bads"] = finder.get_bads()
```
It flags by deviation, correlation and high-frequency noise. On dense caps it also flags edge channels (temporal, occipital) that are merely noisier: look before interpolating (`raw.interpolate_bads()`), and never interpolate more than a few.

**Eyes, muscle, heart** (ICA labelled by mne-icalabel). ICLabel was trained on data filtered 1 to 100 Hz with an average reference, so fit on such a copy and apply to the data you analyse:
```python
from mne.preprocessing import ICA
from mne_icalabel import label_components
for_ica = raw.copy().filter(1.0, 100.0).set_eeg_reference("average")   # low-pass at Nyquist if the rate is under 200 Hz
ica = ICA(n_components=20, method="infomax", fit_params=dict(extended=True), random_state=0).fit(for_ica)
labels = label_components(for_ica, ica, method="iclabel")
ica.exclude = [i for i, (label, p) in enumerate(zip(labels["labels"], labels["y_pred_proba"]))
               if label not in ("brain", "other") and p > 0.8]
clean = ica.apply(clean.copy())
```
ICA needs enough channels (about 16 or more) and enough data (minutes). On a four-channel headband it does not separate anything: say so, and reject contaminated segments.

**Bad epochs** (autoreject):
```python
from autoreject import AutoReject
ar = AutoReject(n_interpolate=[1, 4], consensus=[0.3, 0.6], cv=4, random_state=0, verbose=False)
epochs_clean, log = ar.fit_transform(epochs, return_log=True)     # log.bad_epochs: which were dropped
```
Report how many epochs were dropped. If it is more than a third, the recording is the problem.

**For decoding, do not clean outside the cross-validation**: see `decoding.md`.

## Spectra

```python
spectrum = clean.compute_psd(method="welch", fmin=1, fmax=40, n_fft=int(4 * clean.info["sfreq"]))   # 0.25 Hz bins
psd, freqs = spectrum.get_data(), spectrum.freqs      # V^2/Hz, channels x frequencies
```
Band power is the integral of the PSD over the band; relative power divides by the integral over 1 to 40 Hz. `eeg_report.py` gives both the quick way.

A band power mixes a rhythm with the 1/f background, which itself changes with age, arousal and drugs. To separate them (specparam):
```python
from specparam import SpectralModel
model = SpectralModel(peak_width_limits=(1, 8), max_n_peaks=6, verbose=False)
model.fit(freqs, spectrum.get_data(picks=["Oz"])[0], [2, 40])
exponent = model.get_params("aperiodic", "exponent")   # the slope of the background
peaks = model.get_params("peak")                       # rows of centre frequency, power above background, width
```
"More alpha" is only a claim about a rhythm if a peak stands above the background.

## Evoked responses and time-frequency

`scripts/erp.py FILE --events target,standard --picks Pz` does this with a cluster test over time. By hand:

```python
events, event_id = mne.events_from_annotations(raw)
epochs = mne.Epochs(clean, events, {k: event_id[k] for k in ("target", "standard")},
                    tmin=-0.2, tmax=0.8, baseline=(-0.2, 0), preload=True)
evoked = epochs["target"].average()                 # evoked.nave trials; evoked.plot_joint()
```
For small components, an average of fewer than about 30 trials is mostly noise. Give `evoked.nave` with every evoked response.

```python
import numpy as np
freqs = np.arange(4, 31, 2.0)
power = epochs["target"].compute_tfr("morlet", freqs=freqs, n_cycles=freqs / 2.0, average=True)
power.apply_baseline((-0.5, 0), mode="logratio")    # the epoch must start early enough to hold the baseline
```
The lowest frequency needs an epoch several of its cycles long; the edges of each epoch are unreliable.

## Connectivity and complexity

```python
from mne_connectivity import spectral_connectivity_epochs
con = spectral_connectivity_epochs(epochs, method="wpli", fmin=8, fmax=13, faverage=True)
matrix = con.get_data(output="dense")[:, :, 0]      # channels x channels, lower triangle
```
Between scalp channels, coherence and phase locking are inflated by volume conduction: two electrodes see the same source. Prefer measures that discard zero-lag coupling (`wpli`, `imcoh`), and say that channel-level connectivity is not connectivity between brain areas.

```python
import antropy as ant
ant.perm_entropy(x, normalize=True); ant.sample_entropy(x); ant.lziv_complexity(x > np.median(x), normalize=True)
```
These depend on the sampling rate, the filter and the length of `x`: compare only signals processed the same way.

## Statistics

Many channels, times and frequencies are many tests. Do not pick the electrode and the window where the difference looks largest and then test it there. A cluster permutation test handles the whole map at once:
```python
a, b = (epochs[k].get_data(picks=["Cz"])[:, 0, :] for k in ("target", "standard"))   # trials x times
stat, clusters, p_values, _ = mne.stats.permutation_cluster_test([a, b], n_permutations=1000, seed=0, out_type="mask")
```
A significant cluster says the conditions differ somewhere, not exactly where or when the difference begins. For one person, trials are the observations; across people, each person's average is, and trials must not be pooled as if they were independent people.

## What goes wrong

- **A beautiful result from eye movements.** Frontal channels, low frequencies, the first 300 ms after a stimulus that makes people look or blink.
- **Alpha "increases" that are someone closing their eyes or getting drowsy.**
- **Gamma that is muscle.** Above 30 Hz on the scalp, jaw and neck muscles dominate. Be very reluctant to interpret it.
- **Mains harmonics** read as a rhythm, and their aliases at low sampling rates.
- **A reference that hides the effect.** A mastoid or ear reference attenuates what is near it; an average reference over few channels moves activity around.
- **Comparing band powers across devices.** Electrode type, reference and amplifier change absolute values. Compare within a device, or use relative measures.
