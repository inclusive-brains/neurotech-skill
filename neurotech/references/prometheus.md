# Sessions recorded with Prometheus BCI

Prometheus BCI is the real-time application this skill ships with. It records sessions as `.hdf5` files (`data/`), and has an offline lab that reads them and builds a report with the same code the application runs online.

From the root of the Prometheus BCI repository, with its lab requirements installed (`pip install -r requirements-lab.txt`):

```bash
python -m lab data/session.hdf5 --open                 # report: quality, band maps, indices over time, classification
python -m lab recording.edf --classes left,right       # any format MNE reads works too
python -m lab train day1.hdf5 day2.hdf5 --out models/motor.joblib      # a motor imagery model the application can load
python -m lab --demo                                   # on a public recording, to see what a report looks like
```
`--ssvep up=9,right=10.5,down=12.5,left=14.5` adds the SSVEP decoder, `--deep` a braindecode network, `--foundation tiny` Meta's model as a linear probe. `doc/lab.mdx` describes each analysis and `doc/metrics.mdx` each index with its reference and limits.

The scripts of this skill read these sessions when run from that repository (they import its loader). A session holds `/eeg/raw`, `/eeg/filtered`, `/events` and the metrics, among them `/eeg/blinks` and `/eeg/artifacts`.

Prometheus BCI was built with and for people with motor disabilities. Its licence (CC BY-NC 4.0), its code of conduct and its citation (`CITATION.cff`: Barbaste et al., 2025) apply to its code and to work built on it.
