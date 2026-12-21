"""Shared by the scripts: read one channel or a whole recording, whatever the file."""

import sys
from pathlib import Path


def save(out, kind, folder, filename, root=None):
    """End of every script: stamp the result, write it when a folder was given, rebuild the dashboard, print it."""
    import json
    import shlex
    from datetime import datetime

    out = {**out, "kind": kind, "made": datetime.now().isoformat(timespec="seconds"),
           "command": "python " + Path(sys.argv[0]).name + " " + " ".join(shlex.quote(a) for a in sys.argv[1:])}
    if folder:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / filename).write_text(json.dumps(out, indent=2, default=str))
        from dashboard import refresh
        page = refresh(folder, root)
        if page:
            out["dashboard"] = str(page)
    print(json.dumps(out, indent=2, default=str))
    return out


def need(module, package=None):
    """Import a library or stop with the line that installs it."""
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError:
        sys.exit(f"This needs {package or module}: pip install {package or module}  (check_env.py lists everything)")


def read_table(path, nrows=None):
    """A CSV, TSV or Parquet file as a DataFrame. The separator is looked for among , ; tab and |
    only: a file with one column has none, and a free guess takes a letter of its header for one."""
    import csv
    pd = need("pandas")
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    with open(path, newline="", errors="replace") as handle:
        sample = "".join(line for line in (handle.readline() for _ in range(40)) if not line.startswith(("%", "#")))
    try:
        separator = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        separator = ","
    return pd.read_csv(path, sep=separator, comment="%", nrows=nrows)


UNITS = {"microvolts": 1e-6, "uv": 1e-6, "µv": 1e-6, "millivolts": 1e-3, "mv": 1e-3, "volts": 1.0, "v": 1.0}


def xdf_to_raw(path, stream=None):
    """An XDF file (LabRecorder) as an MNE Raw: one signal stream, and every marker stream as annotations.

    The signal is the stream named `stream`, else the first of type EEG, else the first that has a rate.
    Streams share one clock, so a marker's onset is its timestamp minus the signal's first one.
    """
    import numpy as np
    mne = need("mne")
    pyxdf = need("pyxdf")
    streams, _ = pyxdf.load_xdf(str(path))

    def field(item, name, default=""):
        value = item["info"].get(name) or [default]
        return value[0] if value[0] is not None else default

    signals = [s for s in streams if float(field(s, "nominal_srate", 0) or 0) > 0 and len(s["time_stamps"])]
    if not signals:
        sys.exit(f"{path}: no stream with a sampling rate; streams: {[field(s, 'name') for s in streams]}")
    chosen = next((s for s in signals if field(s, "name") == stream), None) if stream else None
    if stream and chosen is None:
        sys.exit(f"no stream named {stream!r}; signal streams: {[field(s, 'name') for s in signals]}")
    chosen = chosen or next((s for s in signals if field(s, "type").upper() == "EEG"), signals[0])
    data = np.asarray(chosen["time_series"], dtype=float).T
    labels, unit = [], ""
    try:
        for channel in chosen["info"]["desc"][0]["channels"][0]["channel"]:
            labels.append(channel["label"][0])
            unit = unit or (channel.get("unit") or [""])[0].lower()
    except (KeyError, IndexError, TypeError):
        labels = []
    if len(labels) != len(data):
        labels = [f"ch{i + 1}" for i in range(len(data))]
    raw = mne.io.RawArray(data * UNITS.get(unit, 1e-6), mne.create_info(labels, float(field(chosen, "nominal_srate")), "eeg"))
    start = chosen["time_stamps"][0]
    onsets, names = [], []
    for other in streams:
        if float(field(other, "nominal_srate", 0) or 0) == 0:
            for stamp, sample in zip(other["time_stamps"], other["time_series"]):
                if 0 <= stamp - start <= raw.times[-1]:
                    onsets.append(stamp - start)
                    names.append(str(sample[0] if isinstance(sample, (list, tuple, np.ndarray)) else sample))
    raw.set_annotations(mne.Annotations(onsets, [0.0] * len(onsets), names))
    return raw


def load_raw(path, stream=None):
    """An MNE Raw from anything MNE reads, from an XDF file, or from a Prometheus BCI session when its lab is importable."""
    mne = need("mne")
    mne.set_log_level("error")
    path = Path(path).expanduser()
    if path.suffix.lower() == ".xdf":
        return xdf_to_raw(path, stream)
    if path.suffix.lower() in (".h5", ".hdf5", ".hdf"):
        try:
            from lab import io  # inside the Prometheus BCI repository
        except ImportError:
            sys.exit("HDF5 sessions are read by the Prometheus BCI lab: run from that repository (references/prometheus.md)")
        return io.load(str(path))
    return mne.io.read_raw(path, preload=True)


def load_channel(path, channel, rate=None):
    """(values, sampling rate) of one channel: a column of a table, or a channel of a recording. Values as stored."""
    import numpy as np

    path = Path(path).expanduser()
    if path.suffix.lower() in (".csv", ".tsv", ".txt", ".parquet"):
        frame = read_table(path)
        if channel not in frame.columns:
            sys.exit(f"no column {channel!r}; columns: {list(frame.columns)[:40]}")
        if not rate:
            sys.exit("a table does not say its sampling rate: give --rate (from the device's documentation, or inspect_recording.py when there is a time column)")
        return frame[channel].to_numpy(dtype=float), float(rate)
    raw = load_raw(path)
    names = {name.lower().rstrip("."): name for name in raw.ch_names}
    if channel.lower() not in names:
        sys.exit(f"no channel {channel!r}; channels: {raw.ch_names[:40]}")
    values = raw.get_data(picks=[names[channel.lower()]])[0]
    return np.asarray(values, dtype=float), float(raw.info["sfreq"])


def tidy_eeg(raw, montage="standard_1020"):
    """EEG channels only, names as 10-20 writes them, positions when the names allow. Returns (raw, has positions)."""
    import re
    mne = need("mne")

    canonical = {name.lower(): name for name in mne.channels.make_standard_montage(montage).ch_names}
    rename = {}
    for name in raw.ch_names:
        bare = re.sub(r"^(eeg|exg)[ _-]*", "", name.strip(), flags=re.IGNORECASE).rstrip(".").split("-")[0]
        new = canonical.get(bare.lower(), bare)
        if new != name and new not in raw.ch_names and new not in rename.values():
            rename[name] = new
    raw.rename_channels(rename)
    known = [name for name in raw.ch_names if name.lower() in canonical]
    types = {name: "eeg" for name in known if raw.get_channel_types(picks=[name])[0] != "eeg"}
    if types:
        raw.set_channel_types(types)
    raw.pick("eeg")
    positions = raw.get_montage() is not None
    if not positions and len(known) >= 3:
        raw.set_montage(montage, on_missing="ignore")
        positions = True
    return raw, positions


REGIONS = {"central": ("FC", "C", "CP"), "posterior": ("P", "PO", "O"), "parietal": ("CP", "P", "PO"), "frontal": ("FP", "AF", "F")}


def pick(raw, picks):
    """Keep the channels asked for: all, a region (central, posterior, parietal, frontal), or names separated by commas."""
    import re
    if picks == "all":
        return raw
    if picks in REGIONS:
        names = [n for n in raw.ch_names if (m := re.match(r"^([A-Za-z]+)", n)) and m.group(1).upper() in REGIONS[picks]]
    else:
        wanted = {p.strip().lower() for p in picks.split(",")}
        names = [n for n in raw.ch_names if n.lower() in wanted]
    if len(names) < (1 if picks not in REGIONS else 2):
        raise SystemExit(f"no channel for --picks {picks}; channels: {raw.ch_names}")
    return raw.pick(names)


def recorded(raw):
    """When the recording was made, as the file says (ISO text), or None: what a comparison over time is ordered by."""
    date = raw.info.get("meas_date")
    return date.isoformat(timespec="seconds") if date is not None else None


def chance_threshold(n_trials, n_classes, alpha=0.05):
    """The accuracy a classifier guessing at random stays under (1 - alpha) of the time, for this many trials."""
    from scipy.stats import binom
    return float(binom.ppf(1 - alpha, n_trials, 1.0 / n_classes) / n_trials)
