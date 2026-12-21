"""The neurotech skill: its scripts run on recordings made for the test, and its text points at files that exist."""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SKILL = Path(__file__).parent.parent / "neurotech"
SCRIPTS = SKILL / "scripts"
mne = pytest.importorskip("mne")


def run(script, *args, expect=0):
    done = subprocess.run([sys.executable, "-W", "ignore", str(SCRIPTS / script), *map(str, args)],
                          capture_output=True, text=True, cwd=SCRIPTS)
    assert done.returncode == expect, done.stderr[-600:] or done.stdout[-600:]
    return json.loads(done.stdout) if expect == 0 else done.stderr + done.stdout


def recording(path, seconds=120, rate=200, scale=1e-6, mains=0.0, classes=("left", "right"), trials=20, seed=0):
    """EEG with a 10 Hz rhythm at the back; `right` trials have twice the 12-20 Hz power on C4. Saved as FIF."""
    rng = np.random.default_rng(seed)
    names = ["Fp1", "Fp2", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
    t = np.arange(seconds * rate) / rate
    data = rng.normal(0, 10, (len(names), len(t)))
    for k, name in enumerate(names):
        if name[0] in "PO":
            data[k] += 25 * np.sin(2 * np.pi * 10 * t + k)
        data[k] += mains * np.sin(2 * np.pi * 50 * t)
    onsets, labels = [], []
    for trial in range(trials * len(classes)):
        onset = 2.0 + trial * (seconds - 6) / (trials * len(classes))
        label = classes[trial % len(classes)]
        if label == classes[-1]:
            span = slice(int(onset * rate), int((onset + 2.5) * rate))
            data[4, span] += rng.normal(0, 14, span.stop - span.start) * np.sin(2 * np.pi * 16 * t[span])
        onsets.append(onset); labels.append(label)
    raw = mne.io.RawArray(data * scale, mne.create_info(names, rate, "eeg"), verbose="error")
    raw.set_annotations(mne.Annotations(onsets, [0] * len(onsets), labels))
    raw.save(path, overwrite=True, verbose="error")
    return path


class TestInspect:

    def test_recording(self, tmp_path):
        out = run("inspect_recording.py", recording(tmp_path / "s_raw.fif"))
        assert out["rate_hz"] == 200 and out["channels_by_kind"]["eeg"]["count"] == 10
        assert out["events"] == {"left": 20, "right": 20} and 5 < out["eeg_typical_amplitude_uv"] < 60
        assert any(p.startswith("decoding") for p in out["possible"])
        assert any("20 trials" in w for w in out["warnings"])            # few trials: chance is wide

    def test_wrong_unit_is_the_first_warning(self, tmp_path):
        out = run("inspect_recording.py", recording(tmp_path / "s_raw.fif", scale=1.0))   # microvolts written as volts
        assert "another unit" in out["warnings"][0]

    def test_table_with_and_without_a_time_column(self, tmp_path):
        import pandas as pd
        rows = 640
        frame = pd.DataFrame({"timestamp": np.arange(rows) / 64 * 1000, "BVP": np.zeros(rows), "EDA": np.ones(rows), "thing": np.ones(rows)})
        frame.to_csv(tmp_path / "wrist.csv", index=False)
        out = run("inspect_recording.py", tmp_path / "wrist.csv")
        assert out["rate_hz"] == pytest.approx(64, abs=0.5) and out["time_unit"] == "ms"
        assert set(out["channels_by_kind"]) == {"ppg", "eda", "unknown"}
        assert any("could not be identified" in w for w in out["warnings"])
        frame.drop(columns="timestamp").to_csv(tmp_path / "bare.csv", index=False)
        assert "never from a guess" in run("inspect_recording.py", tmp_path / "bare.csv")["note"]

    def test_missing_file(self, tmp_path):
        assert "no such file" in run("inspect_recording.py", tmp_path / "nothing.edf", expect=1)


class TestEEGReport:

    def test_summary(self, tmp_path):
        out = run("eeg_report.py", recording(tmp_path / "s_raw.fif", mains=30.0), "--out", tmp_path / "out", "--no-html")
        assert out["mains"]["present"] == "50 Hz" and any("notch" in note for note in out["notes"])
        assert out["alpha_peak_hz"] == pytest.approx(10, abs=0.5) and out["alpha_peak_is_a_peak"]
        assert out["has_positions"] and out["events"] == {"left": 20, "right": 20}
        assert sum(out["relative_band_power"].values()) == pytest.approx(1.0, abs=0.1)
        assert json.loads((tmp_path / "out" / "summary.json").read_text())["channels"] == 10

    def test_no_mains_no_claim(self, tmp_path):
        out = run("eeg_report.py", recording(tmp_path / "s_raw.fif"), "--out", tmp_path / "out", "--no-html")
        assert out["mains"]["present"] == "not visible"


class TestDecode:

    pytest.importorskip("pyriemann")

    def test_a_real_difference_is_found_and_carries_across_sessions(self, tmp_path):
        files = [recording(tmp_path / f"s{k}_raw.fif", seed=k) for k in range(2)]
        out = run("decode.py", *files, "--classes", "left,right", "--tmin", "0.3", "--tmax", "2.3")
        assert out["trials"] == {"left": 40, "right": 40} and out["filter"] == "causal"
        best = out["scores"]["riemann"]
        assert best["above_chance_threshold"] and best["accuracy"] > 0.75
        assert best["trained_on_other_sessions"]["accuracy"] > 0.7
        assert 0.55 < out["chance_threshold_p05"] < 0.65

    def test_no_difference_is_said_plainly(self, tmp_path):
        same = recording(tmp_path / "s_raw.fif")
        raw = mne.io.read_raw(same, preload=True, verbose="error")     # the same events, on noise that knows nothing of them
        raw._data[:] = np.random.default_rng(1).normal(0, 10e-6, raw._data.shape)
        raw.save(same, overwrite=True, verbose="error")
        out = run("decode.py", same, "--classes", "left,right")
        assert not any(score["above_chance_threshold"] for score in out["scores"].values())
        assert any("not distinguishable" in note for note in out["notes"])
        assert any("One session" in note for note in out["notes"])

    def test_early_window_is_flagged(self, tmp_path):
        out = run("decode.py", recording(tmp_path / "s_raw.fif"), "--classes", "left,right", "--tmin", "0", "--tmax", "2")
        assert any("response to the cue" in note for note in out["notes"])

    def test_unknown_class(self, tmp_path):
        assert "needs two of the classes" in run("decode.py", recording(tmp_path / "s_raw.fif"), "--classes", "up,down", expect=1)


class TestHeart:

    def test_one_column_and_openbci_style_tables_are_read(self, tmp_path):
        import pandas as pd
        (tmp_path / "one.csv").write_text("ECG\n" + "\n".join(str(v) for v in np.zeros(50)))
        (tmp_path / "board.txt").write_text("%OpenBCI Raw EXG Data\n%Sample Rate = 250 Hz\nSample Index, EXG Channel 0, EXG Channel 1\n0, 1.5, 2.5\n1, 1.6, 2.4\n")
        sys.path.insert(0, str(SCRIPTS))
        try:
            from _signals import read_table
            assert list(read_table(tmp_path / "one.csv").columns) == ["ECG"]
            assert len(read_table(tmp_path / "board.txt").columns) == 3
        finally:
            sys.path.remove(str(SCRIPTS))

    def _ecg(self, path, seconds, rate=250, bpm=66):
        import pandas as pd
        t = np.arange(int(seconds * rate)) / rate
        beats = np.arange(0.5, seconds, 60.0 / bpm) + np.random.default_rng(0).normal(0, 0.02, len(np.arange(0.5, seconds, 60.0 / bpm)))
        signal = sum(np.exp(-0.5 * ((t - b) / 0.012) ** 2) for b in beats) + np.random.default_rng(1).normal(0, 0.02, len(t))
        pd.DataFrame({"ECG": signal}).to_csv(path, index=False)
        return path

    def test_rate_and_what_the_duration_allows(self, tmp_path):
        pytest.importorskip("neurokit2")
        out = run("heart.py", self._ecg(tmp_path / "e.csv", 90), "--channel", "ECG", "--kind", "ecg", "--rate", 250, "--out", tmp_path / "h")
        assert out["heart_rate_bpm"]["mean"] == pytest.approx(66, abs=2)
        assert out["hrv_time"]["RMSSD"] > 0 and "hrv_frequency" not in out
        assert any("5 minutes" in note for note in out["notes"]) and (tmp_path / "h" / "heart.png").exists()
        short = run("heart.py", self._ecg(tmp_path / "s.csv", 30), "--channel", "ECG", "--kind", "ecg", "--rate", 250)
        assert "hrv_time" not in short and any("Under 60 s" in note for note in short["notes"])

    def test_a_table_needs_its_rate(self, tmp_path):
        assert "--rate" in run("heart.py", self._ecg(tmp_path / "e.csv", 20), "--channel", "ECG", "--kind", "ecg", expect=1)


class TestSkillText:

    text = (SKILL / "SKILL.md").read_text()

    def test_front_matter(self):
        head = self.text.split("---")[1]
        assert re.search(r"^name: neurotech$", head, re.M)
        assert 200 < len(re.search(r"^description: (.*)$", head, re.M).group(1)) <= 1024
        assert len(self.text.splitlines()) < 500

    def test_every_file_it_names_exists(self):
        everything = self.text + "".join(path.read_text() for path in (SKILL / "references").glob("*.md"))
        for name in set(re.findall(r"scripts/(\w+\.py)", everything)):
            assert (SCRIPTS / name).exists(), name
        for name in set(re.findall(r"references/([\w-]+\.md)", everything)) | set(re.findall(r"`([\w-]+\.md)`", everything)):
            assert (SKILL / "references" / name).exists(), name

    def test_environment_check_knows_the_libraries_of_the_routes(self):
        out = run("check_env.py")
        known = set(out["installed"]) | set(out["missing"])
        assert {"mne", "neurokit2", "pyriemann", "moabb", "braindecode", "universal-brain", "yasa", "autoreject", "pylsl", "pyxdf"} <= known
