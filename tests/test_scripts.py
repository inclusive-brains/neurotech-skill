"""The OBI1 NeuroAI skill: its scripts run on recordings made for the test, and its text points at files that exist."""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SKILL = Path(__file__).parent.parent / "obi1-neuroai"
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
        assert re.search(r"^name: obi1-neuroai$", head, re.M)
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


class TestDashboard:
    """Every analysis written with --out comes back on one page."""

    def test_each_script_rebuilds_the_page_of_its_study(self, tmp_path):
        pytest.importorskip("pyriemann")
        study, files = tmp_path / "study", [recording(tmp_path / f"s{k}_raw.fif", seed=k) for k in range(2)]
        seen = run("inspect_recording.py", files[0], "--out", study / "file")
        look = run("eeg_report.py", files[0], "--out", study / "eeg", "--no-html")
        scores = run("decode.py", *files, "--classes", "left,right", "--out", study / "decoding")
        page = study / "dashboard.html"
        assert seen["dashboard"] == look["dashboard"] == scores["dashboard"] == str(page.resolve())
        assert [seen["kind"], look["kind"], scores["kind"]] == ["inspect", "eeg", "decoding"] and "decode.py" in scores["command"]
        assert len(look["spectrum"]["freqs_hz"]) == len(look["spectrum"]["db"]) > 50
        text = page.read_text()
        data = json.loads(text.split('<script id="data" type="application/json">')[1].split("</script>")[0].replace("<\\/", "</"))
        assert [card["kind"] for card in data["cards"]] == ["decoding", "eeg", "inspect"]           # the latest first
        assert data["cards"][0]["data"]["scores"]["riemann"]["accuracy"] == scores["scores"]["riemann"]["accuracy"]
        assert data["cards"][0]["source"] == "decoding/decoding.json"
        assert 'alt="Inclusive Brains"' in text and "data:image/png;base64," in text
        # one file, nothing fetched: the only address in it is the name of the SVG format
        assert set(re.findall(r"https?://[^\s\"'<>)]+", text)) == {"http://www.w3.org/2000/svg"}

    def test_title_is_kept_and_text_from_files_cannot_break_the_page(self, tmp_path):
        study = tmp_path / "study"
        (study / "x").mkdir(parents=True)
        (study / "x" / "inspect.json").write_text(json.dumps({"kind": "inspect", "file": "</script><script>alert(1)</script>.edf", "warnings": []}))
        (study / "x" / "other.json").write_text(json.dumps({"kind": "something else"}))
        (study / "x" / "broken.json").write_text("{not json")
        out = run("dashboard.py", study, "--title", "Pilot <1>")
        assert out["analyses"] == 1 and out["kinds"] == ["inspect"]
        text = (study / "dashboard.html").read_text()
        assert "<title>Pilot &lt;1&gt; · Inclusive Brains Lab</title>" in text and "</script><script>alert(1)" not in text
        run("dashboard.py", study)                                         # rebuilt without a title, as the scripts do
        assert '"title": "Pilot <1>"' in (study / "dashboard.html").read_text()

    def test_heart_result_is_a_heart_card(self, tmp_path):
        pytest.importorskip("neurokit2")
        import pandas as pd
        t = np.arange(40 * 250) / 250
        beats = np.arange(0.5, 40, 0.9)
        pd.DataFrame({"ECG": sum(np.exp(-0.5 * ((t - b) / 0.012) ** 2) for b in beats)}).to_csv(tmp_path / "e.csv", index=False)
        out = run("heart.py", tmp_path / "e.csv", "--channel", "ECG", "--kind", "ecg", "--rate", 250, "--out", tmp_path / "study" / "heart")
        assert out["kind"] == "heart" and out["signal"] == "ecg" and len(out["intervals"]["ms"]) == len(out["intervals"]["t_s"]) > 20
        assert '"kind": "heart"' in (tmp_path / "study" / "dashboard.html").read_text()


def oddball(path, effect=9.0, seed=0, n=150):
    """An oddball recording: every stimulus gives a small early dip, targets also a bump at 380 ms, largest at Pz."""
    rng = np.random.default_rng(seed)
    names, rate = ["Fz", "Cz", "Pz", "P3", "P4", "Oz"], 250
    t = np.arange(int((n * 1.15 + 4) * rate)) / rate
    data = rng.normal(0, 8, (len(names), len(t)))
    onsets, labels = [], []
    for k in range(n):
        onset, label = 2.0 + k * 1.15, "target" if k % 5 == 4 else "standard"
        for channel, gain in ((2, 1.0), (3, 0.7), (4, 0.7), (1, 0.5)):
            data[channel] += -3 * gain * np.exp(-0.5 * ((t - onset - 0.1) / 0.03) ** 2)
            if label == "target":
                data[channel] += effect * gain * np.exp(-0.5 * ((t - onset - 0.38) / 0.07) ** 2)
        onsets.append(onset); labels.append(label)
    raw = mne.io.RawArray(data * 1e-6, mne.create_info(names, rate, "eeg"), verbose="error")
    raw.set_annotations(mne.Annotations(onsets, [0] * n, labels))
    raw.save(path, overwrite=True, verbose="error")
    return path


class TestEvokedResponses:

    def test_a_p300_is_found_where_it_is(self, tmp_path):
        out = run("erp.py", oddball(tmp_path / "o_raw.fif"), "--events", "target,standard", "--picks", "Pz", "--out", tmp_path / "study" / "erp")
        assert out["kind"] == "erp" and out["channels"] == ["Pz"] and out["filter"] == "zero-phase"
        assert out["conditions"]["target"]["trials"] == 30 and out["conditions"]["standard"]["trials"] == 120
        assert len(out["times_ms"]) == len(out["conditions"]["target"]["mean_uv"]) == len(out["difference"]["uv"])
        assert 330 <= out["difference"]["largest"]["ms"] <= 430 and out["difference"]["largest"]["uv"] > 5
        clusters = out["difference"]["clusters_p05"]
        assert len(clusters) == 1 and clusters[0]["from_ms"] < 380 < clusters[0]["to_ms"] and clusters[0]["p"] < 0.01
        assert any("chosen before the analysis" in note for note in out["notes"])
        assert '"kind": "erp"' in (tmp_path / "study" / "dashboard.html").read_text()

    def test_no_difference_is_said_plainly(self, tmp_path):
        out = run("erp.py", oddball(tmp_path / "o_raw.fif", effect=0.0), "--events", "target,standard", "--picks", "Pz")
        assert out["difference"]["clusters_p05"] == [] and any("no difference found" in note for note in out["notes"])

    def test_few_trials_are_flagged_and_the_site_must_be_chosen(self, tmp_path):
        path = oddball(tmp_path / "o_raw.fif", n=60)
        assert any("12 trials of 'target'" in note for note in run("erp.py", path, "--events", "target,standard", "--picks", "parietal")["notes"])
        done = subprocess.run([sys.executable, str(SCRIPTS / "erp.py"), str(path), "--events", "target,standard"], capture_output=True, text=True)
        assert done.returncode != 0 and "--picks" in done.stderr


class TestCleaning:

    def dirty(self, path, channels, seconds=64):
        rng = np.random.default_rng(1)
        rate = 200
        t = np.arange(seconds * rate) / rate
        # Scalp channels see the same sources: neighbours resemble one another, which is what a bad one is judged against
        sources = rng.normal(0, 8, (4, len(t)))
        mixing = rng.uniform(0.4, 1.0, (len(channels), 4))
        data = mixing @ sources + rng.normal(0, 3, (len(channels), len(t))) + 6 * np.sin(2 * np.pi * 50 * t)   # and mains everywhere
        for k, name in enumerate(channels):
            if name[0] in "PO":
                data[k] += 12 * np.sin(2 * np.pi * 10 * t + k)
            if name.startswith("Fp"):
                for at in np.arange(2.0, seconds, 3.3):
                    data[k] += 150 * np.exp(-0.5 * ((t - at) / 0.08) ** 2)                               # blinks
        data[channels.index("T7")] = rng.normal(0, 90, len(t))                                            # one electrode came loose
        mne.io.RawArray(data * 1e-6, mne.create_info(channels, rate, "eeg"), verbose="error").save(path, overwrite=True, verbose="error")
        return path

    def test_mains_and_the_loose_electrode(self, tmp_path):
        channels = ["Fp1", "Fp2", "F3", "Fz", "F4", "T7", "C3", "Cz", "C4", "T8", "P3", "Pz", "P4", "O1", "O2", "F7", "F8", "P7", "P8", "Oz"]
        out = run("clean.py", self.dirty(tmp_path / "d_raw.fif", channels), "--out", tmp_path / "study" / "clean", "--no-ica")
        assert out["kind"] == "clean" and out["mains_hz"] == 50.0 and "T7" in out["bad_channels"]["found"]
        assert out["bad_channels"]["rebuilt"] and out["ica"] is None
        freqs, before, after = out["before"]["spectrum"]["freqs_hz"], out["before"]["spectrum"]["db"], out["after"]["spectrum"]["db"]
        at50 = min(range(len(freqs)), key=lambda i: abs(freqs[i] - 50))
        assert before[at50] - after[at50] > 10                                       # the mains is gone
        cleaned = mne.io.read_raw(out["cleaned"], preload=True, verbose="error")
        assert cleaned.ch_names == channels and cleaned.get_data(picks=["T7"]).std() * 1e6 < 40      # rebuilt from its neighbours
        assert any("carries no information of its own" in note for note in out["notes"])

    def test_components_are_searched_when_the_recording_allows(self, tmp_path):
        pytest.importorskip("mne_icalabel")
        channels = ["Fp1", "Fp2", "F3", "Fz", "F4", "T7", "C3", "Cz", "C4", "T8", "P3", "Pz", "P4", "O1", "O2", "F7", "F8", "P7", "P8", "Oz"]
        out = run("clean.py", self.dirty(tmp_path / "d_raw.fif", channels), "--out", tmp_path / "c")
        assert out["ica"]["components"] >= 10 and sum(out["ica"]["labelled"].values()) == out["ica"]["components"]
        assert all(r["confidence"] > 0.8 for r in out["ica"]["removed"])
        assert out["frontal_range_uv"]["after"] <= out["frontal_range_uv"]["before"]

    def test_too_few_channels_for_components(self, tmp_path):
        out = run("clean.py", self.dirty(tmp_path / "d_raw.fif", ["Fp1", "Fp2", "T7", "T8", "Pz"]), "--out", tmp_path / "c")
        assert out["ica"] is None and any("cannot be separated" in note for note in out["notes"])


class TestOverTime:

    def study(self, tmp_path, dates):
        root = tmp_path / "study"
        for k, date in enumerate(dates):
            (root / f"eeg{k}").mkdir(parents=True)
            (root / f"eeg{k}" / "summary.json").write_text(json.dumps({
                "kind": "eeg", "file": f"/data/day{k}.edf", "recorded": date, "made": f"2026-01-0{k + 1}T10:00:00",
                "alpha_peak_hz": 9.5 + k, "alpha_peak_is_a_peak": True, "relative_band_power": {"alpha": 0.2 + 0.05 * k}}))
        run("dashboard.py", root)
        text = (root / "dashboard.html").read_text()
        return json.loads(text.split('<script id="data" type="application/json">')[1].split("</script>")[0].replace("<\\/", "</"))["trends"]

    def test_one_point_per_recording_in_the_order_they_were_made(self, tmp_path):
        trends = self.study(tmp_path, ["2025-03-01T09:00:00+00:00", "2025-01-01T09:00:00+00:00", "2025-02-01T09:00:00+00:00"])
        peak = next(t for t in trends if t["name"] == "Alpha peak")
        assert peak["dated_by_file"] and [p["what"] for p in peak["points"]] == ["day1.edf", "day2.edf", "day0.edf"]
        assert [p["value"] for p in peak["points"]] == [10.5, 11.5, 9.5] and peak["unit"] == "Hz"

    def test_files_sharing_one_date_are_ordered_by_their_analysis(self, tmp_path):
        trends = self.study(tmp_path, ["2009-08-12T16:15:00+00:00"] * 3)            # anonymised files often do
        peak = next(t for t in trends if t["name"] == "Alpha peak")
        assert not peak["dated_by_file"] and [p["what"] for p in peak["points"]] == ["day0.edf", "day1.edf", "day2.edf"]

    def test_one_recording_makes_no_trend(self, tmp_path):
        assert self.study(tmp_path, ["2025-01-01T09:00:00+00:00"]) == []


class TestProbe:

    def test_classes_are_checked_before_any_model_is_fetched(self, tmp_path):
        pytest.importorskip("pyriemann")
        assert "needs two of the classes" in run("probe.py", recording(tmp_path / "s_raw.fif"), "--classes", "up,down", expect=1)

    def test_a_pretrained_model_next_to_the_classical_decoder(self, tmp_path):
        pytest.importorskip("braindecode")       # and its weights, 20 MB from Hugging Face on first use
        files = [recording(tmp_path / f"s{k}_raw.fif", seed=k) for k in range(2)]
        out = run("probe.py", *files, "--classes", "left,right", "--tmin", "0.3", "--tmax", "2.3", "--out", tmp_path / "study" / "probe")
        assert out["kind"] == "probe" and out["model"]["licence"] == "BSD-3-Clause" and out["model"]["commercial_use"]
        assert set(out["scores"]) == {"pretrained", "riemann"} and out["scores"]["riemann"]["accuracy"] > 0.75
        assert out["embedding_size"] == 10 * 200 and out["verdict"] in (
            "the pretrained model does better", "the classical decoder does better", "no difference between the two beyond what repeating the analysis changes")
