"""Experiments: the trial lists obey their rules, and a session records its markers where they happened."""

import csv
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

SKILL = Path(__file__).parent.parent / "obi1-neuroai"
SCRIPTS = SKILL / "scripts"


def make(tmp_path, paradigm, *args):
    out = tmp_path / paradigm
    done = subprocess.run([sys.executable, str(SCRIPTS / "new_experiment.py"), paradigm, "--out", str(out), "--no-download", *map(str, args)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout), json.loads((out / "design.json").read_text()), out


def markers(design):
    return [s["marker"] for s in design["steps"] if s.get("marker")]


class TestDesigns:

    def test_oddball(self, tmp_path):
        summary, design, out = make(tmp_path, "oddball", "--trials", 200, "--target-share", 0.2)
        order = [m for m in markers(design) if m in ("standard", "target")]
        assert len(order) == 200 and order.count("target") == 40 and summary["markers"] == {"standard": 160, "target": 40}
        positions = [i for i, m in enumerate(order) if m == "target"]
        assert positions[0] >= 2 and min(np.diff(positions)) >= 3          # two standards at least before each target
        stimuli = [s for s in design["steps"] if s["kind"] == "stimulus"]
        assert all((s["correct_key"] == " ") == (s["marker"] == "target") for s in stimuli)
        gaps = [s for s in design["steps"] if s["kind"] == "gap"]
        assert all(s["answers"] == "previous" and 700 <= s["ms"] <= 1100 for s in gaps) and len({s["ms"] for s in gaps}) > 20
        assert (out / "index.html").exists() and (out / "runner.js").exists() and "unpkg.com" in summary["engine"]

    def test_too_many_targets_is_refused(self, tmp_path):
        done = subprocess.run([sys.executable, str(SCRIPTS / "new_experiment.py"), "oddball", "--out", str(tmp_path / "x"), "--no-download",
                               "--target-share", "0.5"], capture_output=True, text=True)
        assert done.returncode != 0 and "two standards" in done.stderr

    def test_few_targets_are_flagged(self, tmp_path):
        summary, _, _ = make(tmp_path, "oddball", "--trials", 60)
        assert any("12 targets" in note for note in summary["notes"])

    def test_motor_imagery_is_balanced_within_each_run_and_central(self, tmp_path):
        summary, design, _ = make(tmp_path, "motor-imagery", "--trials-per-class", 20, "--runs", 4)
        cues = [s for s in design["steps"] if s["kind"] == "cue"]
        assert summary["markers"] == {"left": 20, "right": 20}
        for run in range(1, 5):
            sides = [s["marker"] for s in cues if s["run"] == run]
            assert sides.count("left") == sides.count("right") == 5
        assert [s["marker"] for s in cues] != ["left", "right"] * 20      # shuffled, not alternating
        import itertools
        for run in range(1, 5):                                            # never the same side more than three times in a row
            assert max(len(list(g)) for _, g in itertools.groupby(s["marker"] for s in cues if s["run"] == run)) <= 3
        assert all("margin:auto" not in s["html"] and "text-align:left" not in s["html"] for s in cues)   # one arrow, where the cross was
        assert len({s["ms"] for s in design["steps"] if s["kind"] == "rest"}) > 5
        assert "--tmin 0.5" in summary["analysis"] and any("20 trials per class" in note for note in summary["notes"])

    def test_movement_control_says_so(self, tmp_path):
        summary, design, _ = make(tmp_path, "motor-imagery", "--movement")
        assert "really open and close" in design["steps"][0]["html"] and any("a control" in note for note in summary["notes"])
        assert "really" not in make(tmp_path / "i", "motor-imagery")[1]["steps"][0]["html"]

    def test_nback_targets_repeat_the_letter_n_back(self, tmp_path):
        _, design, _ = make(tmp_path, "nback", "--levels", "1,2", "--blocks-per-level", 1, "--trials-per-block", 60)
        letters, level = [], None
        for step in design["steps"]:
            if step["kind"] == "load":
                letters, level = [], int(step["marker"][6])
            elif step["kind"] == "stimulus":
                letter = step["html"].split(">")[1][0]
                repeats = len(letters) >= level and letters[-level] == letter
                assert repeats == step["marker"].endswith("_target") == (step["correct_key"] == " ")
                letters.append(letter)
        assert sum(m.endswith("_target") for m in markers(design)) >= 10

    def test_resting(self, tmp_path):
        summary, design, _ = make(tmp_path, "resting", "--blocks", 4, "--block-seconds", 30)
        assert [m for m in markers(design) if m.startswith("eyes")] == ["eyes_open", "eyes_closed"] * 2
        closed = [s for s in design["steps"] if s.get("marker") == "eyes_closed"]
        assert all(s["tone_at_end"] and s["ms"] == 30000 for s in closed)        # eyes are shut: a tone ends the block
        assert summary["duration_min_without_breaks"] == pytest.approx(2.0, abs=0.1) and any("rough" in n for n in summary["notes"])

    def test_the_seed_decides_the_order(self, tmp_path):
        one = make(tmp_path / "a", "motor-imagery", "--seed", 7)[1]
        same = make(tmp_path / "b", "motor-imagery", "--seed", 7)[1]
        other = make(tmp_path / "c", "motor-imagery", "--seed", 8)[1]
        assert one["steps"] == same["steps"] and markers(one) != markers(other)

    def test_the_page_draws_nothing_at_random(self):
        runner = (SKILL / "assets" / "experiment" / "runner.js").read_text()
        assert "Math.random" not in runner and "randomization" not in runner


class TestPlanTrials:

    def run(self, *args):
        return json.loads(subprocess.run([sys.executable, str(SCRIPTS / "plan_trials.py"), *map(str, args)], capture_output=True, text=True).stdout)

    def test_what_sixty_trials_can_show(self):
        out = self.run("--classes", 2, "--trials", 60)["with_trials"]
        assert out["correct_needed"] == 37                                      # 36 of 60 is still within guessing
        power = out["power_if_true_accuracy_is"]
        assert power["0.60"] < 0.5 and power["0.70"] > 0.9

    def test_weaker_effects_need_more_trials(self):
        needed = self.run("--classes", 2)["trials_needed"]
        totals = [needed[a]["total"] for a in ("0.60", "0.65", "0.70", "0.80")]
        assert totals == sorted(totals, reverse=True) and totals[0] > 100 and all(t % 2 == 0 for t in totals)

    def test_chance_or_below_cannot_be_shown(self):
        assert self.run("--classes", 4, "--accuracy", 0.25)["trials_needed"]["0.25"] is None


def lsl():
    """pylsl, or skip: it raises RuntimeError, not ImportError, when its native library is missing."""
    try:
        import pylsl
        return pylsl
    except (ImportError, RuntimeError, OSError) as error:
        pytest.skip(f"no Lab Streaming Layer here: {error}")


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def post(port, path, body):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(request, timeout=5).status


def start(out, port, *args):
    process = subprocess.Popen([sys.executable, str(SCRIPTS / "run_experiment.py"), str(out), "--participant", "T 01/x", "--no-browser",
                                "--port", str(port), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=SCRIPTS)
    for _ in range(150):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/design.json", timeout=1)
            return process
        except OSError:
            time.sleep(0.2)
    process.kill()
    raise AssertionError(process.stdout.read()[-800:])


class TestSession:

    def test_markers_answers_and_summary_are_saved(self, tmp_path):
        _, _, out = make(tmp_path, "oddball", "--trials", 30)
        port = free_port()
        process = start(out, port)
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/index.html", timeout=5).status == 200
        post(port, "/session", {"design": "oddball", "seed": 1, "refresh_hz": 60, "fast": 1})
        t0 = time.perf_counter()
        for k, label in enumerate(["standard", "standard", "target", "response", "standard", "target"]):
            time.sleep(0.05)
            post(port, "/marker", {"label": label, "t_page_ms": (time.perf_counter() - t0) * 1000, "step": k,
                                   **({"hidden": True} if k == 4 else {}), **({"windowed": True} if k < 2 else {})})
        post(port, "/data", {"outcome": "finished", "behaviour_csv": "step,correct\n1,true\n", "all_json": "[]", "markers": []})
        output, _ = process.communicate(timeout=20)
        summary = json.loads(output[output.index("{\n"):])
        folder = Path(summary["folder"])
        assert folder.parent == out / "data" and folder.name.startswith("T01x_")          # a code safe as a folder name
        assert summary["marker_counts"] == {"standard": 3, "target": 2, "response": 1} and summary["outcome"] == "finished"
        assert summary["marker_transport"]["jitter_ms"] < 20
        notes = " ".join(summary["notes"])
        assert "60 Hz" in notes and "1 markers were sent while the page was not in front" in notes and "2 stimuli were shown while the page was not full screen" in notes
        rows = list(csv.DictReader(open(folder / "events.csv")))
        assert [r["label"] for r in rows][:3] == ["standard", "standard", "target"]
        clocks = [float(r["clock_s"]) for r in rows]
        assert clocks == sorted(clocks) and (folder / "behaviour.csv").read_text().startswith("step,correct")

    def test_server_listens_on_this_machine_only_and_refuses_unknown_posts(self, tmp_path):
        _, _, out = make(tmp_path, "resting")
        port = free_port()
        process = start(out, port)
        try:
            assert "127.0.0.1" in (SCRIPTS / "run_experiment.py").read_text().split("ThreadingHTTPServer((")[1][:20]
            with pytest.raises(urllib.error.HTTPError):
                post(port, "/elsewhere", {})
        finally:
            process.kill()

    def test_a_folder_without_a_design_is_refused(self, tmp_path):
        done = subprocess.run([sys.executable, str(SCRIPTS / "run_experiment.py"), str(tmp_path), "--participant", "x", "--no-browser"],
                              capture_output=True, text=True)
        assert done.returncode != 0 and "new_experiment.py" in done.stderr


class TestRecording:
    """With a headset on Lab Streaming Layer (here a made-up one), the recording holds each marker where it happened."""

    def test_a_marker_sits_on_the_sample_it_was_sent_with(self, tmp_path):
        pylsl = lsl()
        mne = pytest.importorskip("mne")
        names = ["C3", "Cz", "C4", "Oz"]
        info = pylsl.StreamInfo("TestHeadset", "EEG", len(names), 250, "float32", "obi1-neuroai-test-eeg")
        channels = info.desc().append_child("channels")
        for name in names:
            channel = channels.append_child("channel")
            channel.append_child_value("label", name)
            channel.append_child_value("unit", "microvolts")
        outlet = pylsl.StreamOutlet(info, chunk_size=10)
        state = {"run": True, "start": pylsl.local_clock(), "spikes": set()}

        def headset():        # 10 uV of noise, sent in bursts as devices do; a 500 uV spike on Cz in the samples asked for
            rng, sent = np.random.default_rng(0), 0
            while state["run"]:
                due = int((pylsl.local_clock() - state["start"]) * 250) - sent
                if due > 0:
                    chunk = rng.normal(0, 10, (due, len(names)))
                    for index in range(sent, sent + due):
                        if index in state["spikes"]:
                            chunk[index - sent, 1] += 500.0
                    outlet.push_chunk(chunk.astype("float32").tolist())
                    sent += due
                time.sleep(0.02)

        thread = threading.Thread(target=headset, daemon=True)
        thread.start()
        _, _, out = make(tmp_path, "motor-imagery")
        port = free_port()
        try:
            process = start(out, port, "--record", "--stream-name", "TestHeadset")
        except AssertionError as error:
            state["run"] = False
            pytest.skip(f"no Lab Streaming Layer on this machine: {str(error)[-200:]}")
        time.sleep(1.5)
        for k in range(6):
            # the sample being taken now gets the spike, and the marker leaves at once: they are the same instant
            state["spikes"].add(int(round((pylsl.local_clock() - state["start"]) * 250)) + 1)
            post(port, "/marker", {"label": ("left", "right")[k % 2], "t_page_ms": k * 700.0, "step": k})
            time.sleep(0.7)
        post(port, "/data", {"outcome": "finished", "behaviour_csv": "", "all_json": "[]", "markers": []})
        output, _ = process.communicate(timeout=30)
        state["run"] = False
        summary = json.loads(output[output.index("{\n"):])
        raw = mne.io.read_raw(summary["recording"], preload=True, verbose="error")
        assert raw.ch_names == names and raw.info["sfreq"] == 250
        assert list(raw.annotations.description) == ["left", "right"] * 3
        cz = raw.get_data(picks=["Cz"])[0] * 1e6
        assert 5 < np.median(np.abs(cz)) < 20                                   # microvolts, read from the stream
        spikes = np.flatnonzero(cz > 250) / 250.0
        assert len(spikes) == 6
        apart = spikes - raw.annotations.onset                                  # the marker takes a few ms to reach the recorder
        print("marker to sample, ms:", np.round(apart * 1000, 1).tolist())
        assert np.all(np.abs(apart) < 0.015), apart


class TestXDF:

    def test_signal_and_markers_become_one_recording(self, tmp_path, monkeypatch):
        mne = pytest.importorskip("mne")
        sys.path.insert(0, str(SCRIPTS))
        try:
            import types

            import _signals
            rate, n = 200.0, 2000
            fake = types.SimpleNamespace(load_xdf=lambda path: ([
                {"info": {"name": ["Markers"], "type": ["Markers"], "nominal_srate": ["0"]},
                 "time_series": [["left"], ["right"], ["late"]], "time_stamps": np.array([1002.0, 1005.5, 1100.0])},
                {"info": {"name": ["Cap"], "type": ["EEG"], "nominal_srate": [str(rate)],
                          "desc": [{"channels": [{"channel": [{"label": ["C3"], "unit": ["microvolts"]}, {"label": ["C4"], "unit": ["microvolts"]}]}]}]},
                 "time_series": np.random.default_rng(0).normal(0, 10, (n, 2)), "time_stamps": 1000.0 + np.arange(n) / rate},
            ], {}))
            monkeypatch.setitem(sys.modules, "pyxdf", fake)
            (tmp_path / "s.xdf").write_bytes(b"")
            raw = _signals.load_raw(tmp_path / "s.xdf")
            assert raw.ch_names == ["C3", "C4"] and raw.info["sfreq"] == rate
            assert list(raw.annotations.description) == ["left", "right"]         # the third is after the signal ended
            assert np.allclose(raw.annotations.onset, [2.0, 5.5])
            assert 5 < raw.get_data().std() * 1e6 < 20
        finally:
            sys.path.remove(str(SCRIPTS))


class TestUnnamedStream:
    """Many headsets' software sends channels without names (the OpenBCI GUI does): the person gives them."""

    def record(self, tmp_path, pylsl, *args):
        outlet = pylsl.StreamOutlet(pylsl.StreamInfo("Bare", "EEG", 3, 100, "float32", "obi1-neuroai-test-bare"), chunk_size=5)
        state = {"run": True}

        def headset():
            rng, start, sent = np.random.default_rng(0), pylsl.local_clock(), 0
            while state["run"]:
                due = int((pylsl.local_clock() - start) * 100) - sent
                if due > 0:
                    outlet.push_chunk(rng.normal(0, 10, (due, 3)).astype("float32").tolist())
                    sent += due
                time.sleep(0.02)

        threading.Thread(target=headset, daemon=True).start()
        _, _, out = make(tmp_path, "resting")
        port = free_port()
        try:
            process = start(out, port, "--record", "--stream-name", "Bare", *args)
        except AssertionError as error:
            state["run"] = False
            pytest.skip(f"no Lab Streaming Layer on this machine: {str(error)[-200:]}")
        time.sleep(1.0)
        post(port, "/marker", {"label": "eyes_open", "t_page_ms": 0.0, "step": 0})
        time.sleep(0.5)
        post(port, "/data", {"outcome": "finished", "behaviour_csv": "", "all_json": "[]", "markers": []})
        output, _ = process.communicate(timeout=30)
        state["run"] = False
        return json.loads(output[output.index("{\n"):])

    def test_names_given_on_the_command_line(self, tmp_path):
        pylsl = lsl()
        mne = pytest.importorskip("mne")
        summary = self.record(tmp_path, pylsl, "--channels", "C3, Cz ,C4")
        raw = mne.io.read_raw(summary["recording"], verbose="error")
        assert raw.ch_names == ["C3", "Cz", "C4"] and raw.get_montage() is not None
        notes = " ".join(summary["notes"])
        assert "does not name its channels" not in notes and "does not say its unit" in notes

    def test_without_names_the_person_is_told(self, tmp_path):
        pylsl = lsl()
        mne = pytest.importorskip("mne")
        summary = self.record(tmp_path, pylsl)
        assert mne.io.read_raw(summary["recording"], verbose="error").ch_names == ["ch1", "ch2", "ch3"]
        assert any("does not name its channels" in note and "--channels" in note for note in summary["notes"])
