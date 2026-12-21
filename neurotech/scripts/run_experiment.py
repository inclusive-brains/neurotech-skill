#!/usr/bin/env python3
"""Run an experiment made by new_experiment.py: serve its page, record its markers, and optionally the EEG.

    python run_experiment.py DIR --participant P01 [--record] [--stream-type EEG | --stream-name NAME] [--port 8765]

The page opens in the browser. Every marker it sends is written to events.csv and, when
pylsl is installed, sent on Lab Streaming Layer (stream "neurotech-markers", type Markers),
where LabRecorder or any other recorder picks it up with the signals.

With --record, this script also records one signal stream itself (the first of type EEG on
the network, or the one named) on the same clock as the markers, and writes
recording_raw.fif with the markers as annotations: a file the other scripts read directly.
Use LabRecorder instead when several devices must be recorded together.

Everything is saved in DIR/data/<participant>_<date>/. The server listens on this machine
only. Use a code for --participant, not a name.
"""

import argparse
import csv
import json
import sys
import threading
import time
import webbrowser
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Session:
    """What one run of the experiment produces."""

    def __init__(self, folder, outlet, clock):
        self.folder, self.outlet, self.clock = folder, outlet, clock
        self.markers = []            # (clock time, label, page time in ms, step)
        self.hidden = []             # markers sent while the page was not in front
        self.windowed = 0            # stimulus markers sent while the page was not full screen
        self.info = {}
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.events = open(folder / "events.csv", "w", newline="")
        self.writer = csv.writer(self.events)
        self.writer.writerow(["clock_s", "wall_time", "label", "page_ms", "step", "detail"])

    def marker(self, body):
        now = self.clock()
        label = str(body.get("label", ""))[:64]
        if self.outlet is not None:
            self.outlet.push_sample([label], now)
        detail = {k: v for k, v in body.items() if k not in ("label", "t_page_ms", "step")}
        with self.lock:
            self.markers.append((now, label, body.get("t_page_ms"), body.get("step")))
            if body.get("hidden"):
                self.hidden.append(label)
            self.windowed += bool(body.get("windowed")) and label not in ("message", "response")
            self.writer.writerow([f"{now:.6f}", datetime.now().isoformat(timespec="milliseconds"), label,
                                  body.get("t_page_ms"), body.get("step"), json.dumps(detail) if detail else ""])
            self.events.flush()

    def data(self, body):
        (self.folder / "behaviour.csv").write_text(body.get("behaviour_csv", ""))
        (self.folder / "trials.json").write_text(body.get("all_json", "[]"))
        self.info["outcome"] = body.get("outcome")
        self.done.set()

    def transport(self):
        """How steady the page-to-recorder path was: the spread of (clock - page time) over the markers, in ms."""
        import statistics
        offsets = [(t - page / 1000.0) * 1000.0 for t, _, page, _ in self.markers if isinstance(page, (int, float))]
        if len(offsets) < 5:
            return None
        middle = statistics.median(offsets)
        spread = statistics.median(abs(o - middle) for o in offsets) * 1.4826
        return {"markers": len(offsets), "jitter_ms": round(spread, 2), "worst_ms": round(max(abs(o - middle) for o in offsets), 2)}


class Handler(SimpleHTTPRequestHandler):
    session = None

    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > 50_000_000:
            self.send_error(413)
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self.send_error(400)
            return
        if self.path == "/marker":
            self.session.marker(body)
        elif self.path == "/session":
            self.session.info.update(body)
        elif self.path == "/data":
            self.session.data(body)
        else:
            self.send_error(404)
            return
        self.send_response(204)
        self.end_headers()


class Recorder(threading.Thread):
    """Pulls one Lab Streaming Layer stream into memory, with its timestamps on the local clock."""

    def __init__(self, pylsl, stream, names=None):
        super().__init__(daemon=True)
        self.pylsl, self.inlet = pylsl, pylsl.StreamInlet(stream, max_buflen=360)
        info = self.inlet.info()
        self.rate, self.name = info.nominal_srate(), info.name()
        self.labels, self.units = [], []
        channel = info.desc().child("channels").child("channel")
        while not channel.empty() and len(self.labels) < info.channel_count():
            self.labels.append(channel.child_value("label"))
            self.units.append(channel.child_value("unit").lower())
            channel = channel.next_sibling()
        self.named = bool(names) or any(self.labels)
        if names:
            if len(names) != info.channel_count():
                sys.exit(f"--channels gives {len(names)} names, the stream has {info.channel_count()} channels")
            self.labels = list(names)
        self.labels += [""] * (info.channel_count() - len(self.labels))
        self.labels = [label or f"ch{i + 1}" for i, label in enumerate(self.labels)]
        self.samples, self.stamps, self.running = [], [], True

    def run(self):
        offset, checked = self.inlet.time_correction(), time.time()
        while self.running:
            chunk, stamps = self.inlet.pull_chunk(timeout=0.2)
            if stamps:
                self.samples += chunk
                self.stamps += [s + offset for s in stamps]
            if time.time() - checked > 5:
                offset, checked = self.inlet.time_correction(), time.time()

    def save(self, path, markers):
        """An MNE recording with the markers as annotations. Returns notes for session.json."""
        import mne
        import numpy as np

        mne.set_log_level("error")
        notes = []
        data, stamps = np.asarray(self.samples, dtype=float).T, np.asarray(self.stamps)
        if data.size == 0:
            return ["No sample was received from the stream: nothing recorded."]
        rate = self.rate or float((len(stamps) - 1) / (stamps[-1] - stamps[0]))
        # Samples arrive in bursts: a regular grid fitted to their timestamps says when each was really taken
        slope, start = np.polyfit(np.arange(len(stamps)), stamps, 1)
        if abs(1.0 / slope - rate) / rate > 0.02:
            notes.append(f"The stream delivered {1.0 / slope:.2f} samples a second for a nominal {rate:g}: samples were lost, or the device's clock is off.")
        from _signals import UNITS
        unit = next((u for u in self.units if u), "")
        scale = UNITS.get(unit)
        if not self.named:
            notes.append("The stream does not name its channels: they are ch1, ch2... and nothing that needs a site (scalp maps, --picks central) "
                         "will work. Record with --channels, in the order of the headset's inputs.")
        if scale is None:
            scale = 1e-6
            notes.append("The stream does not say its unit: recorded as microvolts. Check the amplitude with inspect_recording.py.")
        raw = mne.io.RawArray(data * scale, mne.create_info(self.labels, rate, "eeg"))
        raw.set_montage("standard_1020", match_case=False, on_missing="ignore")
        kept = [(t - start, label) for t, label, _, _ in markers if 0 <= t - start <= raw.times[-1]]
        raw.set_annotations(mne.Annotations([t for t, _ in kept], [0.0] * len(kept), [label for _, label in kept]))
        if len(kept) < len(markers):
            notes.append(f"{len(markers) - len(kept)} markers fell outside the recorded signal and are only in events.csv.")
        raw.save(path, overwrite=True)
        return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("experiment", help="the folder new_experiment.py made")
    parser.add_argument("--participant", required=True, help="a code, not a name")
    parser.add_argument("--record", action="store_true", help="also record a signal stream from Lab Streaming Layer")
    parser.add_argument("--stream-type", default="EEG")
    parser.add_argument("--stream-name", help="needed when several streams share a type (the OpenBCI GUI can send three typed EEG)")
    parser.add_argument("--channels", help="the electrode site of each input, in order: C3,Cz,C4... for a stream that does not name them")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--fast", type=int, default=1, help="play it this many times faster: to rehearse, never to record")
    args = parser.parse_args()
    experiment = Path(args.experiment).resolve()
    if not (experiment / "design.json").exists():
        sys.exit(f"{experiment} holds no design.json: create the experiment with new_experiment.py")
    code = "".join(c for c in args.participant if c.isalnum() or c in "-_")[:40] or "participant"
    folder = experiment / "data" / f"{code}_{datetime.now():%Y%m%d-%H%M%S}"
    folder.mkdir(parents=True)

    try:
        import pylsl
    except (ImportError, RuntimeError, OSError):    # not installed, or installed without its native library
        pylsl = None
        if args.record:
            sys.exit("--record needs pylsl and its liblsl library: pip install pylsl")
    outlet, clock, recorder = None, time.monotonic, None
    if pylsl is not None:
        clock = pylsl.local_clock
        outlet = pylsl.StreamOutlet(pylsl.StreamInfo("neurotech-markers", "Markers", 1, 0, "string", f"neurotech-{code}"))
    if args.record:
        found = (pylsl.resolve_byprop("name", args.stream_name, timeout=8) if args.stream_name
                 else pylsl.resolve_byprop("type", args.stream_type, timeout=8))
        if not found:
            sys.exit(f"no stream {'named ' + args.stream_name if args.stream_name else 'of type ' + args.stream_type} on Lab Streaming Layer. "
                     "Start the headset's software and its LSL output first.")
        if len(found) > 1 and not args.stream_name:
            print(f"{len(found)} streams of type {args.stream_type}: recording the first, '{found[0].name()}'. Choose with --stream-name.", flush=True)
        recorder = Recorder(pylsl, found[0], [n.strip() for n in args.channels.split(",")] if args.channels else None)
        recorder.start()
        print(f"Recording '{recorder.name}': {len(recorder.labels)} channels at {recorder.rate:g} Hz", flush=True)

    session = Session(folder, outlet, clock)
    Handler.session = session
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(experiment)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}/index.html" + (f"?fast={args.fast}" if args.fast > 1 else "")
    print(f"Experiment at {url}\nSaving to {folder}\nCtrl-C stops it.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        while not session.done.wait(0.5):
            pass
        time.sleep(1.0)     # the last samples of the stream
    except KeyboardInterrupt:
        session.info["outcome"] = "interrupted"
    server.shutdown()
    session.events.close()

    summary = {"participant": code, "experiment": json.loads((experiment / "design.json").read_text())["paradigm"],
               "markers": len(session.markers), "lab_streaming_layer": outlet is not None, **session.info, "notes": []}
    counts = {}
    for _, label, _, _ in session.markers:
        counts[label] = counts.get(label, 0) + 1
    summary["marker_counts"] = counts
    transport = session.transport()
    if transport:
        summary["marker_transport"] = transport
        if transport["jitter_ms"] > 5:
            summary["notes"].append(f"Markers reached the recorder with {transport['jitter_ms']} ms of jitter: the machine was busy. Close other programs and run again for anything time-locked.")
    refresh = session.info.get("refresh_hz")
    if refresh:
        summary["notes"].append(f"Screen at about {refresh} Hz: a marker can lead the picture by up to {1000 / refresh:.0f} ms, plus the display's own delay.")
    else:
        summary["notes"].append("The screen's refresh rate could not be measured: the page was not in front when it opened.")
    if session.windowed and session.info.get("fast", 1) == 1:
        summary["notes"].append(f"{session.windowed} stimuli were shown while the page was not full screen: other windows and notifications could be seen.")
    hidden = sum(1 for row in session.hidden)
    if hidden:
        summary["notes"].append(f"{hidden} markers were sent while the page was not in front: the participant was not looking at the experiment then, and those trials are to be discarded.")
    if session.info.get("fast", 1) != 1:
        summary["notes"].append("Played fast: a rehearsal, not a recording to analyse.")
    if recorder is not None:
        recorder.running = False
        recorder.join(timeout=2)
        summary["notes"] += recorder.save(folder / "recording_raw.fif", session.markers)
        if (folder / "recording_raw.fif").exists():
            summary["recording"] = str(folder / "recording_raw.fif")
    summary["folder"] = str(folder)
    (folder / "session.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
