#!/usr/bin/env python3
"""One page for everything that was analysed in a folder: the Inclusive Brains Lab dashboard.

    python dashboard.py FOLDER [--title "Study name"] [--open]

Every script run with --out writes its result as JSON and rebuilds dashboard.html in the
folder above: the page comes back after each analysis, with the new result on top. Run this
by hand to build it for another folder or to open it. The page is one file, with nothing
loaded from a network, and it holds results only: the recordings stay where they are.
"""

import argparse
import base64
import csv
import html
import json
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "dashboard"
KINDS = ("inspect", "eeg", "decoding", "heart", "benchmark", "session")
SKIP = {"vendor", "node_modules", "__pycache__", "site-packages", ".git", ".venv", "venv"}
DEPTH, LARGEST, MOST = 4, 2_000_000, 60


def _behaviour(folder):
    """Share of scored trials answered correctly in an experiment session, and the mean time to answer."""
    path = folder / "behaviour.csv"
    if not path.exists():
        return None
    with open(path, newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("correct") in ("true", "false")]
    if not rows:
        return None
    times = [float(row["rt"]) for row in rows if row.get("correct") == "true" and row.get("rt") not in (None, "", "null")]
    return {"trials": len(rows), "accuracy": sum(row["correct"] == "true" for row in rows) / len(rows),
            "mean_rt_ms": sum(times) / len(times) if times else None}


def collect(root):
    """The results found under `root`, most recent first."""
    cards = []
    stack = [(root, 0)]
    while stack:
        folder, depth = stack.pop()
        try:
            entries = sorted(folder.iterdir())
        except OSError:
            continue
        for path in entries:
            if path.name.startswith(".") or path.name in SKIP:
                continue
            if path.is_dir():
                if depth < DEPTH:
                    stack.append((path, depth + 1))
            elif path.suffix == ".json" and path.stat().st_size < LARGEST:
                try:
                    data = json.loads(path.read_text())
                except (ValueError, OSError):
                    continue
                if isinstance(data, dict) and data.get("kind") in KINDS:
                    if data["kind"] == "session":
                        data["behaviour"] = _behaviour(path.parent)
                    moment = path.stat().st_mtime
                    cards.append({"kind": data["kind"], "data": data, "moment": moment, "source": str(path.relative_to(root)),
                                  "when": datetime.fromtimestamp(moment).strftime("%d %b %Y, %H:%M")})
    cards.sort(key=lambda card: -card["moment"])
    return cards[:MOST]


def _versions():
    import importlib.metadata as metadata
    found = []
    for name in ("mne", "neurokit2", "pyriemann", "scikit-learn", "moabb", "braindecode"):
        try:
            found.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    return "Libraries: " + ", ".join(found) + "." if found else ""


def build(root, title=None):
    """Write root/dashboard.html from the results under root. Returns its path."""
    root = Path(root).resolve()
    named = root / "dashboard.json"           # the title given once is kept for every later rebuild
    if title:
        named.write_text(json.dumps({"title": title}))
    elif named.exists():
        title = json.loads(named.read_text()).get("title")
    data = {"title": title or root.name, "updated": datetime.now().strftime("%d %b %Y, %H:%M"), "cards": collect(root), "versions": _versions()}
    logo = "data:image/png;base64," + base64.b64encode((ASSETS / "logo.png").read_bytes()).decode()
    page = (ASSETS / "template.html").read_text()
    page = page.replace("__TITLE__", html.escape(f"{data['title']} · Inclusive Brains Lab")).replace("__LOGO__", logo)
    page = page.replace("__DATA__", json.dumps(data, allow_nan=False, default=str).replace("</", "<\\/"))
    out = root / "dashboard.html"
    out.write_text(page)
    return out


def refresh(folder, root=None):
    """Rebuild the dashboard after a script wrote into `folder`: in the folder above it, unless `root` says where.
    An analysis never fails because its page could not be written."""
    try:
        return build(root or Path(folder).resolve().parent)
    except Exception as error:  # noqa: BLE001
        print(f"dashboard not updated: {error}", file=sys.stderr)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder")
    parser.add_argument("--title")
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    args = parser.parse_args()
    if not Path(args.folder).is_dir():
        sys.exit(f"no such folder: {args.folder}")
    out = build(args.folder, args.title)
    cards = collect(Path(args.folder).resolve())
    print(json.dumps({"dashboard": str(out), "analyses": len(cards), "kinds": sorted({card["kind"] for card in cards})}, indent=2))
    if args.open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
