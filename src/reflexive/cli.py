"""`reflexive` opens the page. `reflexive run`, `runs` and `export` do the same work in a terminal."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import signal
import sys
import threading
import webbrowser
from pathlib import Path

from reflexive import configs
from reflexive.config import load
from reflexive.store import Store


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="reflexive", description="Post-training against a market that adapts.")
    parser.set_defaults(do=_page, port=8017, host="127.0.0.1", browser=True, folder=Path("runs"))
    commands = parser.add_subparsers(title="commands")

    page = commands.add_parser("page", help="open the page (the default)")
    page.add_argument("--port", type=int, default=8017)
    page.add_argument("--host", default="127.0.0.1", help="there is no login: prefer an SSH tunnel to another host")
    page.add_argument("--no-browser", dest="browser", action="store_false")
    page.set_defaults(do=_page)

    run = commands.add_parser("run", help="run the pipeline in this terminal")
    run.add_argument("config", help="fast, laptop, orders, fills, teacher, restart, twice, real, gpu, or a path to a TOML file")
    run.add_argument("--steps", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument("--stream", action="store_true", help=argparse.SUPPRESS)  # for runner.py
    run.set_defaults(do=_run)

    research = commands.add_parser("research", help="teach a model to name the next law of a real market")
    research.add_argument("--learner", choices=("words", "numbers"), default="words", help="the language model, or a small reader in its place")
    research.add_argument("--mixed", action="store_true", help="the lines of the notes in an order by lot, not the clearest one first")
    research.add_argument("--steps", type=int, default=320)
    research.add_argument("--seed", type=int, default=1)
    research.set_defaults(do=_research)

    runs = commands.add_parser("runs", help="list stored runs")
    runs.set_defaults(do=_runs)

    export = commands.add_parser("export", help="turn stored runs into a page for any web host, or one run into a file")
    export.add_argument("runs", type=int, nargs="+", metavar="run")
    export.add_argument("target", type=Path, help="a new folder, or a file that ends in .json or .json.gz")
    export.set_defaults(do=_export)

    for command in (page, run, research, runs, export):
        command.add_argument("--folder", type=Path, default=Path("runs"), help="where runs are stored")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # so that a log file shows progress too
    try:
        args.do(args)
    except (ValueError, OSError) as error:
        sys.exit(f"reflexive: {error}")


def _store(args) -> Store:
    return Store(args.folder / "reflexive.db")


def _page(args) -> None:
    import uvicorn

    from reflexive.runner import Runner
    from reflexive.server import LOCAL, create_app

    store = _store(args)
    runner = Runner(store, args.folder)
    hosts = () if args.host == "0.0.0.0" else (*LOCAL, args.host)
    address = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    print(f"Reflexive is at {address}. Ctrl+C ends it.")
    if args.browser:
        threading.Timer(0.8, webbrowser.open, [address]).start()
    try:
        uvicorn.run(create_app(store, runner, hosts), host=args.host, port=args.port, log_level="warning")
    finally:
        runner.close()


def _run(args) -> None:
    from reflexive.pipeline import Pipeline

    path = configs.find(args.config) or Path(args.config)
    config = load(path, steps=args.steps, seed=args.seed)
    if lacks := configs.missing(config):
        sys.exit(f"reflexive: {lacks}")
    store = _store(args)
    pipeline = Pipeline(config, store, args.folder, _until_told())
    if args.stream:
        print(json.dumps({"run": pipeline.run_id}), flush=True)
        store.subscribe(lambda event: event["type"] == "text" and print(json.dumps(event), flush=True))
    else:
        store.subscribe(_say)
    pipeline.run()


def _until_told() -> threading.Event:
    """Set when somebody asks the run to stop. Asked twice, the program ends at once."""
    enough = threading.Event()

    def stop(number, frame) -> None:
        if enough.is_set():
            sys.exit(1)
        enough.set()
        print("Stopping after this step. Press Ctrl+C again to stop at once.", file=sys.stderr)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    return enough


def _research(args) -> None:
    from reflexive.research.study import Settings, Study, say

    store = Store(args.folder / "research.db")  # its events are others than those of the trading runs
    store.subscribe(say)
    rate = {} if args.learner == "words" else {"rate": 0.02}
    Study(Settings(learner=args.learner, steps=args.steps, seed=args.seed, mixed=args.mixed, **rate), store, args.folder, _until_told()).run()


def _say(event: dict) -> None:
    """One line per thing worth knowing."""
    step = f"step {event.get('step', 0):4d}  "
    match event["type"]:
        case "started":
            print(f"run {event['run']}: {event['name']}, {event['model']}, settings {event['digest']}")
        case "eval":
            print(
                f"{step}{event['label']}: reward {event['score']:+.3f} on unseen windows, finished "
                f"{event['finished']:.0%} of its orders, {event['finished_compacted']:.0%} after compaction"
            )
        case "train" if event["step"] % 5 == 0:
            print(f"{step}exploring reward {event['reward']:+.3f}, drift {event['kl']:.2f} nats")
        case "gate":
            failed = [f"{check['name']} ({check['says']})" for check in event["checks"] if not check["passed"]]
            print(f"{step}gate: {'promoted' if event['passed'] else 'refused, failed: ' + '; '.join(failed)}")
        case "market" if event["generation"]:
            print(f"{step}the market moved on to generation {event['generation']}")
        case "league":
            print(f"{step}learning champion {event['current']:+.3f}, first champion, frozen {event['frozen']:+.3f}")
        case "history_ends":
            print(f"{step}{event['says']}")
        case "finished":
            print(event["status"])


def _runs(args) -> None:
    for run in _store(args).runs():
        print(f"{run['id']:4d}  {run['status']:11}  {run['events']:6d} events  {run['name']}")


def _export(args) -> None:
    from reflexive.server import PAGE

    store, target = _store(args), args.target
    names = {run["id"]: run["name"] for run in store.runs()}
    if unknown := [run for run in args.runs if run not in names]:
        raise ValueError(f"there is no run {unknown[0]} in {args.folder}")

    def write(run: int, file: Path) -> None:
        data = json.dumps({"events": store.events(run)}, separators=(",", ":")).encode()
        file.write_bytes(gzip.compress(data, mtime=0) if file.suffix == ".gz" else data)
        print(f"{file}: {file.stat().st_size / 1e6:.1f} MB")

    if target.suffix in (".json", ".gz"):
        if len(args.runs) > 1:
            raise ValueError("a file holds one run, a folder holds several")
        return write(args.runs[0], target)
    shutil.copytree(PAGE, target, ignore=shutil.ignore_patterns("recorded"))
    page = target / "index.html"
    page.write_text(page.read_text().replace("<html ", "<html data-static ", 1))  # so that it asks for no server
    (target / "recorded").mkdir()
    for run in args.runs:
        write(run, target / "recorded" / f"run-{run}.json")
    index = [{"file": f"run-{run}.json", "name": names[run]} for run in args.runs]
    (target / "recorded" / "index.json").write_text(json.dumps(index, indent=2))
    print(f"{target} works on any web host. To see it here: python3 -m http.server --directory {target}")
