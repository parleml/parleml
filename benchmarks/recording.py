# SPDX-License-Identifier: MIT
"""The results files both comparisons write (:mod:`run`, :mod:`compare_fe`) and both reports read: what makes two fits
the same, what a run was, the versions and machine stamped on every record, the environment written beside the
results, one fit recorded whatever happens to it, and the guards that keep a results file to one run.

A results file holds one JSON line per fit. Beside it, ``<results>.constraints.txt`` pins the installed packages the
comparison's requirements reach (``requirements.txt`` for :mod:`run`, ``requirements-fe.txt`` for :mod:`compare_fe`;
``pip install -r <requirements> -c <it>`` rebuilds them); it is written with the file's first record. One run writes
a results file at a time (a lock in ``.fits/``), and a run whose settings, versions or machine differ from the records
already in the file is refused before any fit: such a run goes into its own file (``--out``).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from types import TracebackType
from typing import Any

__all__ = ["FE_VERSIONED", "FITS", "HARNESS_VERSION", "HERE", "PARLEML_PACKAGES", "PARLEML_RUN_BY", "REQUIREMENTS",
           "REQUIREMENTS_FE", "VERSIONED", "Key", "MemorySampler", "append", "check_same_run", "code_digest",
           "constraints", "differ", "distinct", "environment", "exclusive", "failure", "fe_environment", "fit_name",
           "keep_or_remove", "key", "progress", "record_fit", "recorded", "records", "results_file", "run_of",
           "split_label", "timed", "work_folder", "write_constraints"]

#: Bump when a change to this harness can alter a result or a record's fields, so records of different versions are
#: never mixed.
HARNESS_VERSION = 12
#: The packages whose versions decide a score of the comparison with ParleML (:mod:`run`), stamped on every record.
VERSIONED = ("parleml-ml4", "parleml-fe", "autogluon.tabular", "lightgbm", "catboost", "xgboost", "torch", "numpy",
             "pandas", "scikit-learn")
#: The same for the comparison of parleml-fe with TabPrep (:mod:`compare_fe`): ParleML's engine is no part of it, so
#: its records neither name nor look up ``parleml-ml4``.
FE_VERSIONED = tuple(name for name in VERSIONED if name != "parleml-ml4")
#: The packages ParleML's arm runs: its engine and the feature-engineering library inside it. Its fits' code digest
#: (``parleml_code``) covers both, so a change to either is a new run.
PARLEML_PACKAGES = ("parleml_ml4", "parleml_fe")
#: The ParleML packages each arm runs: the versions of the others are no part of its run, so the AutoGluon arms'
#: records are the same run whether or not ParleML was installed where they were fitted.
PARLEML_RUN_BY = {"parleml": ("parleml-ml4", "parleml-fe"), "parleml-fe": ("parleml-fe",),
                  "parleml-fe-prep-lightgbm": ("parleml-fe",)}
#: A package installed under another distribution's name: AutoGluon installs XGBoost as ``xgboost-cpu`` off macOS.
DISTRIBUTIONS = {"xgboost": ("xgboost", "xgboost-cpu")}
HERE = Path(__file__).parent
#: Where each fit trains (``.fits/<results file>/<fit>``) and, when it fails, its full trace (``<fit>.log``): local
#: only, never written into the results. The lock of the run writing a results file lives here too.
FITS = HERE / ".fits"
#: The requirements of the comparison with ParleML, whose dependencies its constraints file pins (:func:`constraints`).
REQUIREMENTS = HERE / "requirements.txt"
#: The requirements of the comparison of parleml-fe with TabPrep: parleml-fe and AutoGluon, nothing else of ParleML.
REQUIREMENTS_FE = HERE / "requirements-fe.txt"

Key = tuple[Any, ...]


def results_file(folder: Path, suite: str, name: str, repeat: int) -> Path:
    """The default results file of a run: ``<folder>/<suite>-<name>.jsonl``, with ``-r<repeat>`` before the suffix
    for a repeat of TabArena's splits other than 0, so each repeat has its own file."""
    return folder / f"{suite}-{name}{f'-r{repeat}' if repeat else ''}.jsonl"


def key(r: Mapping[str, Any]) -> Key:
    """What makes two fits the same: the data (the dataset, the suite's revision of it and its table's digest), the
    split (TabArena's repeat and fold), the roster, the arm, the settings (seed, time budget, CPUs), AutoGluon's
    version and the code of the ParleML packages the arm runs (``parleml``: ParleML's engine and its
    feature-engineering library, :data:`PARLEML_PACKAGES`; the parleml-fe arms of :mod:`compare_fe`: parleml-fe)."""
    code = {"parleml": r.get("parleml_code"), "parleml-fe": r.get("parleml_fe_code"),
            "parleml-fe-prep-lightgbm": r.get("parleml_fe_code")}.get(r["arm"])
    return (r["dataset"], r["revision"], r["table_sha256"], r["repeat"], r["fold"], r["roster"], r["arm"], r["seed"],
            r["time_limit"], r["cpus"], r["versions"]["autogluon.tabular"], code)


def run_of(r: Mapping[str, Any]) -> dict[str, Any]:
    """What a record's run was: its settings, the code of the ParleML package its arm runs (ParleML's engine and
    parleml-fe for ``parleml``, parleml-fe for the parleml-fe arms), the machine and the versions, of ParleML's packages
    only those its arm runs (:data:`PARLEML_RUN_BY`)."""
    runs_parleml = PARLEML_RUN_BY.get(r["arm"], ())
    return {"seed": r["seed"], "time limit (s)": r["time_limit"], "CPUs": r["cpus"],
            "ParleML code": r.get("parleml_code") if r["arm"] == "parleml" else None,
            "parleml-fe code": r.get("parleml_fe_code") if PARLEML_RUN_BY.get(r["arm"]) == ("parleml-fe",) else None,
            "machine": f"{r['machine']['processor']}, {r['machine']['ram_gb']} GB", "image": r["machine"]["image"],
            "versions": {k: v for k, v in r["versions"].items() if not k.startswith("parleml-") or k in runs_parleml}}


def distinct(found: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each different run once, in the order first met."""
    return list({json.dumps(run, sort_keys=True): run for run in found}.values())


def differ(found: Sequence[Mapping[str, Any]]) -> list[str]:
    """The fields in which the runs differ."""
    return sorted({k for run in found for k in run if run[k] != found[0][k]})


def split_label(split: tuple[int, int]) -> str:
    """A split ``(repeat, fold)`` as the reports name it: ``fold 2``, or ``repeat 1 fold 2`` off repeat 0."""
    repeat, fold = split
    return f"fold {fold}" if repeat == 0 else f"repeat {repeat} fold {fold}"


def records(path: Path) -> Iterator[dict[str, Any]]:
    """The records of a results file. A line that does not parse (the last one, torn by a killed run) is skipped
    with a warning."""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            print(f"{path.name}: line {number} is not a whole record; skipped", file=sys.stderr)


def recorded(out: Path, *, retry_failed: bool = False) -> set[Key]:
    """The fits ``out`` already holds: every one, or, with ``retry_failed``, the ones that did not fail."""
    if not out.exists():
        return set()
    return {key(r) for r in records(out)
            if r.get("harness") == HARNESS_VERSION and not (retry_failed and "error" in r)}


def append(out: Path, record: Mapping[str, Any], requirements: Path = REQUIREMENTS) -> None:
    """``record`` as the next line of ``out``, on a line of its own after a line a killed run tore. The file's first
    record also writes the environment ``requirements`` reach beside it (:func:`write_constraints`)."""
    line = json.dumps(record, allow_nan=False) + "\n"
    if not out.exists() or not out.stat().st_size:
        write_constraints(out, requirements)
    else:
        with out.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                line = "\n" + line
    with out.open("a", encoding="utf-8") as fh:
        fh.write(line)


@contextmanager
def exclusive(out: Path) -> Iterator[None]:
    """Hold the lock of the run writing ``out`` (and training in its fit folder) for the block: a second run on the
    same file stops at once instead of interleaving its records and removing the first one's fit folders. The
    operating system releases the lock when the process ends, however it ends."""
    from filelock import FileLock, Timeout

    FITS.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(FITS / f"{out.stem}.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        raise SystemExit(f"another run is writing {out.name} (or training in .fits/{out.stem}); wait for it to end, "
                         "or write this run to another file (--out)") from None
    try:
        yield
    finally:
        lock.release()


def check_same_run(out: Path, arms: Sequence[str], settings: Mapping[str, Any], env: Mapping[str, Any],
                   requirements: Path = REQUIREMENTS) -> None:
    """Stop before any fit when ``out`` already holds records of one of ``arms`` from another run (other settings,
    versions, ParleML code or machine, :func:`run_of`), or was started in an environment other than this one (the
    packages ``requirements`` reach, :func:`constraints`): the report would refuse the file hours later."""
    if not out.exists():
        return
    mine = [r for r in records(out) if r.get("harness") == HARNESS_VERSION]
    for arm in arms:
        new = run_of({"arm": arm, **settings, **env})
        old = next((run_of(r) for r in mine if r["arm"] == arm and run_of(r) != new), None)
        if old is not None:
            raise SystemExit(f"{out.name} holds {arm} fits of another run, which differs in "
                             f"{', '.join(differ([old, new]))}: write this run to another file (--out)")
    pinned = out.with_name(f"{out.stem}.constraints.txt")
    if mine and pinned.exists():
        now = set(constraints(requirements))
        then = {line for line in pinned.read_text(encoding="utf-8").splitlines() if line}
        if now != then:
            changed = sorted({line.split("==")[0] for line in now ^ then}, key=str.lower)
            raise SystemExit(f"the environment differs from the one that started {out.name} ({', '.join(changed)}; "
                             f"see {pinned.name}): write this run to another file (--out), or rebuild that "
                             f"environment with pip install -r {requirements.name} -c {pinned.name}")


def record_fit(record: dict[str, Any], log: Path, fit: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    """One fit as a record: ``record`` (what the fit is), the fit's result (``fit(record)``, which may also note its
    times in ``record`` as it goes) and the memory it took. A fit that fails, or whose result the results file cannot
    hold (a NaN, an infinity), is recorded with its error (:func:`failure`), never raised; its full trace goes to
    ``log``, never into the results."""
    log.unlink(missing_ok=True)
    memory = MemorySampler()
    try:
        with memory:
            result = fit(record)
        json.dumps(result, allow_nan=False)             # a value the results file cannot hold fails here, recorded
    except Exception as exc:                            # noqa: BLE001 - a failed fit is a result, not a crash
        record.update(failure(exc))
        log.write_text(traceback.format_exc(), encoding="utf-8")
        result = {}
    return {**record, **memory.summary(), **result}


def failure(exc: BaseException) -> dict[str, str]:
    """What a failed fit's record says: the exception's type and the line of this harness it failed on. Its message,
    which can name a column of the data, stays in the fit's local log."""
    ours = [f for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename).resolve().parent == HERE.resolve()]
    out = {"error": type(exc).__name__}
    if ours:
        out["failed_at"] = f"{Path(ours[-1].filename).name}:{ours[-1].lineno} ({ours[-1].name})"
    return out


def progress(split_name: str, fold: int, roster: str, arm: str, metric: str, record: Mapping[str, Any],
             log: Path) -> str:
    """The line a run prints after a fit: the split, the arm, its score and time, or its error and where its trace
    is."""
    error = f"{record['error']} (trace: {log})" if "error" in record else ""
    return (f"{split_name[:34]:34} fold {fold}  {roster:9} {arm:15} {metric} {record.get('score', float('nan')):.5f}  "
            f"{record.get('fit_s', 0):7.1f}s  {error}")


def fit_name(dataset: str, repeat: int, fold: int, roster: str, arm: str) -> str:
    """The name of a fit's folder: ``<dataset>-fold<k>-<roster>-<arm>``, with ``-repeat<r>`` after the dataset off
    repeat 0."""
    return f"{dataset}{f'-repeat{repeat}' if repeat else ''}-fold{fold}-{roster}-{arm}"


def keep_or_remove(path: Path, keep: str | None, name: str) -> None:
    """The fitted models at ``path`` moved to ``keep/name`` (an older copy replaced), or removed without ``keep``."""
    if not keep or not path.exists():
        shutil.rmtree(path, ignore_errors=True)
        return
    target = Path(keep) / name
    shutil.rmtree(target, ignore_errors=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), target)


def work_folder(out: Path) -> Path:
    """Where the fits of the run writing ``out`` train; a fit folder left by a killed run is removed, the logs of
    failed fits stay. Called under :func:`exclusive`, so no other run trains there."""
    work = FITS / out.stem
    if work.exists():
        for stale in work.iterdir():
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    return work


class MemorySampler:
    """The lowest free memory of the machine and the peak resident memory of this process and its workers, sampled
    every second while a fit runs: AutoGluon trains less when free memory runs low, so a score can depend on it."""

    def __init__(self, every_s: float = 1.0) -> None:
        import psutil

        self._psutil, self._process, self._every = psutil, psutil.Process(), every_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._min_avail: int | None = None
        self._peak_rss = 0

    def _sample(self) -> None:
        avail = self._psutil.virtual_memory().available
        self._min_avail = avail if self._min_avail is None else min(self._min_avail, avail)
        rss = 0
        for process in (self._process, *self._process.children(recursive=True)):
            try:
                rss += process.memory_info().rss
            except self._psutil.Error:                  # a worker that ended between the listing and the read
                continue
        self._peak_rss = max(self._peak_rss, rss)

    def _run(self) -> None:
        while not self._stop.wait(self._every):
            self._sample()

    def __enter__(self) -> MemorySampler:
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, kind: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self._stop.set()
        self._thread.join(timeout=5 * self._every)
        self._sample()

    def summary(self) -> dict[str, int]:
        """``min_avail_mb`` and ``peak_rss_mb``; nothing before the sampler ran."""
        if self._min_avail is None:
            return {}
        return {"min_avail_mb": self._min_avail // 2**20, "peak_rss_mb": self._peak_rss // 2**20}


def environment() -> dict[str, Any]:
    """The versions (:data:`VERSIONED`), the code of ParleML's packages (``parleml_code``, :data:`PARLEML_PACKAGES`)
    and the machine of a run of the comparison with ParleML, the same for every record of one run."""
    return {**_versions_and_machine(VERSIONED), "parleml_code": code_digest(*PARLEML_PACKAGES)}


def fe_environment() -> dict[str, Any]:
    """The versions (:data:`FE_VERSIONED`), parleml-fe's code (``parleml_fe_code``) and the machine of a run of the
    comparison of parleml-fe with TabPrep, the same for every record of one run: nothing of ParleML's engine is looked
    up, so it runs where only parleml-fe is installed."""
    return {**_versions_and_machine(FE_VERSIONED), "parleml_fe_code": code_digest("parleml_fe")}


def _versions_and_machine(versioned: Sequence[str]) -> dict[str, Any]:
    """The installed version of each of ``versioned`` (``None`` for one not installed) and the machine."""
    import psutil

    versions: dict[str, str | None] = {}
    for name in versioned:
        versions[name] = None
        for distribution in DISTRIBUTIONS.get(name, (name,)):
            try:
                versions[name] = metadata.version(distribution)
                break
            except metadata.PackageNotFoundError:
                pass
    return {"versions": versions,
            "machine": {"processor": platform.processor() or platform.machine(), "os": platform.platform(),
                        "python": platform.python_version(), "cpus": psutil.cpu_count(),
                        "ram_gb": round(psutil.virtual_memory().total / 2**30),
                        # Set by run_in_image.sh: the ParleML image the run used, by digest.
                        "image": os.environ.get("PARLEML_IMAGE_DIGEST")}}


def constraints(requirements: Path = REQUIREMENTS) -> list[str]:
    """The installed packages ``requirements`` reach, one ``name==version`` each, sorted: the requirements
    themselves (those installed: ParleML's are absent where the AutoGluon arms run alone) and everything they
    depend on, their extras' dependencies included. Nothing else of the environment is named."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    roots = [Requirement(line.split("#")[0].strip()) for line in requirements.read_text(encoding="utf-8").splitlines()
             if line.split("#")[0].strip() and not line.startswith("-")]
    todo = [(r.name, frozenset(r.extras)) for r in roots]
    seen: set[tuple[str, frozenset[str]]] = set()
    pins: dict[str, str] = {}
    while todo:
        name, extras = todo.pop()
        if (canonicalize_name(name), extras) in seen:
            continue
        seen.add((canonicalize_name(name), extras))
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        pins[canonicalize_name(dist.metadata["Name"])] = f"{dist.metadata['Name']}=={dist.version}"
        for line in dist.requires or ():
            needed = Requirement(line)
            if needed.marker is None or any(needed.marker.evaluate({"extra": e}) for e in ("", *extras)):
                todo.append((needed.name, frozenset(needed.extras)))
    return sorted(pins.values(), key=str.lower)


def write_constraints(out: Path, requirements: Path = REQUIREMENTS) -> Path:
    """The installed packages ``requirements`` reach (:func:`constraints`) at their versions, one ``name==version``
    line each, written beside the results file (``<out>.constraints.txt``): ``pip install -r <requirements> -c <it>``
    rebuilds the environment."""
    path = out.with_name(f"{out.stem}.constraints.txt")
    path.write_text("\n".join(constraints(requirements)) + "\n", encoding="utf-8")
    return path


def code_digest(*packages: str) -> str | None:
    """One digest of the code of installed ParleML packages (:data:`PARLEML_PACKAGES`, or ``parleml_fe`` alone), so
    two builds that share a version number never mix: each package's Python files, or the single module file a
    package installs as; ``None`` when one of them is not installed."""
    digest = hashlib.sha256()
    for package in packages:
        spec = importlib.util.find_spec(package)
        if spec is None or spec.origin is None:
            return None
        origin = Path(spec.origin)
        files = sorted(origin.parent.rglob("*.py")) if origin.name == "__init__.py" else [origin]
        for path in files:
            digest.update(f"{package}/{path.relative_to(origin.parent).as_posix()}".encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def timed(times: dict[str, Any], name: str, digits: int, call: Callable[[], Any]) -> Any:
    """``call()``, its seconds noted in ``times[name]`` rounded to ``digits``."""
    started = time.perf_counter()
    out = call()
    times[name] = round(time.perf_counter() - started, digits)
    return out
