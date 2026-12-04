"""Gaia2's ``time`` split as harbor tasks (``subagents-bench gaia2-tasks``), and the files ARE's Files app reads.

**Tasks.** One task dir per scenario of the split's parquet (HF dataset ``meta-agents-research-environments/gaia2``,
config ``time``, split ``validation``, 160 rows ``id, scenario_id, split, data``), named
``gaia2-time__<scenario_id without "scenario_">``:

- ``task.toml``: ``name`` (the dir name; harbor's TaskConfig ignores it and names a task after its dir),
  ``[metadata]`` (benchmark, config, split, scenario_id, row_id: the parquet ``id``, n_subtasks 1),
  ``[agent] timeout_sec`` 1800 and ``[verifier] timeout_sec`` 600.
- ``instruction.md``: :data:`INSTRUCTION`, the same world preamble for every task (the task text is the scenario's
  first user message, which the session delivers).
- ``environment/.keep`` and ``tests/test.sh`` (a stub that exits 1): harbor requires both; there is no container
  (``-e subagents_bench.harness.gaia2:NullEnvironment``) and the verifier is ``Gaia2Verifier``.
- ``tests/gaia2/scenario.json.gz``: the row's ``data`` (UTF-8, gzip with mtime 0); ``tests/gaia2/meta.json``:
  dataset, config, split, revision, row_id, scenario_id and the sha256 of the uncompressed data, which
  :func:`load_scenario_json` checks.

:func:`write_tasks` is idempotent: a task dir is rewritten (built aside, then swapped in) only when a file differs,
one is missing or extra, or the scenario differs (compared uncompressed); task dirs of scenarios not in the parquet are
left alone. Without ``--parquet`` the CLI downloads the split at ``--revision`` (default :data:`DEFAULT_REVISION`, the
dataset's commit when this was written) to ``<out>/../gaia2-time-validation-<rev>.parquet``, skipped when present with
the right size.

**The Files app.** ARE's ``SandboxLocalFileSystem`` (app ``Files``, in every scenario) is backed by
``DEMO_FS_PATH`` (``are.simulation.config``, read once at import; default
``hf://datasets/meta-agents-research-environments/gaia2_filesystem/demo_filesystem``, at that repo's ``main``, not
pinned). Every scenario's Files state lists the same 318 files: the whole ``demo_filesystem`` (294 files, 12 dirs,
259 MB, 209 MB of it photos under ``Pictures/Personal``) and 24 that exist only as empty files. Loading a scenario
(``load_state`` in ``initialize``) lists that dataset for the files' sizes: 3 HF API calls in a fresh process, then
cached for the process; the first read of a file downloads it. HF allows anonymous clients 500 API calls per 5
minutes per IP, so many loads from one address get HTTP 429 and slow retries, and when the listing fails ARE logs
the error and drops the Files app from the scenario (11 apps instead of 12). With ``--filesystem`` the CLI downloads
``demo_filesystem`` at :data:`FS_REVISION` (each file checked against the HF listing's size and hash) to
``<out>/../gaia2-filesystem-<rev>/`` (:func:`filesystem_dir`); a world loader finds it with
:func:`local_filesystem` and points ARE at it with :func:`use_filesystem`: loading is then local (about 0.1 s) and
needs no network, with the same files and sizes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator
from urllib.parse import quote

import httpx

HF = "https://huggingface.co"
DATASET = "meta-agents-research-environments/gaia2"
CONFIG = "time"
SPLIT = "validation"
# The dataset repo's commit (HF API "sha", last modified 2025-09-25), and its time/validation parquet there.
DEFAULT_REVISION = "78ea3bdbdeec2bdcd6afa5420915d8a22f23ed99"
PARQUET_SIZE = 162124379
PARQUET_SHA256 = "4642061f6f5e67e3853cec9bf7879eac19e073306131245af84da9a0cf817e16"
# The files of ARE's Files app (DEMO_FS_PATH): the repo's commit (last modified 2025-09-10), its demo_filesystem dir.
FS_DATASET = "meta-agents-research-environments/gaia2_filesystem"
FS_REVISION = "132e26376f5e963bb59f64bcccdd02188cb08dee"
FS_ROOT = "demo_filesystem"

TASK_PREFIX = "gaia2-time__"
SCENARIO_PREFIX = "scenario_"
AGENT_TIMEOUT_SEC = 1800
VERIFIER_TIMEOUT_SEC = 600
SCENARIO_FILE = "tests/gaia2/scenario.json.gz"
META_FILE = "tests/gaia2/meta.json"
GZIP_LEVEL = 6  # 9 saves under 2% on these JSONs and takes 1.6x as long
INSTRUCTION = (
    "You are the user's assistant. You act in their apps (contacts, calendar, emails, two messaging apps, shopping, "
    "apartment rentals, cabs, city information and files) through tools; everything you do in them is real to the "
    "user and to the people in them. The apps' clock starts at 2024-10-15 07:00 UTC (a Tuesday) when the session "
    "starts and runs in real time.\n"
)
TEST_SH = (
    "#!/usr/bin/env bash\n"
    "# Never run: harbor requires a test script, and Gaia2 tasks are judged from the scenario in tests/gaia2/\n"
    "# by subagents_bench.harness.gaia2:Gaia2Verifier.\n"
    'echo "gaia2 tasks are judged by subagents_bench.harness.gaia2:Gaia2Verifier, not by this script" >&2\n'
    "exit 1\n"
)
EXECUTABLE = ("tests/test.sh",)
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_RETRY_STATUS = (429, 500, 502, 503, 504)
_ATTEMPTS = 5
CHUNK = 1 << 20


# The scenarios whose reference actions fail ARE's own judge (an oracle replay is judged a failure in ARE 1.2.0 as
# here): in each, the reference's message to the user is logged in the same simulated second as, and ahead of, other
# actions of its turn, which then fall into a turn the judge never reads. An agent that messages the user after those
# actions can pass; configs/sweeps/gaia2_time.yaml leaves them out because preflight's oracle cannot check them.
ORACLE_FAILS = ("scenario_universe_22_5ao19r", "scenario_universe_25_b932pi", "scenario_universe_26_9matfv",
                "scenario_universe_30_1wy3gh")


# ---------------------------------------------------------------------------------------------------- task dirs


def task_name(scenario_id: str) -> str:
    """The task dir name of a scenario: ``scenario_universe_27_daamy9`` -> ``gaia2-time__universe_27_daamy9``."""
    short = scenario_id[len(SCENARIO_PREFIX):] if scenario_id.startswith(SCENARIO_PREFIX) else scenario_id
    if not _SAFE_ID.fullmatch(short) or ".." in short:
        raise ValueError(f"not a usable scenario id: {scenario_id!r}")
    return TASK_PREFIX + short


def is_gaia2_task(task_dir: str | Path) -> bool:
    """Whether a task dir is a Gaia2 scenario (it has ``tests/gaia2/scenario.json.gz``)."""
    return (Path(task_dir) / SCENARIO_FILE).is_file()


def load_meta(task_dir: str | Path) -> dict[str, Any]:
    """The task's ``tests/gaia2/meta.json``: dataset, config, split, revision, row_id, scenario_id, sha256."""
    return json.loads((Path(task_dir) / META_FILE).read_text())


def load_scenario_json(task_dir: str | Path) -> str:
    """The task's scenario JSON (the parquet row's ``data``). Raises ValueError when the file does not gunzip or
    its sha256 differs from meta.json's."""
    task_dir = Path(task_dir)
    expected = load_meta(task_dir).get("sha256")
    try:
        data = gzip.decompress((task_dir / SCENARIO_FILE).read_bytes())
    except (gzip.BadGzipFile, EOFError, zlib.error) as e:
        raise ValueError(f"{task_dir / SCENARIO_FILE}: not a gzip file ({e})") from None
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        raise ValueError(f"{task_dir / SCENARIO_FILE}: sha256 {got} differs from meta.json's {expected}")
    return data.decode("utf-8")


def _toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)  # a JSON string is a TOML basic string for these values


def _small_files(name: str, row: dict[str, Any], revision: str, sha256: str) -> dict[str, bytes]:
    """Every file of a task dir but the scenario: {path relative to the dir: bytes}."""
    toml = "\n".join([
        f"name = {_toml_str(name)}",
        "",
        "[metadata]",
        'benchmark = "gaia2"',
        f"config = {_toml_str(CONFIG)}",
        f"split = {_toml_str(row['split'])}",
        f"scenario_id = {_toml_str(row['scenario_id'])}",
        f"row_id = {_toml_str(row['id'])}",
        "n_subtasks = 1",
        "",
        "[agent]",
        f"timeout_sec = {AGENT_TIMEOUT_SEC}",
        "",
        "[verifier]",
        f"timeout_sec = {VERIFIER_TIMEOUT_SEC}",
        "",
    ])
    meta = {"dataset": DATASET, "config": CONFIG, "split": row["split"], "revision": revision, "row_id": row["id"],
            "scenario_id": row["scenario_id"], "sha256": sha256}
    return {"task.toml": toml.encode(), "instruction.md": INSTRUCTION.encode(), "environment/.keep": b"",
            "tests/test.sh": TEST_SH.encode(), META_FILE: (json.dumps(meta, indent=2) + "\n").encode()}


def _files_under(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink()}


def _is_current(task_dir: Path, small: dict[str, bytes], sha256: str) -> bool:
    """Whether ``task_dir`` already holds exactly these files and this scenario."""
    if not task_dir.is_dir() or _files_under(task_dir) != set(small) | {SCENARIO_FILE}:
        return False
    try:
        if any((task_dir / rel).read_bytes() != data for rel, data in small.items()):
            return False
        if any(not os.access(task_dir / rel, os.X_OK) for rel in EXECUTABLE):
            return False
        return hashlib.sha256(gzip.decompress((task_dir / SCENARIO_FILE).read_bytes())).hexdigest() == sha256
    except (OSError, EOFError, zlib.error):
        return False


def _write_task(task_dir: Path, small: dict[str, bytes], data: bytes) -> None:
    """Build the task dir next to ``task_dir``, then swap it in (an old one is removed after the swap)."""
    tmp = Path(tempfile.mkdtemp(prefix=f".{task_dir.name}.", dir=task_dir.parent))
    try:
        for rel, content in {**small, SCENARIO_FILE: gzip.compress(data, compresslevel=GZIP_LEVEL, mtime=0)}.items():
            path = tmp / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            if rel in EXECUTABLE:
                path.chmod(0o755)
        tmp.chmod(0o755)
        old = None
        if task_dir.exists() or task_dir.is_symlink():
            old = task_dir.with_name(f".{task_dir.name}.old")
            if old.exists():
                shutil.rmtree(old)
            os.replace(task_dir, old)
        os.replace(tmp, task_dir)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def _scenario_ids(parquet_path: Path) -> list[str]:
    import pyarrow.parquet as pq  # the gaia2 extra (ARE's datasets dependency)

    return pq.read_table(parquet_path, columns=["scenario_id"]).column(0).to_pylist()


def _rows(parquet_path: Path) -> Iterator[dict[str, Any]]:
    """The parquet's rows, a few at a time (the 160 scenarios are 400 MB of JSON)."""
    import pyarrow.parquet as pq

    columns = ["id", "scenario_id", "split", "data"]
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=8, columns=columns):
        yield from batch.to_pylist()


def _wanted(only: Iterable[str] | None) -> set[str] | None:
    """``only`` as full scenario ids (``scenario_...``); also accepts ids without the prefix, and task dir names."""
    if only is None:
        return None
    out = set()
    for s in only:
        s = s[len(TASK_PREFIX):] if s.startswith(TASK_PREFIX) else s
        out.add(s if s.startswith(SCENARIO_PREFIX) else SCENARIO_PREFIX + s)
    return out


def write_tasks(parquet_path: str | Path, out_dir: str | Path, revision: str, only: Iterable[str] | None = None,
                log: Callable[[str], None] | None = None) -> list[Path]:
    """Write one task dir per scenario of the parquet (only those in ``only``, scenario ids, when given) under
    ``out_dir``; ``revision`` is the dataset commit the parquet comes from (recorded in meta.json). Returns every
    selected task dir, in the parquet's order; ``log`` gets one line per dir written. Raises ValueError, before
    writing anything, for an id of ``only`` that is not in the parquet, a scenario id twice, or one unusable as a dir
    name. Leftovers of an interrupted run (hidden ``.gaia2-time__*`` dirs) are removed."""
    parquet_path, out_dir = Path(parquet_path), Path(out_dir)
    ids = _scenario_ids(parquet_path)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{parquet_path}: scenario {next(i for i in ids if ids.count(i) > 1)} appears twice")
    wanted = _wanted(only)
    if wanted is not None and wanted - set(ids):
        raise ValueError(f"not in {parquet_path}: {', '.join(sorted(wanted - set(ids)))}")
    for sid in ids:
        task_name(sid)
    out_dir.mkdir(parents=True, exist_ok=True)
    for leftover in out_dir.glob(f".{TASK_PREFIX}*"):
        shutil.rmtree(leftover, ignore_errors=True)
    dirs: list[Path] = []
    for row in _rows(parquet_path):
        sid = row["scenario_id"]
        if wanted is not None and sid not in wanted:
            continue
        name = task_name(sid)
        data = row["data"].encode("utf-8")
        sha256 = hashlib.sha256(data).hexdigest()
        small = _small_files(name, row, revision, sha256)
        task_dir = out_dir / name
        if not _is_current(task_dir, small, sha256):
            _write_task(task_dir, small, data)
            if log is not None:
                log(f"wrote {task_dir}")
        dirs.append(task_dir)
    return dirs


# ---------------------------------------------------------------------------------------------------- downloads


def _client() -> httpx.Client:
    """The HTTP client of the downloads (HF_TOKEN, when set, raises HF's rate limits; httpx drops it on the
    redirect to the CDN)."""
    headers = {"User-Agent": "subagents-bench"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    return httpx.Client(follow_redirects=True, headers=headers, timeout=httpx.Timeout(120.0, connect=30.0))


def _wait(attempt: int, response: httpx.Response | None) -> None:
    retry_after = response.headers.get("retry-after", "") if response is not None else ""
    time.sleep(min(float(retry_after), 120.0) if retry_after.isdigit() else 2.0 * 2 ** attempt)


def _request(client: httpx.Client, method: str, url: str, **kwargs: Any) -> httpx.Response:
    """One request, retried on rate limits, server errors and transport errors; raises on a 4xx/5xx answer."""
    for attempt in range(_ATTEMPTS):
        try:
            r = client.request(method, url, **kwargs)
        except httpx.TransportError:
            if attempt == _ATTEMPTS - 1:
                raise
            _wait(attempt, None)
            continue
        if r.status_code in _RETRY_STATUS and attempt < _ATTEMPTS - 1:
            _wait(attempt, r)
            continue
        if r.status_code >= 400:
            r.raise_for_status()
        return r
    raise AssertionError("unreachable")


def _download(client: httpx.Client, url: str, dest: Path, size: int, check: Callable[[Path], str] | None = None,
              expected: str | None = None) -> None:
    """Stream ``url`` to ``dest`` (through ``dest.part``); raise ValueError when its size, or ``check`` of its bytes
    against ``expected``, differs."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(_ATTEMPTS):
        try:
            with client.stream("GET", url) as r:
                if r.status_code in _RETRY_STATUS and attempt < _ATTEMPTS - 1:
                    _wait(attempt, r)
                    continue
                r.raise_for_status()
                with part.open("wb") as f:
                    for chunk in r.iter_bytes(CHUNK):
                        f.write(chunk)
            break
        except httpx.TransportError:
            if attempt == _ATTEMPTS - 1:
                raise
            _wait(attempt, None)
    got = part.stat().st_size
    if got != size:
        part.unlink()
        raise ValueError(f"{url}: got {got} bytes, expected {size}")
    if check is not None and expected is not None and (h := check(part)) != expected:
        part.unlink()
        raise ValueError(f"{url}: hash {h}, expected {expected}")
    os.replace(part, dest)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _git_sha1(path: Path) -> str:
    """The git blob id of a file (HF's oid of a file stored without LFS)."""
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def parquet_url(revision: str = DEFAULT_REVISION) -> str:
    return f"{HF}/datasets/{DATASET}/resolve/{revision}/{CONFIG}/{SPLIT}-00000-of-00001.parquet"


def parquet_path(out_dir: str | Path, revision: str = DEFAULT_REVISION) -> Path:
    """Where the CLI keeps the split's parquet: next to the task dirs' root."""
    return Path(os.path.abspath(out_dir)).parent / f"gaia2-{CONFIG}-{SPLIT}-{revision}.parquet"


def download_parquet(out_dir: str | Path, revision: str = DEFAULT_REVISION, client: httpx.Client | None = None) -> Path:
    """The split's parquet at ``revision`` in :func:`parquet_path`, downloaded unless present with the right size
    (pinned for :data:`DEFAULT_REVISION`, else HF's ``X-Linked-Size``); checked against its sha256 (LFS oid)."""
    dest = parquet_path(out_dir, revision)
    client = client or _client()
    if revision == DEFAULT_REVISION:
        size, sha256 = PARQUET_SIZE, PARQUET_SHA256
    else:
        head = _request(client, "HEAD", parquet_url(revision), follow_redirects=False)
        size = int(head.headers.get("x-linked-size") or head.headers["content-length"])
        sha256 = head.headers.get("x-linked-etag", "").strip('"') or None
    if dest.is_file() and dest.stat().st_size == size:
        return dest
    _download(client, parquet_url(revision), dest, size, _sha256, sha256)
    return dest


# ---------------------------------------------------------------------------------------------------- the Files app


def filesystem_dir(out_dir: str | Path, revision: str = FS_REVISION) -> Path:
    """Where ``--filesystem`` puts the Files app's files (the dir to use as DEMO_FS_PATH): next to the task dirs'
    root."""
    return Path(os.path.abspath(out_dir)).parent / f"gaia2-filesystem-{revision}"


def _marker(dest: Path) -> Path:
    """Written last by a complete :func:`download_filesystem` (outside the dir ARE lists)."""
    return dest.with_name(dest.name + ".json")


def filesystem_files(revision: str = FS_REVISION, client: httpx.Client | None = None) -> list[dict[str, Any]]:
    """The entries of ``demo_filesystem`` at ``revision`` (HF tree API): ``{"path"`` (relative to it), ``"type"``
    (file or directory), ``"size"``, ``"sha256"`` (LFS files) or ``"git_sha1"`` (the others)``}``."""
    client = client or _client()
    url: str | None = f"{HF}/api/datasets/{FS_DATASET}/tree/{revision}/{FS_ROOT}?recursive=true&expand=false"
    out = []
    while url:
        r = _request(client, "GET", url)
        for e in r.json():
            path = e["path"][len(FS_ROOT) + 1:]
            if not e["path"].startswith(FS_ROOT + "/") or not path or path.startswith("/") or ".." in path.split("/"):
                raise ValueError(f"unexpected path in the {FS_DATASET} listing: {e['path']!r}")
            entry = {"path": path, "type": e["type"], "size": int(e.get("size") or 0)}
            if e["type"] == "file":
                entry.update({"sha256": e["lfs"]["oid"]} if e.get("lfs") else {"git_sha1": e["oid"]})
            out.append(entry)
        url = r.links.get("next", {}).get("url")
    return out


def download_filesystem(dest: str | Path, revision: str = FS_REVISION, files: list[dict[str, Any]] | None = None,
                        client: httpx.Client | None = None, log: Callable[[str], None] | None = None) -> Path:
    """Download ``demo_filesystem`` at ``revision`` into ``dest`` (files already there with the right size and hash
    are kept), each file checked against the listing's size and sha256 or git blob id. ``files`` limits it to those
    entries of :func:`filesystem_files` (then no completion marker is written, and :func:`local_filesystem` does
    not offer the dir). Returns ``dest``."""
    dest = Path(dest)
    client = client or _client()
    complete = files is None
    entries = filesystem_files(revision, client) if files is None else files
    dest.mkdir(parents=True, exist_ok=True)
    total = 0
    for e in entries:
        target = dest / e["path"]
        if e["type"] == "directory":
            target.mkdir(parents=True, exist_ok=True)
            continue
        check, expected = (_sha256, e["sha256"]) if e.get("sha256") else (_git_sha1, e.get("git_sha1"))
        total += e["size"]
        if target.is_file() and target.stat().st_size == e["size"] and (expected is None or check(target) == expected):
            continue
        url = f"{HF}/datasets/{FS_DATASET}/resolve/{revision}/{quote(FS_ROOT + '/' + e['path'])}"
        _download(client, url, target, e["size"], check, expected)
        if log is not None:
            log(f"downloaded {e['path']} ({e['size']} bytes)")
    if complete:
        n_files = sum(e["type"] == "file" for e in entries)
        _marker(dest).write_text(json.dumps({"dataset": FS_DATASET, "revision": revision, "root": FS_ROOT,
                                             "files": n_files, "bytes": total}, indent=2) + "\n")
    return dest


def local_filesystem(task_dir: str | Path, revision: str = FS_REVISION) -> Path | None:
    """The complete ``--filesystem`` download next to this task dir's root (``<task_dir>/../../gaia2-filesystem-
    <rev>``), or None."""
    dest = filesystem_dir(Path(os.path.abspath(task_dir)).parent, revision)
    try:
        ok = json.loads(_marker(dest).read_text()).get("revision") == revision
    except (OSError, ValueError):
        return None
    return dest if ok and dest.is_dir() else None


def use_filesystem(path: str | Path) -> None:
    """Back ARE's Files app with the local copy at ``path`` in this process: sets DEMO_FS_PATH, which ARE reads when
    ``are.simulation`` is first imported, and, when it already was, rebinds the constructor default it was read into.
    Call before loading a scenario."""
    path = os.path.abspath(path)
    os.environ["DEMO_FS_PATH"] = path
    config = sys.modules.get("are.simulation.config")
    if config is not None:
        config.DEMO_FS_PATH = path
    sfs = sys.modules.get("are.simulation.apps.sandbox_file_system")
    if sfs is not None:
        sfs.DEMO_FS_PATH = path
        init = sfs.SandboxLocalFileSystem.__init__  # (self, name=None, sandbox_dir=None, state_directory=DEMO_FS_PATH)
        names = init.__code__.co_varnames[:init.__code__.co_argcount]
        defaults = list(init.__defaults__ or ())
        i = names.index("state_directory") - (len(names) - len(defaults))
        defaults[i] = path
        init.__defaults__ = tuple(defaults)


# ---------------------------------------------------------------------------------------------------- CLI


def use_local_filesystem(task_dir: Path) -> str | None:
    """Point ARE's Files app at the local copy of its data next to the tasks (``scripts/get_gaia2.sh``), unless
    ``DEMO_FS_PATH`` is set; returns the path used, None for ARE's default (Hugging Face, rate-limited)."""
    fs = os.environ.get("DEMO_FS_PATH") or local_filesystem(task_dir)
    if fs and not str(fs).startswith(("hf://", "http://", "https://")):
        use_filesystem(fs)
    return str(fs) if fs else None


def add_arguments(p: argparse.ArgumentParser) -> None:
    """The options of ``subagents-bench gaia2-tasks``."""
    p.add_argument("--out", required=True, metavar="DIR", help="the task dirs' root (one dir per scenario)")
    p.add_argument("--parquet", metavar="FILE",
                   help="the split's parquet (default: download it to DIR/../gaia2-time-validation-REV.parquet)")
    p.add_argument("--revision", default=DEFAULT_REVISION, metavar="REV",
                   help=f"the {DATASET} commit (default {DEFAULT_REVISION}); recorded in each task's meta.json")
    p.add_argument("--only", nargs="+", metavar="ID", help="only these scenarios (e.g. scenario_universe_27_daamy9)")
    p.add_argument("--filesystem", action="store_true",
                   help=f"also download the files of ARE's Files app ({FS_DATASET}/{FS_ROOT}, about 260 MB) to "
                        f"DIR/../gaia2-filesystem-{FS_REVISION[:7]}...: scenarios then load without the network")


def run(args: argparse.Namespace) -> int:
    """``subagents-bench gaia2-tasks``: 0, or 1 when a download or the parquet fails."""
    t0 = time.time()
    try:
        if args.parquet:
            parquet = Path(args.parquet)
            if args.revision == DEFAULT_REVISION and parquet.stat().st_size != PARQUET_SIZE:
                print(f"[FAIL] {parquet} is not the {DEFAULT_REVISION[:7]} parquet ({PARQUET_SIZE} bytes): "
                      "pass its --revision", file=sys.stderr)
                return 1
        else:
            parquet = download_parquet(args.out, args.revision)
        written: list[str] = []
        dirs = write_tasks(parquet, args.out, args.revision, args.only, log=written.append)
        print(f"[OK] {len(dirs)} Gaia2 {CONFIG} tasks in {os.path.abspath(args.out)} ({len(written)} written, "
              f"{len(dirs) - len(written)} unchanged; {time.time() - t0:.0f}s; from {parquet})", flush=True)
        if args.filesystem:
            dest = download_filesystem(filesystem_dir(args.out), log=lambda line: print(f"  {line}", flush=True))
            print(f"[OK] the Files app's files in {dest} (found next to the tasks by "
                  f"subagents_bench.gaia2.tasks.local_filesystem; elsewhere: DEMO_FS_PATH={dest})")
    except (OSError, ValueError, httpx.HTTPError) as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="subagents-bench gaia2-tasks",
                                description="Write Gaia2's time split as harbor tasks, one dir per scenario.")
    add_arguments(p)
    return run(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
