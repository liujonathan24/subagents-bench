"""Gaia2 task dirs (subagents_bench.gaia2.tasks): layout, harbor's own loader, idempotent rewrites, the scenario's
checksum, the downloads (against a fake Hugging Face), ARE's Files app on a local copy, and scripts/get_gaia2.sh."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tomllib
from pathlib import Path

import httpx
import pytest

from subagents_bench.gaia2 import tasks

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")

REPO = Path(__file__).resolve().parents[1]
ROWS = [
    {"id": "0736_aaa", "scenario_id": "scenario_universe_27_daamy9", "split": "validation",
     "data": json.dumps({"metadata": {"id": "a"}, "events": [], "note": "Schönberger"})},
    {"id": "0737_bbb", "scenario_id": "scenario_universe_22_qprgwp", "split": "validation",
     "data": json.dumps({"metadata": {"id": "b"}, "events": [1, 2]})},
]
FILES = {"task.toml", "instruction.md", "environment/.keep", "tests/test.sh", "tests/gaia2/meta.json",
         "tests/gaia2/scenario.json.gz"}


def make_parquet(path: Path, rows: list[dict]) -> Path:
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def files_of(d: Path) -> set[str]:
    return {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}


def stamps(root: Path) -> dict[str, tuple[int, int]]:
    return {p.relative_to(root).as_posix(): (p.stat().st_ino, p.stat().st_mtime_ns) for p in root.rglob("*")}


def test_task_name():
    assert tasks.task_name("scenario_universe_27_daamy9") == "gaia2-time__universe_27_daamy9"
    assert tasks.task_name("universe_27_daamy9") == "gaia2-time__universe_27_daamy9"
    assert tasks.TASK_PREFIX == "gaia2-time__"
    for bad in ("scenario_../x", "scenario_a/b", "", "scenario_"):
        with pytest.raises(ValueError):
            tasks.task_name(bad)


def test_task_dirs_load_in_harbor(tmp_path):
    harbor_task = pytest.importorskip("harbor.models.task.task")
    out = tmp_path / "tasks"
    dirs = tasks.write_tasks(make_parquet(tmp_path / "t.parquet", ROWS), out, "rev1")
    assert [d.name for d in dirs] == ["gaia2-time__universe_27_daamy9", "gaia2-time__universe_22_qprgwp"]
    d = dirs[0]
    assert files_of(d) == FILES and os.access(d / "tests/test.sh", os.X_OK)
    toml = tomllib.loads((d / "task.toml").read_text())
    assert toml["name"] == d.name
    assert toml["metadata"] == {"benchmark": "gaia2", "config": "time", "split": "validation",
                                "scenario_id": "scenario_universe_27_daamy9", "row_id": "0736_aaa", "n_subtasks": 1}
    assert (toml["agent"], toml["verifier"]) == ({"timeout_sec": 1800}, {"timeout_sec": 600})
    task = harbor_task.Task(d)  # harbor's own loader validates task.toml (TaskConfig) and the required files
    assert harbor_task.Task.is_valid_dir(d) and task.name == d.name and task.instruction == tasks.INSTRUCTION
    assert task.config.agent.timeout_sec == 1800 and task.config.verifier.timeout_sec == 600
    assert task.config.metadata["scenario_id"] == "scenario_universe_27_daamy9"
    assert "\n" not in tasks.INSTRUCTION.rstrip("\n") and "2024-10-15 07:00 UTC (a Tuesday)" in tasks.INSTRUCTION
    data = ROWS[0]["data"].encode()
    assert tasks.load_meta(d) == {"dataset": "meta-agents-research-environments/gaia2", "config": "time",
                                  "split": "validation", "revision": "rev1", "row_id": "0736_aaa",
                                  "scenario_id": "scenario_universe_27_daamy9",
                                  "sha256": hashlib.sha256(data).hexdigest()}
    gz = (d / tasks.SCENARIO_FILE).read_bytes()
    assert gz[4:8] == b"\0\0\0\0" and gzip.decompress(gz) == data  # mtime 0: the same bytes on every run
    assert tasks.load_scenario_json(d) == ROWS[0]["data"]
    assert tasks.is_gaia2_task(d) and not tasks.is_gaia2_task(tmp_path)


def test_rewrites_only_what_changed(tmp_path):
    out, log = tmp_path / "tasks", []
    parquet = make_parquet(tmp_path / "t.parquet", ROWS)
    a, b = tasks.write_tasks(parquet, out, "rev1")
    before = stamps(out)
    assert tasks.write_tasks(parquet, out, "rev1", log=log.append) == [a, b] and log == []
    assert stamps(out) == before  # nothing touched
    changed = [dict(ROWS[0]), ROWS[1]]
    changed[0]["data"] = json.dumps({"metadata": {"id": "a2"}})
    tasks.write_tasks(make_parquet(tmp_path / "t2.parquet", changed), out, "rev1", log=log.append)
    assert log == [f"wrote {a}"] and tasks.load_scenario_json(a) == changed[0]["data"]
    assert {k: v for k, v in stamps(out).items() if k.startswith(b.name)} == \
           {k: v for k, v in before.items() if k.startswith(b.name)}
    # a stray file, a lost executable bit, a damaged scenario: each makes the dir rewritten
    (b / "tests" / "extra.txt").write_text("x")
    (a / "tests/test.sh").chmod(0o644)
    log.clear()
    tasks.write_tasks(parquet, out, "rev1", log=log.append)
    assert sorted(log) == sorted([f"wrote {a}", f"wrote {b}"]) and files_of(b) == FILES
    assert os.access(a / "tests/test.sh", os.X_OK) and tasks.load_scenario_json(a) == ROWS[0]["data"]
    (a / tasks.SCENARIO_FILE).write_bytes(b"not gzip")
    log.clear()
    tasks.write_tasks(parquet, out, "rev1", log=log.append)
    assert log == [f"wrote {a}"] and tasks.load_scenario_json(a) == ROWS[0]["data"]
    log.clear()
    (out / f".{a.name}.x1y2").mkdir()  # a dir an interrupted run left half-built
    tasks.write_tasks(parquet, out, "rev2", log=log.append)  # meta.json records the revision
    assert len(log) == 2 and tasks.load_meta(a)["revision"] == "rev2"
    assert sorted(p.name for p in out.iterdir()) == sorted([a.name, b.name])  # no temporary dirs left


def test_only_and_bad_parquets(tmp_path):
    parquet = make_parquet(tmp_path / "t.parquet", ROWS)
    dirs = tasks.write_tasks(parquet, tmp_path / "o1", "r", only=["scenario_universe_22_qprgwp"])
    assert [d.name for d in dirs] == ["gaia2-time__universe_22_qprgwp"]
    assert [p.name for p in (tmp_path / "o1").iterdir()] == ["gaia2-time__universe_22_qprgwp"]
    assert len(tasks.write_tasks(parquet, tmp_path / "o2", "r", only=["universe_22_qprgwp",
                                                                       "gaia2-time__universe_27_daamy9"])) == 2
    with pytest.raises(ValueError, match="scenario_nope"):
        tasks.write_tasks(parquet, tmp_path / "o3", "r", only=["scenario_universe_22_qprgwp", "scenario_nope"])
    with pytest.raises(ValueError, match="twice"):
        tasks.write_tasks(make_parquet(tmp_path / "dup.parquet", [ROWS[0], ROWS[0]]), tmp_path / "o4", "r")
    with pytest.raises(ValueError, match="usable"):
        bad = [ROWS[0], {**ROWS[1], "scenario_id": "scenario_../x"}]
        tasks.write_tasks(make_parquet(tmp_path / "bad.parquet", bad), tmp_path / "o5", "r")
    assert not any((tmp_path / o).exists() for o in ("o3", "o4", "o5"))  # checked before anything is written


def test_load_scenario_json_checks_the_sha256(tmp_path):
    (d,) = tasks.write_tasks(make_parquet(tmp_path / "t.parquet", ROWS[:1]), tmp_path / "tasks", "r")
    (d / tasks.SCENARIO_FILE).write_bytes(gzip.compress(b'{"other": 1}'))
    with pytest.raises(ValueError, match="differs from meta.json"):
        tasks.load_scenario_json(d)
    (d / tasks.SCENARIO_FILE).write_bytes(b"\x1f\x8b\x08garbage")
    with pytest.raises(ValueError, match="gzip"):
        tasks.load_scenario_json(d)


def test_cli_with_a_local_parquet(tmp_path, capsys):
    parquet = make_parquet(tmp_path / "t.parquet", ROWS)
    out = tmp_path / "tasks"
    assert tasks.main(["--out", str(out), "--parquet", str(parquet), "--revision", "r1"]) == 0
    assert "[OK] 2 Gaia2 time tasks" in capsys.readouterr().out
    assert tasks.main(["--out", str(out), "--parquet", str(parquet), "--revision", "r1", "--only",
                       "scenario_universe_27_daamy9"]) == 0
    assert "(0 written, 1 unchanged" in capsys.readouterr().out
    # the default revision's parquet has a known size: another file needs its own --revision
    assert tasks.main(["--out", str(out), "--parquet", str(parquet)]) == 1
    assert "pass its --revision" in capsys.readouterr().err
    assert tasks.main(["--out", str(out), "--parquet", str(parquet), "--revision", "r1", "--only", "x"]) == 1


class FakeHF:
    """Hugging Face's tree API and resolve URLs over a dict of files; counts the requests per kind."""

    def __init__(self, files: dict[str, bytes], *, lfs: set[str] = frozenset(), page: int = 0,
                 fail_first: int = 0, corrupt: set[str] = frozenset()):
        self.files, self.lfs, self.page, self.fail_first, self.corrupt = files, lfs, page, fail_first, corrupt
        self.calls: list[str] = []

    def entries(self) -> list[dict]:
        out, dirs = [], set()
        for path, data in self.files.items():
            parts = path.split("/")
            for i in range(2, len(parts)):
                dirs.add("/".join(parts[:i]))
            if path in self.lfs:
                out.append({"type": "file", "path": path, "size": len(data), "oid": "x",
                            "lfs": {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)}})
            else:
                oid = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
                out.append({"type": "file", "path": path, "size": len(data), "oid": oid})
        return [{"type": "directory", "path": d, "size": 0, "oid": "d"} for d in sorted(dirs)] + out

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.calls.append(f"{request.method} {request.url.path}")
        if self.fail_first > 0:
            self.fail_first -= 1
            return httpx.Response(429, headers={"retry-after": "0"})
        if "/api/datasets/" in url:
            entries = self.entries()
            start = int(request.url.params.get("cursor", 0))
            stop = start + self.page if self.page else len(entries)
            headers = {}
            if stop < len(entries):
                headers["link"] = f'<{request.url.copy_merge_params({"cursor": stop})}>; rel="next"'
            return httpx.Response(200, json=entries[start:stop], headers=headers)
        for path, data in self.files.items():
            if request.url.path.endswith("/" + path):  # the path decoded: "a%20b.txt" is "a b.txt"
                if request.method == "HEAD":
                    return httpx.Response(302, headers={"x-linked-size": str(len(data)), "location": "https://cdn/x",
                                                        "x-linked-etag": f'"{hashlib.sha256(data).hexdigest()}"'})
                return httpx.Response(200, content=b"X" * len(data) if path in self.corrupt else data)
        return httpx.Response(404)


@pytest.fixture
def fake_hf(monkeypatch):
    """Install a FakeHF as every download's transport; no sleeping between retries."""
    def install(fake: FakeHF) -> FakeHF:
        monkeypatch.setattr(tasks, "_client", lambda: httpx.Client(transport=httpx.MockTransport(fake),
                                                                   follow_redirects=True))
        return fake
    monkeypatch.setattr(tasks.time, "sleep", lambda s: None)
    return install


def test_cli_downloads_the_parquet_once(tmp_path, fake_hf, capsys, monkeypatch):
    data = make_parquet(tmp_path / "src.parquet", ROWS).read_bytes()
    out = tmp_path / "gaia2-time" / "tasks"
    fake = fake_hf(FakeHF({"time/validation-00000-of-00001.parquet": data}, fail_first=1))
    assert tasks.main(["--out", str(out), "--revision", "abc"]) == 0
    dest = tmp_path / "gaia2-time" / "gaia2-time-validation-abc.parquet"
    assert tasks.parquet_path(out, "abc") == dest and dest.read_bytes() == data
    assert tasks.load_meta(out / "gaia2-time__universe_27_daamy9")["revision"] == "abc"
    assert [c.split()[0] for c in fake.calls] == ["HEAD", "HEAD", "GET"]  # a 429, then the size, then the file
    fake.calls.clear()
    assert tasks.main(["--out", str(out), "--revision", "abc"]) == 0 and fake.calls == ["HEAD /datasets/"
           "meta-agents-research-environments/gaia2/resolve/abc/time/validation-00000-of-00001.parquet"]
    # the pinned revision needs no request when its file is there with the pinned size
    monkeypatch.setattr(tasks, "PARQUET_SIZE", len(data))
    monkeypatch.setattr(tasks, "PARQUET_SHA256", hashlib.sha256(data).hexdigest())
    fake.calls.clear()
    assert tasks.download_parquet(out) == tasks.parquet_path(out) and [c.split()[0] for c in fake.calls] == ["GET"]
    assert tasks.download_parquet(out) == tasks.parquet_path(out) and len(fake.calls) == 1
    # a download whose hash differs leaves no file
    monkeypatch.setattr(tasks, "PARQUET_SHA256", "0" * 64)
    tasks.parquet_path(out).unlink()
    with pytest.raises(ValueError, match="hash"):
        tasks.download_parquet(out)
    assert not tasks.parquet_path(out).exists() and not list(tmp_path.glob("gaia2-time/*.part"))
    capsys.readouterr()


FS = {"demo_filesystem/Documents/news/a b.txt": b"hello news",
      "demo_filesystem/Pictures/Personal/p.jpg": b"\xff\xd8" + b"\0" * 998,
      "demo_filesystem/Downloads/empty.mp3": b""}


def test_download_filesystem(tmp_path, fake_hf):
    fake = fake_hf(FakeHF(FS, lfs={"demo_filesystem/Pictures/Personal/p.jpg"}, page=2))
    entries = tasks.filesystem_files("rev")
    assert sum(e["type"] == "file" for e in entries) == 3 and {"path": "Documents", "type": "directory",
                                                               "size": 0} in entries
    out = tmp_path / "gaia2-time" / "tasks"
    dest = tasks.filesystem_dir(out, "rev")
    assert dest == tmp_path / "gaia2-time" / "gaia2-filesystem-rev"
    task_dir = out / "gaia2-time__x"
    assert tasks.local_filesystem(task_dir, "rev") is None
    log: list[str] = []
    assert tasks.download_filesystem(dest, "rev", log=log.append) == dest and len(log) == 3
    assert (dest / "Documents/news/a b.txt").read_bytes() == b"hello news"
    assert (dest / "Pictures/Personal/p.jpg").stat().st_size == 1000 and (dest / "Downloads/empty.mp3").is_file()
    assert tasks.local_filesystem(task_dir, "rev") == dest
    assert json.loads((tmp_path / "gaia2-time" / "gaia2-filesystem-rev.json").read_text())["files"] == 3
    fake.calls.clear()
    log.clear()
    (dest / "Documents/news/a b.txt").write_bytes(b"HELLO NEWS")  # same size, other content: fetched again
    tasks.download_filesystem(dest, "rev", log=log.append)
    assert log == ["downloaded Documents/news/a b.txt (10 bytes)"]
    assert (dest / "Documents/news/a b.txt").read_bytes() == b"hello news"
    # a subset is not a complete copy; a file that arrives damaged is not kept
    other = tmp_path / "other"
    tasks.download_filesystem(other, "rev", files=[e for e in entries if e["path"].startswith("Documents")])
    assert files_of(other) == {"Documents/news/a b.txt"} and not (tmp_path / "other.json").exists()
    fake.corrupt = {"demo_filesystem/Pictures/Personal/p.jpg"}
    with pytest.raises(ValueError, match="hash"):
        tasks.download_filesystem(tmp_path / "bad", "rev")
    assert not (tmp_path / "bad/Pictures/Personal/p.jpg").exists() and not (tmp_path / "bad.json").exists()


def test_use_filesystem_backs_the_files_app_offline(tmp_path, monkeypatch):
    """ARE's Files app reads a local copy set by use_filesystem (after ARE was imported), without the network."""
    sfs = pytest.importorskip("are.simulation.apps.sandbox_file_system")
    config = pytest.importorskip("are.simulation.config")
    init = sfs.SandboxLocalFileSystem.__init__
    monkeypatch.setattr(init, "__defaults__", init.__defaults__)  # restored after the test
    monkeypatch.setattr(config, "DEMO_FS_PATH", config.DEMO_FS_PATH)
    monkeypatch.setattr(sfs, "DEMO_FS_PATH", sfs.DEMO_FS_PATH)
    monkeypatch.delenv("DEMO_FS_PATH", raising=False)
    snap = tmp_path / "gaia2-filesystem-rev"
    (snap / "Documents").mkdir(parents=True)
    (snap / "Documents/a.txt").write_text("hello")
    (snap / "Pictures").mkdir()
    (snap / "Pictures/b.jpg").write_bytes(b"\0" * 1000)
    tasks.use_filesystem(snap)
    assert os.environ["DEMO_FS_PATH"] == str(snap) and config.DEMO_FS_PATH == str(snap)

    def no_network(*args, **kwargs):
        raise OSError("no network in this test")
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    (tmp_path / "sandbox").mkdir()
    fs = sfs.SandboxLocalFileSystem(name="Files", sandbox_dir=str(tmp_path / "sandbox"))
    assert fs.state_directory == str(snap)
    tree = {"name": "", "type": "directory", "children": [
        {"name": "Documents", "type": "directory", "children": [{"name": "a.txt", "type": "file"},
                                                                {"name": "missing.txt", "type": "file"}]},
        {"name": "Pictures", "type": "directory", "children": [{"name": "b.jpg", "type": "file"}]}]}
    fs.load_state({"files": tree})
    sizes = {Path(e["name"]).name: e["size"] for e in fs.ls("/Documents", detail=True)}
    assert sizes == {"a.txt": 5, "missing.txt": 0}  # a file the copy lacks stays empty, as with the dataset
    assert fs.info("/Pictures/b.jpg")["size"] == 1000
    assert fs.cat("/Documents/a.txt") in ("hello", b"hello")


def run_script(tmp_path: Path, *args: str, rc: int = 0) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run a copy of get_gaia2.sh whose subagents-bench only logs its argv."""
    root, log = tmp_path / "repo", tmp_path / "calls.log"
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / ".venv/bin").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "scripts/get_gaia2.sh", root / "scripts")
    fake = root / ".venv/bin/subagents-bench"
    fake.write_text(f'#!/bin/sh\necho "subagents-bench $*" >> {log}\nexit {rc}\n')
    fake.chmod(0o755)
    log.write_text("")
    r = subprocess.run(["/bin/bash", str(root / "scripts/get_gaia2.sh"), *args], cwd=tmp_path, text=True,
                       capture_output=True)
    return r, log.read_text().splitlines()


def test_get_gaia2_script(tmp_path):
    path = REPO / "scripts/get_gaia2.sh"
    assert os.access(path, os.X_OK) and subprocess.run(["/bin/bash", "-n", str(path)]).returncode == 0
    r = subprocess.run(["/bin/bash", str(path), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "scripts/get_gaia2.sh" in r.stdout and "set -euo" not in r.stdout
    base = tmp_path.resolve()
    r, calls = run_script(tmp_path)
    default = base / "gaia2-time" / "tasks"
    assert r.returncode == 0 and calls == [f"subagents-bench gaia2-tasks --out {default} --filesystem"]
    assert f"[OK] Gaia2 time tasks in {default}" in r.stdout
    r, calls = run_script(tmp_path, "elsewhere/t", "--no-filesystem")
    assert r.returncode == 0 and calls == [f"subagents-bench gaia2-tasks --out {base / 'elsewhere' / 't'}"]
    r, calls = run_script(tmp_path, rc=1)
    assert r.returncode == 1 and "[OK]" not in r.stdout
    r, calls = run_script(tmp_path, "--bogus")
    assert r.returncode == 2 and calls == []
