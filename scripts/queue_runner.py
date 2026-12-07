"""Two-slot queue runner for the remaining pipeline; state is saved on every change.

Jobs come from ``results/queue/queue.json`` and run with at most two at a time:
as soon as a slot frees, the next job whose dependencies are all `done` starts.
Two kinds of job are supported:

  * ``external`` -- a process already running elsewhere, tracked by pid. It
    occupies a slot and completes when its pid disappears;
  * ``cmd`` -- an argv list this runner spawns (``cwd`` defaults to the repo;
    the token ``python`` is replaced with this interpreter).

Every transition is written atomically to ``state.json`` and rendered into
``status.md``, so stopping the runner at any moment loses nothing: ``--resume``
is the default behaviour on the next start (interrupted work is re-queued,
children still alive are re-adopted, finished work stays finished). All local
jobs are regeneration scripts, so re-running one is always safe.

Usage:
    python scripts/queue_runner.py              # start (or resume) the queue
    python scripts/queue_runner.py --status     # print status.md and exit
    python scripts/queue_runner.py --retry-failed  # re-queue failed/blocked
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
QDIR = ROOT / "results" / "queue"
QUEUE_PATH = QDIR / "queue.json"
STATE_PATH = QDIR / "state.json"
STATUS_PATH = QDIR / "status.md"
LOG_DIR = QDIR / "logs"
TICK = 2.0
HISTORY_CAP = 300
STILL_ACTIVE = 259

if os.name == "nt":
    _k32 = ctypes.windll.kernel32
    _k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    _k32.OpenProcess.restype = ctypes.c_void_p
    _k32.GetExitCodeProcess.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    _k32.GetExitCodeProcess.restype = ctypes.c_int
    _k32.CloseHandle.argtypes = [ctypes.c_void_p]


def now_utc() -> str:
    return (datetime.now(UTC).isoformat(timespec="seconds")
            .replace("+00:00", "Z"))


def now_local() -> str:
    return datetime.now().strftime("%H:%M:%S")


def pid_alive(pid: Any) -> bool:
    """True while the process exists (Windows: OpenProcess + exit code)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    # PROCESS_QUERY_LIMITED_INFORMATION: works without full access rights
    h = _k32.OpenProcess(0x1000, False, pid)
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = _k32.GetExitCodeProcess(h, ctypes.byref(code))
    _k32.CloseHandle(h)
    return bool(ok) and code.value == STILL_ACTIVE


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _elapsed(started: str | None, ended: str | None) -> str:
    if not started:
        return ""
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    try:
        t0 = datetime.strptime(started, fmt)
        t1 = (datetime.strptime(ended, fmt) if ended
              else datetime.now(UTC).replace(tzinfo=None))
    except ValueError:
        return ""
    secs = int((t1 - t0).total_seconds())
    if secs < 0:
        return ""
    if secs < 3600:
        return f"{secs // 60}m{secs % 60:02d}s"
    return f"{secs // 3600}h{(secs % 3600) // 60:02d}m"


class Runner:
    def __init__(self) -> None:
        cfg = read_json(QUEUE_PATH, None)
        if not isinstance(cfg, dict) or "jobs" not in cfg:
            raise SystemExit(f"[queue] ABORT: {QUEUE_PATH} is missing or invalid")
        self.cfg = cfg
        self.jobs: dict[str, dict] = {j["id"]: j for j in cfg["jobs"]}
        self.workers = int(cfg.get("workers", 2))
        self.state: dict = read_json(STATE_PATH, None) or {}
        self.state.setdefault("jobs", {})
        self.state.setdefault("history", [])
        self.procs: dict[str, subprocess.Popen] = {}
        self.handles: dict[str, Any] = {}
        self.stop = False
        self._merge_state()

    # ------------------------------------------------------------- state
    def _fresh(self, job: dict) -> dict:
        status, note, pid = "pending", "", None
        if job.get("kind") == "external":
            pid = job.get("pid")
            if pid_alive(pid):
                status, note = "running", "tracked from runner start"
            else:
                status, note = "done", "already finished before the runner started"
        return {"status": status, "started": now_utc() if status == "running" else None,
                "ended": None, "exit": None, "pid": pid, "log": None,
                "attempts": 0, "note": note}

    def _merge_state(self) -> None:
        """queue.json defines what exists; the saved state says how far it got."""
        for jid in [k for k in self.state["jobs"] if k not in self.jobs]:
            del self.state["jobs"][jid]
            self._event(jid, "removed", "dropped from queue.json")
        for jid, job in self.jobs.items():
            j = self.state["jobs"].get(jid)
            if j is None:
                self.state["jobs"][jid] = self._fresh(job)
                continue
            if j["status"] == "interrupted":
                j["status"], j["pid"] = "pending", None
                self._event(jid, "re-queued", "interrupted by the previous stop")
            elif j["status"] == "running":
                if job.get("kind") == "external":
                    if not pid_alive(job.get("pid")):
                        j["status"], j["ended"] = "done", now_utc()
                        j["note"] = "external finished while the runner was stopped"
                        self._event(jid, "done", j["note"])
                elif pid_alive(j.get("pid")):
                    j["note"] = "re-adopted after a runner restart"
                    self._event(jid, "re-adopt", f"pid {j['pid']} still alive")
                else:
                    j["status"], j["pid"] = "pending", None
                    self._event(jid, "re-queued",
                                "child died with the previous runner; re-running")

    def _event(self, jid: str, kind: str, detail: str = "") -> None:
        self.state["history"].append(
            {"ts": now_utc(), "job": jid, "event": kind, "detail": detail})
        self.state["history"] = self.state["history"][-HISTORY_CAP:]
        print(f"[queue] {now_local()} {jid}: {kind}"
              + (f" -- {detail}" if detail else ""), flush=True)

    def save(self) -> None:
        self.state["updated"] = now_utc()
        self.state["workers"] = self.workers
        self.state["running"] = [k for k, v in self.state["jobs"].items()
                                 if v["status"] == "running"]
        atomic_write(STATE_PATH, json.dumps(self.state, indent=1))
        atomic_write(STATUS_PATH, self._render_status())

    def _detail(self, job: dict, j: dict) -> str:
        bits = [job.get("label", "")]
        if j.get("exit") is not None:
            bits.append(f"exit={j['exit']}")
        el = _elapsed(j.get("started"), j.get("ended"))
        if el:
            bits.append(f"elapsed {el}")
        if j.get("pid") and job.get("kind") == "cmd":
            bits.append(f"pid {j['pid']}")
        if j.get("note"):
            bits.append(j["note"])
        return " -- ".join(b for b in bits if b)

    def _render_status(self) -> str:
        jobs = self.state["jobs"]
        counts: dict[str, int] = {}
        for j in jobs.values():
            counts[j["status"]] = counts.get(j["status"], 0) + 1
        used = counts.get("running", 0)
        lines = [
            "# Queue status -- two-slot runner",
            "",
            f"* updated {now_local()} local ({self.state.get('updated', '?')} UTC); "
            "state is saved on every transition, so a stop loses nothing",
            f"* slots {used}/{self.workers} in use -- "
            + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
            "",
            "| # | job | status | detail |",
            "|---|---|---|---|",
        ]
        for i, (jid, job) in enumerate(self.jobs.items(), 1):
            j = jobs.get(jid, {})
            lines.append(f"| {i} | `{jid}` | **{j.get('status', '?')}** | "
                         f"{self._detail(job, j)} |")
        lines += ["", "Recent events:", ""]
        for e in self.state["history"][-8:]:
            lines.append(f"* {e['ts']} `{e['job']}` {e['event']}"
                         + (f" -- {e['detail']}" if e["detail"] else ""))
        lines += ["", "Cmd-job logs: `results/queue/logs/<job>.log`.", ""]
        return "\n".join(lines)

    # -------------------------------------------------------- scheduling
    def _finish_cmd(self, jid: str, rc: int) -> None:
        j = self.state["jobs"][jid]
        j["status"] = "done" if rc == 0 else "failed"
        j["ended"], j["exit"] = now_utc(), rc
        j["note"] = ""
        self._event(jid, j["status"], f"exit={rc}")
        fh = self.handles.pop(jid, None)
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
        self.procs.pop(jid, None)
        self.save()

    def _sweep(self) -> int:
        """Retire finished jobs; return how many slots are occupied."""
        used = 0
        for jid, j in list(self.state["jobs"].items()):
            if j["status"] != "running":
                continue
            job = self.jobs.get(jid)
            if job is None:
                continue
            if job.get("kind") == "external":
                if pid_alive(job.get("pid")):
                    used += 1
                else:
                    j["status"], j["ended"] = "done", now_utc()
                    j["note"] = "external process exited (exit code not tracked)"
                    self._event(jid, "done", j["note"])
                    self.save()
                continue
            p = self.procs.get(jid)
            if p is not None:
                rc = p.poll()
                if rc is None:
                    used += 1
                else:
                    self._finish_cmd(jid, rc)
                continue
            # re-adopted child from a previous runner instance
            if pid_alive(j.get("pid")):
                used += 1
            else:
                j["status"], j["ended"] = "failed", now_utc()
                j["note"] = ("re-adopted child exited with an unknown code; "
                             "--retry-failed re-runs it")
                self._event(jid, "failed", j["note"])
                self.save()
        return used

    def _deps(self, jid: str) -> str:
        """'ready' when every dependency is done, 'blocked' when one failed."""
        waiting = False
        for dep in self.jobs[jid].get("deps", []):
            ds = self.state["jobs"].get(dep, {}).get("status", "pending")
            if ds == "done":
                continue
            if ds in ("failed", "blocked"):
                return "blocked"
            waiting = True
        return "wait" if waiting else "ready"

    def _start(self, jid: str) -> None:
        job, j = self.jobs[jid], self.state["jobs"][jid]
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"{jid}.log"
        fh = open(log_path, "ab")
        argv = [sys.executable if a == "python" else a for a in job["cmd"]]
        cwd = Path(job.get("cwd", "."))
        if not cwd.is_absolute():
            cwd = ROOT / cwd
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        p = subprocess.Popen(argv, cwd=str(cwd), stdout=fh,
                             stderr=subprocess.STDOUT, env=env)
        self.procs[jid], self.handles[jid] = p, fh
        j.update({"status": "running", "started": now_utc(), "ended": None,
                  "exit": None, "pid": p.pid,
                  "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
                  "attempts": int(j.get("attempts", 0)) + 1, "note": ""})
        self._event(jid, "start", f"pid {p.pid}: {' '.join(argv)}")
        self.save()

    def _schedule(self) -> None:
        used = self._sweep()
        for jid, job in self.jobs.items():
            if used >= self.workers:
                break
            j = self.state["jobs"].get(jid)
            if j is None or j["status"] != "pending":
                continue
            if job.get("kind") == "external":
                # born running (or done) in _merge_state; re-check in case the
                # pid appeared after the queue file was edited
                if pid_alive(job.get("pid")):
                    j.update({"status": "running", "started": now_utc(),
                              "pid": job.get("pid"), "note": "tracked"})
                    self._event(jid, "start", f"external pid {job.get('pid')}")
                    self.save()
                    used += 1
                else:
                    j.update({"status": "done", "ended": now_utc(),
                              "note": "external not running"})
                    self.save()
                continue
            d = self._deps(jid)
            if d == "blocked":
                j["status"] = "blocked"
                j["note"] = "a dependency did not finish"
                self._event(jid, "blocked", j["note"])
                self.save()
                continue
            if d == "wait":
                continue
            self._start(jid)
            used += 1

    def _settled(self) -> bool:
        return all(j["status"] in ("done", "failed", "blocked")
                   for j in self.state["jobs"].values())

    # -------------------------------------------------------------- loop
    def _on_stop(self, signum: int, _frame: Any) -> None:
        self.stop = True
        print(f"[queue] {now_local()} stop requested (signal {signum}) -- "
              "saving state", flush=True)

    def _shutdown(self) -> None:
        for jid, p in list(self.procs.items()):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
                j = self.state["jobs"][jid]
                if j["status"] == "running":
                    j["status"], j["ended"] = "interrupted", now_utc()
                    j["note"] = "runner stopped; re-queued on the next start"
                    self._event(jid, "interrupted", j["note"])
            else:
                self._finish_cmd(jid, p.returncode)
        for fh in self.handles.values():
            try:
                fh.close()
            except OSError:
                pass
        self.save()

    def run(self) -> int:
        signal.signal(signal.SIGINT, self._on_stop)
        signal.signal(signal.SIGTERM, self._on_stop)
        self.save()
        try:
            while not self.stop:
                self._schedule()
                if self._settled():
                    break
                time.sleep(TICK)
        finally:
            self._shutdown()
        counts: dict[str, int] = {}
        for j in self.state["jobs"].values():
            counts[j["status"]] = counts.get(j["status"], 0) + 1
        print("[queue] finished: " + ", ".join(f"{k}={v}" for k, v in
                                                sorted(counts.items())), flush=True)
        return 0 if set(counts) <= {"done"} else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="two-slot queue runner")
    ap.add_argument("--status", action="store_true",
                    help="print status.md and exit")
    ap.add_argument("--retry-failed", action="store_true",
                    help="re-queue failed/blocked cmd jobs before running")
    args = ap.parse_args()
    if args.status:
        print(STATUS_PATH.read_text(encoding="utf-8")
              if STATUS_PATH.exists() else "[queue] no status yet")
        return 0
    r = Runner()
    if args.retry_failed:
        for jid, j in r.state["jobs"].items():
            if j["status"] in ("failed", "blocked") \
                    and r.jobs.get(jid, {}).get("kind") == "cmd":
                j["status"], j["note"] = "pending", ""
                r._event(jid, "re-queued", "--retry-failed")
        r.save()
    pending = sum(1 for j in r.state["jobs"].values()
                  if j["status"] in ("pending", "running", "interrupted"))
    print(f"[queue] {len(r.jobs)} jobs, workers={r.workers}, "
          f"{pending} not yet finished; state {STATE_PATH}", flush=True)
    return r.run()


if __name__ == "__main__":
    raise SystemExit(main())
