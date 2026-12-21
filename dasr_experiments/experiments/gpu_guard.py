"""GPU guard for timing runs on the shared lab server.

Other people's jobs share the lab GPUs. A process of theirs that only holds memory does not
change our timings, but one that computes does. This guard watches the GPUs that a timing
run uses and tells the run when the measurements are clean.

Server (lab server, from dasr_experiments/, before any timing run):
  nohup python experiments/gpu_guard.py serve --gpus 1,2 > gpu_guard.log 2>&1 &
Every second it reads `nvidia-smi pmon` and calls a GPU process *foreign* if its command line
does not match --allow (our cloud and edge programs). The state turns BUSY as soon as a
foreign process computes (SM >= --threshold percent) in two consecutive samples, and back to
CLEAN after --quiet seconds without foreign computation. Every BUSY period increments a
counter. The state is served as one line, "CLEAN <count>" or "BUSY <count>", on
127.0.0.1:--port (default 7001; a rented edge reaches it through the reverse SSH tunnel), and
every change is logged to outputs/gpu_guard/events.csv.

Client (inside the experiment drivers):
  g = GuardClient("127.0.0.1:7001")
  c0 = g.wait_clean()            # blocks while BUSY
  ... one timed measurement ...
  if not g.still_clean(c0): redo # a BUSY period began during the measurement
still_clean() first waits --settle seconds, longer than the guard needs to notice foreign
computation, so a period that began just before the end of a measurement is not missed.

Check without a run:  python experiments/gpu_guard.py status [--addr 127.0.0.1:7001]
Self-test (no GPU):   python experiments/gpu_guard.py selftest
"""
from __future__ import annotations

import argparse
import csv
import re
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALLOW = r"dasr_framework\.cloud|exp26_controller_traces|exp22_(cloud|edge)\.py"


# ------------------------------------------------------------------ parsing
def parse_pmon(text):
    """Rows of `nvidia-smi pmon -c 1 -s u` -> list of (gpu index, pid, sm percent)."""
    out = []
    for line in text.splitlines():
        f = line.split()
        if not f or f[0].startswith("#") or len(f) < 4:
            continue
        try:
            gpu = int(f[0])
        except ValueError:
            continue
        if f[1] == "-":            # GPU without processes
            continue
        try:
            pid = int(f[1])
        except ValueError:
            continue
        sm = 0.0 if f[3] == "-" else float(f[3])
        out.append((gpu, pid, sm))
    return out


def cmdline(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return ""                  # unreadable (other namespace / gone): treated as foreign


def foreign_active(rows, gpus, allow_re, threshold, cmd_of=cmdline):
    """The foreign processes on the watched GPUs that compute: [(gpu, pid, sm, cmd)]."""
    hits = []
    for gpu, pid, sm in rows:
        if gpu not in gpus or sm < threshold:
            continue
        cmd = cmd_of(pid)
        if cmd and allow_re.search(cmd):
            continue
        hits.append((gpu, pid, sm, cmd[:120]))
    return hits


# ------------------------------------------------------------------ state machine
class GuardState:
    def __init__(self, quiet_s, need=2):
        self.quiet_s, self.need = quiet_s, need
        self.busy, self.count = False, 0
        self.streak, self.last_foreign = 0, None
        self.lock = threading.Lock()

    def update(self, hits, now):
        """Feed one sample; returns 'BUSY', 'CLEAN' on a change, else None."""
        with self.lock:
            if hits:
                self.streak += 1
                self.last_foreign = now
            else:
                self.streak = 0
            if not self.busy and self.streak >= self.need:
                self.busy, self.count = True, self.count + 1
                return "BUSY"
            if self.busy and (self.last_foreign is None or now - self.last_foreign >= self.quiet_s):
                self.busy = False
                return "CLEAN"
            return None

    def line(self):
        with self.lock:
            return f"{'BUSY' if self.busy else 'CLEAN'} {self.count}\n"


# ------------------------------------------------------------------ server
def serve(a):
    gpus = {int(g) for g in a.gpus.split(",")}
    allow_re = re.compile(a.allow)
    state = GuardState(a.quiet)
    logdir = ROOT / "outputs" / "gpu_guard"
    logdir.mkdir(parents=True, exist_ok=True)
    events = logdir / "events.csv"
    new = not events.is_file()
    ev = open(events, "a", newline="")
    w = csv.writer(ev)
    if new:
        w.writerow(["time", "event", "count", "gpus", "foreign"])
    w.writerow([time.strftime("%F %T"), "START", state.count, a.gpus, ""])
    ev.flush()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.sendall(state.line().encode())

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", a.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"{time.strftime('%F %T')} guard: GPUs {sorted(gpus)}, allow /{a.allow}/, SM >= "
          f"{a.threshold}%, quiet {a.quiet:.0f} s, serving on 127.0.0.1:{a.port}", flush=True)
    last_hits = []
    while True:
        try:
            txt = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u"], capture_output=True,
                                 text=True, timeout=30).stdout
            hits = foreign_active(parse_pmon(txt), gpus, allow_re, a.threshold)
        except Exception as exc:  # noqa: BLE001  nvidia-smi hiccup: count as foreign (safe side)
            hits = [(-1, -1, 100.0, f"nvidia-smi failed: {exc!r}")]
        if hits:
            last_hits = hits
        change = state.update(hits, time.time())
        if change:
            info = "; ".join(f"GPU {g} pid {p} SM {s:.0f}% {c}" for g, p, s, c in last_hits)
            w.writerow([time.strftime("%F %T"), change, state.count, a.gpus,
                        info if change == "BUSY" else ""])
            ev.flush()
            print(f"{time.strftime('%F %T')} {change} (count {state.count}) {info if change == 'BUSY' else ''}",
                  flush=True)
        time.sleep(a.interval)


# ------------------------------------------------------------------ client
class GuardClient:
    def __init__(self, addr, settle_s=5.0, poll_s=15.0, log=print):
        host, port = addr.rsplit(":", 1)
        self.addr, self.settle_s, self.poll_s, self.log = (host, int(port)), settle_s, poll_s, log

    def state(self):
        """('CLEAN' | 'BUSY', count); retries while the guard (or its tunnel) is unreachable."""
        warned = False
        while True:
            try:
                with socket.create_connection(self.addr, timeout=10) as s:
                    st, cnt = s.recv(64).decode().split()
                    return st, int(cnt)
            except (OSError, ValueError) as exc:
                if not warned:
                    self.log(f"[guard] unreachable at {self.addr} ({exc!r}); waiting")
                    warned = True
                time.sleep(self.poll_s)

    def wait_clean(self):
        st, cnt = self.state()
        if st != "CLEAN":
            self.log(f"[guard] lab GPUs busy (another job computing); pausing  {time.strftime('%F %T')}")
            while st != "CLEAN":
                time.sleep(self.poll_s)
                st, cnt = self.state()
            self.log(f"[guard] lab GPUs clean again; resuming  {time.strftime('%F %T')}")
        return cnt

    def still_clean(self, count):
        time.sleep(self.settle_s)
        st, cnt = self.state()
        return st == "CLEAN" and cnt == count


def guarded(guard, fn, what, log=print):
    """Run fn() until it completes inside one clean period; returns its result."""
    if guard is None:
        return fn()
    while True:
        c0 = guard.wait_clean()
        res = fn()
        if guard.still_clean(c0):
            return res
        log(f"[guard] another job computed during {what}; discarding it and running it again")


# ------------------------------------------------------------------ self-test
def selftest():
    pmon = """# gpu         pid  type    sm   mem   enc   dec   jpg   ofa   command
# Idx           #   C/G     %     %     %     %     %     %   name
    0    2586997     C     35     4     -     -     -     -   llama-server
    1    2416273     C      -     -     -     -     -     -   python
    1    9001        C     80    20     -     -     -     -   python
    2    2416465     C      12    1     -     -     -     -   python
    2          -     -      -     -     -     -     -     -   -
"""
    rows = parse_pmon(pmon)
    assert rows == [(0, 2586997, 35.0), (1, 2416273, 0.0), (1, 9001, 80.0), (2, 2416465, 12.0)], rows
    cmds = {9001: "python -m dasr_framework.cloud --split 4", 2416465: "/mnt/x/harness-venv/bin/python run.py",
            2416273: "python idle.py", 2586997: "llama-server"}
    allow = re.compile(DEFAULT_ALLOW)
    hits = foreign_active(rows, {1, 2}, allow, 5.0, cmd_of=cmds.get)
    assert [h[1] for h in hits] == [2416465], hits      # GPU 0 not watched, idle and ours ignored
    s = GuardState(quiet_s=10)
    assert s.update(hits, 0) is None and s.line() == "CLEAN 0\n"     # one sample is not enough
    assert s.update(hits, 1) == "BUSY" and s.line() == "BUSY 1\n"
    assert s.update([], 5) is None                                    # still within the quiet time
    assert s.update([], 11.5) == "CLEAN" and s.line() == "CLEAN 1\n"
    assert s.update(hits, 12) is None and s.update([], 13) is None    # an isolated blip
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--gpus", default="1,2", help="GPU indices of the timing run")
    s.add_argument("--port", type=int, default=7001)
    s.add_argument("--allow", default=DEFAULT_ALLOW, help="regex of our own GPU programs")
    s.add_argument("--threshold", type=float, default=5.0, help="SM percent that counts as computing")
    s.add_argument("--quiet", type=float, default=120.0, help="seconds without foreign use before CLEAN")
    s.add_argument("--interval", type=float, default=0.5)
    st = sub.add_parser("status")
    st.add_argument("--addr", default="127.0.0.1:7001")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "serve":
        serve(a)
    elif a.cmd == "status":
        print(*GuardClient(a.addr).state())
    else:
        selftest()


if __name__ == "__main__":
    sys.exit(main())
