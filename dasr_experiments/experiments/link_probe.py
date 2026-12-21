"""Measures the real link between the edge and the cloud machine, on the path the runs use.

  round trip   20 protocol pings to the cloud program through the tunnel (min and median, ms)
  uplink       --mb MB sent edge -> cloud through SSH with the tunnel's key (Mbit/s, median of 3)
  downlink     --mb MB cloud -> edge the same way (Mbit/s, median of 3)
The SSH session set-up time (an empty `ssh ... true`) is subtracted from each transfer.
Run between parts only (run_r1r5.sh does), never during a timed answer: a transfer would
compete with the answer's own uplink.

  python experiments/link_probe.py --label before_r1 --who 3060 --cloud 127.0.0.1:7000 \
      --ssh-addr <cloud ip> --ssh-port <cloud ssh port> [--key ~/.ssh/dasr_tunnel] [--mb 64]
Appends one row to outputs/link_probe_<who>.csv (no addresses are written).
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.remote_split import F_PING, connect, recv_frame, send_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def pings(addr, n=20):
    s = connect(addr, wait_s=60)
    out = []
    try:
        for _ in range(n):
            t = time.perf_counter()
            send_frame(s, F_PING, b"probe")
            ftype, _, _ = recv_frame(s)
            if ftype != F_PING:
                raise RuntimeError(f"expected PING, got frame {ftype}")
            out.append((time.perf_counter() - t) * 1e3)
            time.sleep(0.05)
    finally:
        s.close()
    return out


def ssh_cmd(a):
    return ["ssh", "-i", os.path.expanduser(a.key), "-p", str(a.ssh_port), "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=20", f"root@{a.ssh_addr}"]


def timed(cmd, stdin_bytes=0, stdout=False):
    t = time.perf_counter()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE if stdin_bytes else subprocess.DEVNULL,
                         stdout=subprocess.PIPE if stdout else subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    got = 0
    if stdin_bytes:
        chunk = b"\0" * (1 << 20)
        for _ in range(stdin_bytes >> 20):
            p.stdin.write(chunk)
        p.stdin.close()
    if stdout:
        while True:
            b = p.stdout.read(1 << 20)
            if not b:
                break
            got += len(b)
    rc = p.wait(timeout=600)
    return time.perf_counter() - t, rc, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--who", default="3060")
    ap.add_argument("--cloud", default="127.0.0.1:7000")
    ap.add_argument("--ssh-addr", required=True)
    ap.add_argument("--ssh-port", required=True)
    ap.add_argument("--key", default="~/.ssh/dasr_tunnel")
    ap.add_argument("--mb", type=int, default=64)
    a = ap.parse_args()
    row = {"time": time.strftime("%F %T"), "label": a.label, "mb": a.mb}
    try:
        p = pings(a.cloud)
        row.update(rtt_min_ms=round(min(p), 2), rtt_median_ms=round(statistics.median(p), 2))
    except Exception as exc:  # noqa: BLE001
        print(f"ping failed: {exc!r}")
    base = ssh_cmd(a)
    setup = statistics.median([timed(base + ["true"])[0] for _ in range(3)])
    up, down = [], []
    for _ in range(3):
        t, rc, _ = timed(base + ["cat > /dev/null"], stdin_bytes=a.mb << 20)
        if rc == 0 and t > setup:
            up.append(a.mb * 8 * 1.048576 / (t - setup))
        t, rc, got = timed(base + [f"head -c {a.mb << 20} /dev/zero"], stdout=True)
        if rc == 0 and got == a.mb << 20 and t > setup:
            down.append(a.mb * 8 * 1.048576 / (t - setup))
    row.update(ssh_setup_s=round(setup, 3),
               up_mbps=round(statistics.median(up), 1) if up else None,
               down_mbps=round(statistics.median(down), 1) if down else None,
               up_runs=";".join(f"{x:.1f}" for x in up), down_runs=";".join(f"{x:.1f}" for x in down))
    f = ROOT / "outputs" / f"link_probe_{a.who}.csv"
    new = not f.is_file()
    cols = ["time", "label", "mb", "rtt_min_ms", "rtt_median_ms", "ssh_setup_s", "up_mbps", "down_mbps",
            "up_runs", "down_runs"]
    with f.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c) for c in cols})
    print("link probe:", {k: row.get(k) for k in cols if k not in ("up_runs", "down_runs")}, flush=True)


if __name__ == "__main__":
    main()
