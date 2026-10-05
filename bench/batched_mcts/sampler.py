"""Load sampler for gate 6d of tasks/todo_batched_mcts.md.

Writes one JSON line every <interval> seconds to <out.jsonl> until killed
(SIGTERM / SIGINT): UTC time, the `uptime` load averages, GPU "Device
Utilization %" (ioreg -r -d 1 -c IOAccelerator), RSS and %CPU of every
process of the run (with its command line, first ARGS_MAX characters; files
written before 2026-10-05 have no `args`), and the top 12 processes by %CPU.

The run's processes are <root pid> (the selfplay_gen parent, passed by
run_6d.sh) and all its descendants (the sampler itself excluded): spawned pool workers run `python -c
"from multiprocessing.spawn import ..."` and do not carry the module name.
Without a root pid, every process whose command line contains `selfplay_gen`
is a root (fallback; it would also claim an unrelated concurrent self-play
job). A GPU-blocked worker at low CPU is still listed. A failed ps raises; a
failed ioreg is recorded as gpu_util_pct null (the summarizer treats a
missing signal as unmonitored, not clean).

Usage: python bench/batched_mcts/sampler.py <out.jsonl> [interval_s=5] [root pid]
"""
import json
import os
import re
import signal
import subprocess
import sys
import time

GPU_RE = re.compile(r'"Device Utilization %"=(\d+)')
ARGS_MAX = 300  # chars of each run process's command line kept per sample


def ps_rows():
    """[(pid, ppid, rss_kb, pcpu, name, args)] for every process. The name is
    the basename of the command's first word (macOS ps truncates a header-less
    comm column, so it is not used)."""
    out = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,rss=,%cpu=,args="],
                         capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, ppid, rss, cpu, args = parts
        name = os.path.basename(args.split()[0]) if args.split() else "?"
        rows.append((int(pid), int(ppid), int(rss), float(cpu), name, args))
    return rows


def run_pids(rows, me, root_pid=None):
    if root_pid is not None:
        roots = {root_pid}
    else:
        roots = {pid for pid, _, _, _, _, args in rows if "selfplay_gen" in args and pid != me}
    children = {}
    for pid, ppid, *_ in rows:
        children.setdefault(ppid, []).append(pid)
    found, stack = set(), list(roots)
    while stack:
        pid = stack.pop()
        if pid in found or pid == me:  # run_profile_load.sh passes its own PID as root: the
            continue                    # sampler (and its ps / ioreg children) are descendants
        found.add(pid)
        stack += children.get(pid, [])
    return found


def gpu_util():
    res = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
                         capture_output=True, text=True)
    if res.returncode != 0:
        return None
    out = res.stdout
    vals = [int(v) for v in GPU_RE.findall(out)]
    return max(vals) if vals else None


def sample(me, root_pid=None):
    rows = ps_rows()
    mine = run_pids(rows, me, root_pid)
    by_cpu = sorted(rows, key=lambda r: -r[3])[:12]
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "load_avg": os.getloadavg(),
        "gpu_util_pct": gpu_util(),
        "sampler_pid": me,
        "root_pid": root_pid,
        "run": [{"pid": p, "ppid": pp, "rss_mb": round(rss / 1024, 1), "cpu_pct": c,
                 "comm": name, "args": args[:ARGS_MAX]}
                for p, pp, rss, c, name, args in rows if p in mine],
        "top": [{"pid": p, "cpu_pct": c, "rss_mb": round(rss / 1024, 1),
                 "comm": name, "in_run": p in mine}
                for p, _, rss, c, name, _ in by_cpu],
    }


def main(out_path, interval="5", root_pid=None):
    root_pid = int(root_pid) if root_pid is not None else None
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    me = os.getpid()
    with open(out_path, "a") as f:
        while not stop:
            t0 = time.time()
            try:
                f.write(json.dumps(sample(me, root_pid)) + "\n")
                f.flush()
            except KeyboardInterrupt:
                break
            while not stop and time.time() - t0 < float(interval):
                time.sleep(0.2)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(*sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(0)
