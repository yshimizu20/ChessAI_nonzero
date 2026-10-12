"""Process-group supervisor and leftover check for the overnight runs
(tasks/todo_overnight_2026-10-05.md §0, §3, §9). macOS has no setsid(1).

Usage:
  python bench/batched_mcts/pgroup.py run [--deadline EPOCH] [--grace S] [--pattern RE] -- cmd ...
  python bench/batched_mcts/pgroup.py leftovers [--wait S] [--pattern RE] [--kill]
  python bench/batched_mcts/pgroup.py --test

run: starts cmd in a new session (os.setsid; the child leads its own
process group) and waits for it. On the deadline, or on its own SIGTERM /
SIGINT (SIGHUP keeps its inherited action: ignored under nohup), it stops the group: SIGTERM, wait up to --grace seconds for
the group to empty, SIGKILL. When the child exits by itself, anything left in
its group gets the same treatment. Then it runs the leftover check (no
wait). Exit code: the child's code (128 + signal if killed by a signal);
124 after the deadline; 143 after its own signal; 125 if the leftover check
found survivors, if the group is not empty 10 s after SIGKILL, or if the
child is not reaped (overrides the others; live `pgroup.py run` supervisors
are not counted there, see matches()). A signal or the deadline seen in the
same poll as the child's exit wins (124 / 143). A child that exited by
itself before the deadline keeps its own code even if the cleanup of its
leftovers crosses the deadline: its work finished in budget, and nothing of
it is alive afterwards (the cleanup and the leftover check make sure). A nested supervisor (a run inside
the group) is stopped the same way and stops its own group with its own
grace; the outer grace must be longer than the inner one.

leftovers: the §3 check. A process matches if its command line matches
--pattern (default LEFTOVER_RE: self-play modules and every multiprocessing
helper: pool workers run `python -c "from multiprocessing.spawn import ..."`
and the resource tracker `multiprocessing.resource_tracker`). The checker
and its ancestors are never matches (a supervisor's own argv carries the
command it runs). Waits up to --wait seconds for the list to empty; prints
the survivors and exits 1 if it does not. --kill: SIGTERM the survivors,
10 s, SIGKILL, then check again (the teardown).

--test: self-tests (a) a shell with 7 `sleep` children and a 5-s deadline
leaves no process; (b) nested topology: outer --grace 60 runs an inner
--grace 10 whose children ignore SIGTERM; outer deadline 5 s -> no process
within 20 s; (c) a child that exits by itself returns its code; (d) the
leftover check finds a survivor and --kill removes it.
"""
import argparse
import os
import re
import shlex
import signal
import subprocess
import sys
import time

LEFTOVER_RE = r"chess_engine\.selfplay_gen|multiprocessing\."
SUPERVISOR = "pgroup.py run"
POLL_S = 0.2


def ps_table():
    """{pid: (ppid, args)} for every process."""
    out = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,args="],
                         capture_output=True, text=True, check=True).stdout
    rows = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2:
            rows[int(parts[0])] = (int(parts[1]), parts[2] if len(parts) == 3 else "")
    return rows


def ancestors(table, pid):
    seen = set()
    while pid in table and pid not in seen and pid > 1:
        seen.add(pid)
        pid = table[pid][0]
    return seen


def matches(pattern=LEFTOVER_RE, supervisors=True):
    """[(pid, args)] of processes matching `pattern`, the checker and its ancestors
    excluded. supervisors=False also excludes every live `pgroup.py run` (run()'s own
    post-check: an outer supervisor is alive by design, and its argv may carry the
    pattern even when the shell between them has died and broken the ancestor chain)."""
    table = ps_table()
    mine = ancestors(table, os.getpid())
    rx = re.compile(pattern)
    return sorted((pid, args) for pid, (_, args) in table.items()
                  if pid not in mine and rx.search(args) and not args.startswith("ps ")
                  and (supervisors or SUPERVISOR not in args))


def wait_empty(pattern, wait_s, supervisors=True):
    t_end = time.time() + wait_s
    while True:
        left = matches(pattern, supervisors)
        if not left or time.time() >= t_end:
            return left
        time.sleep(1.0)


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:  # members exist but are not ours (should not happen)
        return True


def stop_group(pgid, child, grace, log):
    """SIGTERM the group, wait up to `grace` s for it to empty, SIGKILL. Reaps `child`.
    True if the group is empty at the end."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        child.poll()
        return True
    log(f"SIGTERM group {pgid}; grace {grace} s")
    t_end = time.time() + grace
    while time.time() < t_end:
        child.poll()
        if not group_alive(pgid):
            return True
        time.sleep(POLL_S)
    log(f"grace over: SIGKILL group {pgid}")
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    t_end = time.time() + 10
    while time.time() < t_end:
        child.poll()
        if not group_alive(pgid):
            return True
        time.sleep(POLL_S)
    log(f"group {pgid} still alive 10 s after SIGKILL")
    return False


def run(cmd, deadline=None, grace=60.0, pattern=LEFTOVER_RE):
    log = lambda msg: print(f"pgroup[{os.getpid()}]: {msg}", file=sys.stderr, flush=True)  # noqa: E731
    got = []
    for sig in (signal.SIGTERM, signal.SIGINT):  # SIGHUP stays as inherited (ignored under nohup)
        signal.signal(sig, lambda s, _f: got.append(s))
    child = subprocess.Popen(cmd, start_new_session=True)
    pgid = child.pid
    reason = None
    while True:  # a signal or the deadline wins over a child that exits in the same poll
        if got:
            reason = "signal"
            break
        if deadline is not None and time.time() >= deadline:
            reason = "deadline"
            break
        if child.poll() is not None:
            break
        time.sleep(POLL_S)
    if reason:
        log(f"{reason} ({'signal %d' % got[0] if got else 'epoch %d' % deadline}): stopping child {child.pid}")
    emptied = True
    if reason or group_alive(pgid):  # also the child's leftovers after a normal exit
        emptied = stop_group(pgid, child, grace, log)
    try:
        rc = child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        log(f"child {child.pid} not reaped 10 s after the group stop")
        return 125
    left = matches(pattern, supervisors=False)
    if reason is None and got:  # a signal that arrived during the cleanup or the scan
        reason = "signal"
    code = {"deadline": 124, "signal": 143}.get(reason, rc if rc >= 0 else 128 - rc)
    if not emptied:
        code = 125
    if left:
        for pid, args in left:
            log(f"leftover {pid}: {args[:200]}")
        code = 125
    return code


def leftovers(wait_s=0.0, pattern=LEFTOVER_RE, kill=False):
    left = wait_empty(pattern, wait_s)
    if left and kill:
        for pid, args in left:
            print(f"leftovers: SIGTERM {pid}: {args[:200]}", flush=True)
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        left = wait_empty(pattern, 10)
        for pid, args in left:
            print(f"leftovers: SIGKILL {pid}: {args[:200]}", flush=True)
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        left = wait_empty(pattern, 5)
    for pid, args in left:
        print(f"leftover {pid}: {args[:200]}", flush=True)
    print(f"leftovers: {len(left)} process(es) match {pattern!r}", flush=True)
    return 1 if left else 0


def self_test():
    me = os.path.abspath(__file__)
    py = sys.executable
    tag = f"PGROUP_SELFTEST_{os.getpid()}"
    pat = re.escape(tag)
    sleeper = f"import time; time.sleep(1000)  # {tag}"
    stubborn = f"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(1000)  # {tag}"
    failures = []

    def check(name, ok, detail):
        print(f"self-test {name}: {'ok' if ok else 'FAIL'} ({detail})", flush=True)
        if not ok:
            failures.append(name)

    # (a) 7 children, 5-s deadline
    kids = " ".join(f"{py} -c '{sleeper}' &" for _ in range(7))
    t0 = time.time()
    rc = subprocess.run([py, me, "run", "--deadline", str(int(time.time()) + 5), "--grace", "5",
                         "--pattern", pat, "--", "sh", "-c", f"{kids} {py} -c '{sleeper}'"]).returncode
    left = wait_empty(pat, 3)
    check("a", rc == 124 and not left, f"rc {rc}, {len(left)} left, {time.time() - t0:.1f} s")

    # (b) nested: outer grace 60, inner grace 10, inner children ignore SIGTERM
    inner_kids = " ".join(f"{py} -c '{stubborn}' &" for _ in range(3))
    inner = [py, me, "run", "--grace", "10", "--pattern", pat, "--",
             "sh", "-c", f"trap '' TERM; {inner_kids} {py} -c '{stubborn}'"]
    t0 = time.time()
    outer = subprocess.Popen([py, me, "run", "--deadline", str(int(time.time()) + 5), "--grace", "60",
                              "--pattern", pat, "--", "sh", "-c", shlex.join(inner) + "; sleep 1000"],
                             stderr=subprocess.PIPE, text=True)
    try:
        _, err = outer.communicate(timeout=20)
        rc = outer.returncode
    except subprocess.TimeoutExpired:
        rc, err = None, ""
    took = time.time() - t0
    sys.stderr.write(err)
    gone = matches(pat)
    check("b", rc == 124 and took <= 20 and not gone and "leftover" not in err,
          f"rc {rc} after {took:.1f} s (limit 20), {len(gone)} left, {err.count('leftover')} leftover lines")
    if rc is None:
        outer.kill()

    # (c) child exits by itself
    rc = subprocess.run([py, me, "run", "--pattern", pat, "--", "sh", "-c", "exit 3"]).returncode
    check("c", rc == 3, f"rc {rc}")

    # (d) leftover check sees a survivor; --kill removes it
    p = subprocess.Popen([py, "-c", stubborn], start_new_session=True)
    time.sleep(1)
    rc1 = leftovers(0, pat)
    rc2 = leftovers(0, pat, kill=True)
    p.wait(timeout=5)
    check("d", rc1 == 1 and rc2 == 0, f"before {rc1}, after --kill {rc2}")

    if failures:
        raise SystemExit(f"pgroup self-test FAILED: {failures}")
    print("pgroup self-test: all passed", flush=True)
    return 0


def main(argv):
    if argv[:1] == ["--test"]:
        return self_test()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--deadline", type=float, default=None, help="epoch seconds")
    r.add_argument("--grace", type=float, default=60.0)
    r.add_argument("--pattern", default=LEFTOVER_RE)
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    lo = sub.add_parser("leftovers")
    lo.add_argument("--wait", type=float, default=0.0)
    lo.add_argument("--pattern", default=LEFTOVER_RE)
    lo.add_argument("--kill", action="store_true")
    a = p.parse_args(argv)
    if a.mode == "run":
        cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
        if not cmd:
            p.error("run needs a command after --")
        return run(cmd, a.deadline, a.grace, a.pattern)
    return leftovers(a.wait, a.pattern, a.kill)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
