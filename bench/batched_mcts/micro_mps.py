"""Item 1 G2 of tasks/todo_overnight_speed.md §5: MPS forward + .cpu() wall
time per call of the eager net and its frozen variants, K processes at once.

Run with PYTHONPATH=<source tree> (the queue: the PRE snapshot), so the
children load that tree's play.py. Writes one JSON file.

  python bench/batched_mcts/micro_mps.py <model.pth> <out.json> [--variants eager,on,on_cl]
      [--batches 16,64] [--procs 8] [--seconds 8] [--repeats 2]
  python bench/batched_mcts/micro_mps.py --test

Child protocol copied from bench/batched_mcts/micro_profile2.py (branch
research/mcts-profile2, commit 9f9c1fa): each child loads the net with
play.load_model(path, "mps", mps_freeze=variant) (eager = "off"), runs
WARMUP calls, prints "ready", waits for a common start instant on stdin, then
loops forward + .cpu() of both heads (no CPU gap between calls, as self-play's
step b + c) for --seconds. The parent sends the start instant only after
every child reported ready (readiness barrier; a child not ready within
READY_TIMEOUT_S is killed and fails the point), and a point fails unless the
children ran together for >= MIN_OVERLAP of the window. The input is one
fixed random (B, 21, 8, 8) tensor (the kernels do not depend on the values).

Order: for each B, the variants in A B B A order (eager, on, on_cl, on_cl,
on, eager), that whole sequence --repeats times, so each variant has
2 x repeats points per B and drift hits every variant alike. Per point and
child: us per call = window / calls; launch CPU us per call = process_time
delta / calls (report only: the CPU the process spends per call, kernel
launches and the wait's spinning included). Per point: the mean over the
children. Per variant and B: the mean over its points; speedup = eager us /
variant us. The G2 rule (best frozen variant >= 1.10x at B 64 -> F_sp, at
B 16 -> F_ar) is overnight_speed_lib.check_freeze_g2's; this tool exits 0
whatever it says, and 1 only if a point fails (overlap, a child crash).

--test (no MPS needed): the summary arithmetic on fixed numbers, the overlap
check on children that did not run together (raises), and one real point of
2 CPU children (random-init net, 0.3-s window) through the full protocol.
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time

MIN_OVERLAP = 0.9
WARMUP = 20
READY_TIMEOUT_S = 300
VARIANTS = {"eager": "off", "on": "on", "on_cl": "on_cl"}  # name -> play.load_model mps_freeze


def child(model_path, variant, batch, seconds, device):
    """One process of a point (micro_profile2.mps_child, with the variant)."""
    import torch

    import play
    torch.set_num_threads(1)
    dev = torch.device(device)
    m = play.load_model(model_path, dev, mps_freeze=VARIANTS[variant])
    x = torch.randn(batch, 21, 8, 8, generator=torch.Generator().manual_seed(0)).to(dev)

    def fwd():
        with torch.no_grad():
            p, v = m(x)
            return p.cpu(), v.cpu()
    for _ in range(WARMUP):
        fwd()
    print("ready", flush=True)
    start_at = float(sys.stdin.readline())
    while time.time() < start_at:
        time.sleep(0.001)
    t_start = time.time()
    t0, c0, n = time.perf_counter(), time.process_time(), 0
    while time.perf_counter() - t0 < seconds:
        fwd()
        n += 1
    w, c = time.perf_counter() - t0, time.process_time() - c0
    print(json.dumps({"calls": n, "us_per_call": w / n * 1e6, "cpu_us_per_call": c / n * 1e6,
                      "t_start": t_start, "t_end": time.time()}), flush=True)


def check_overlap(res, seconds, label):
    """-> overlap share; AssertionError if the children ran together < MIN_OVERLAP."""
    overlap = (min(r["t_end"] for r in res) - max(r["t_start"] for r in res)) / seconds
    assert overlap >= MIN_OVERLAP, f"{label}: children overlapped {overlap:.0%} < {MIN_OVERLAP:.0%}"
    return overlap


def point(model_path, variant, batch, procs, seconds, device="mps"):
    """K children at batch B, started together after all are ready; killed on any failure."""
    cmd = [sys.executable, os.path.abspath(__file__), "child", model_path, variant, str(batch),
           str(seconds), device]
    ps = [subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
          for _ in range(procs)]
    label = f"{variant} B {batch} x {procs}"

    def stuck():
        for p in ps:
            if p.poll() is None:
                p.kill()
    watchdog = threading.Timer(READY_TIMEOUT_S, stuck)  # stuck before "ready" -> killed -> EOF
    watchdog.start()
    try:
        for p in ps:  # readiness barrier (skips anything the loader prints first)
            line = None
            while line != "ready":
                line = p.stdout.readline()
                assert line, (label, "child exited before ready", p.poll())
                line = line.strip()
        watchdog.cancel()
        start_at = time.time() + 1.0
        for p in ps:
            p.stdin.write(f"{start_at}\n")
            p.stdin.flush()
        res = []
        for p in ps:
            out, _ = p.communicate(timeout=seconds + 120)
            assert p.returncode == 0, (label, "child exit", p.returncode)
            res.append(json.loads(out.strip().splitlines()[-1]))
    finally:
        watchdog.cancel()
        for p in ps:
            if p.poll() is None:
                p.kill()
                p.wait()
    overlap = check_overlap(res, seconds, label)
    return {"variant": variant, "B": batch, "procs": procs,
            "us_per_call": sum(r["us_per_call"] for r in res) / len(res),
            "cpu_us_per_call": sum(r["cpu_us_per_call"] for r in res) / len(res),
            "per_child_us": [round(r["us_per_call"], 1) for r in res],
            "calls": [r["calls"] for r in res], "overlap": round(overlap, 4)}


def order(variants, repeats):
    """A B B A per point, `repeats` times: [eager, on, on_cl, on_cl, on, eager] * repeats."""
    return (list(variants) + list(reversed(variants))) * repeats


def summarize(points):
    """{B: {variant: {us_per_call, cpu_us_per_call, points}}} and {B: {variant: speedup vs eager}}."""
    summary, speedup = {}, {}
    for pt in points:
        s = summary.setdefault(str(pt["B"]), {}).setdefault(
            pt["variant"], {"us": [], "cpu": []})
        s["us"].append(pt["us_per_call"])
        s["cpu"].append(pt["cpu_us_per_call"])
    for b, by_v in summary.items():
        for v, s in by_v.items():
            by_v[v] = {"us_per_call": sum(s["us"]) / len(s["us"]),
                       "cpu_us_per_call": sum(s["cpu"]) / len(s["cpu"]), "points": len(s["us"])}
        if "eager" in by_v:
            speedup[b] = {v: round(by_v["eager"]["us_per_call"] / x["us_per_call"], 4)
                          for v, x in by_v.items() if v != "eager"}
    return summary, speedup


def source_rev():
    """.source_rev of a git-archive snapshot (the working directory), else the short HEAD."""
    if os.path.exists(".source_rev"):
        return open(".source_rev").read().strip()
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def run(model_path, out_path, variants, batches, procs, seconds, repeats, device="mps"):
    import torch
    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("micro_mps: MPS is not available")
    points, t0 = [], time.time()
    seq = order(variants, repeats)
    for b in batches:
        for v in seq:
            la = os.getloadavg()
            pt = point(model_path, v, b, procs, seconds, device)
            pt.update(loadavg_before=[round(x, 2) for x in la],
                      loadavg_after=[round(x, 2) for x in os.getloadavg()])
            points.append(pt)
            print(f"micro_mps {v} B {b} x {procs}: {pt['us_per_call']:.1f} us/call, launch CPU "
                  f"{pt['cpu_us_per_call']:.1f} us/call, overlap {pt['overlap']:.0%}, load "
                  f"{la[0]:.1f}", flush=True)
    summary, speedup = summarize(points)
    with open(model_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    out = {"kind": "micro_mps", "source_rev": source_rev(), "model": model_path,
           "model_sha256": sha, "device": device, "procs": procs, "batches": batches,
           "variants": variants, "seconds": seconds, "repeats": repeats, "order": seq,
           "warmup": WARMUP, "min_overlap": MIN_OVERLAP, "points": points,
           "summary": summary, "speedup_vs_eager": speedup, "torch": torch.__version__,
           "power": power.splitlines()[0] if power else None,
           "wall_seconds": round(time.time() - t0, 1)}
    with open(out_path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(out_path + ".tmp", out_path)
    for b in map(str, batches):
        print(f"micro_mps B {b} x {procs}: " + ", ".join(
            f"{v} {summary[b][v]['us_per_call']:.1f} us" for v in variants)
            + f"; speedup vs eager {speedup.get(b)}", flush=True)
    return 0


def self_test():
    import tempfile

    import torch

    from chess_engine.model.model import ChessModel
    assert order(["eager", "on", "on_cl"], 2) == ["eager", "on", "on_cl", "on_cl", "on", "eager"] * 2
    pts = [{"B": 64, "variant": v, "us_per_call": us, "cpu_us_per_call": 10.0}
           for v, us in (("eager", 1000), ("on", 900), ("on", 1100), ("eager", 1200))]
    summary, speedup = summarize(pts)
    assert summary["64"]["eager"]["us_per_call"] == 1100 and summary["64"]["on"]["points"] == 2
    assert speedup == {"64": {"on": 1.1}}, speedup
    late = [{"t_start": 0.0, "t_end": 1.0}, {"t_start": 0.5, "t_end": 1.5}]
    try:
        check_overlap(late, 1.0, "test")
        raise SystemExit("self-test: an overlap of 50% passed")
    except AssertionError:
        pass
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        path = os.path.join(d, "model.pth")
        torch.save(ChessModel(verbose=False).state_dict(), path)
        pt = point(path, "on", 4, 2, 0.3, device="cpu")
        assert pt["overlap"] >= MIN_OVERLAP and min(pt["calls"]) > 0, pt
    print("micro_mps self-test: A B B A order, summary means and speedup, overlap check "
          "raises at 50%, one 2-child CPU point through the barrier protocol passes")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model")
    p.add_argument("out_json")
    p.add_argument("--variants", default="eager,on,on_cl")
    p.add_argument("--batches", default="16,64")
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--repeats", type=int, default=2)
    a = p.parse_args(argv)
    variants = a.variants.split(",")
    bad = [v for v in variants if v not in VARIANTS]
    if bad or "eager" not in variants:
        p.error(f"--variants: {bad or 'eager missing'} (choices {list(VARIANTS)}, eager required)")
    return run(os.path.abspath(a.model), a.out_json, variants,
               [int(b) for b in a.batches.split(",")], a.procs, a.seconds, a.repeats)


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGINT):  # the finally clauses kill the children
        signal.signal(sig, lambda *_: sys.exit(143))
    if sys.argv[1:2] == ["child"]:
        child(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), sys.argv[6])
    elif sys.argv[1:] == ["--test"]:
        self_test()
    else:
        try:
            sys.exit(main())
        except AssertionError as e:  # a failed point: overlap, a child crash
            print(f"micro_mps: POINT FAILED: {e}", file=sys.stderr)
            sys.exit(1)
