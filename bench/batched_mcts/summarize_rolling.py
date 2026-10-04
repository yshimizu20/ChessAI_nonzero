"""Gate 1 of tasks/todo_rolling_chunks.md: is rolling chunks worth building?

Usage:
  python bench/batched_mcts/summarize_rolling.py prior <sweep results dir> <profile_summary.md> \
      <out dir> <comparator C_min|C_big> <cell>=<log> [<cell>=<log> ...]
  python bench/batched_mcts/summarize_rolling.py measure <results dir> <workers> \
      <comparator C_min|C_big> A:<run>=<log> ... B:<run>=<log> ...
  python bench/batched_mcts/summarize_rolling.py --test

`prior` reads the step-3a sweep winner's runs (the first cell is the winner,
the rest its repeats; each ran one chunk per worker) and decides without a new
run when it can. `measure` reads interleaved runs of arm A (`--chunk C_min`)
and arm B (`--chunk 2 x C_min`, one chunk per worker). Both print a Markdown
report and write <out dir>/gate1.json, which carries the job lines (logs are
gitignored). Contamination flags come from summarize_6d.summarize only.

Definitions, stated once (B = --lockstep-games, W = workers):
- symbols: C_min = 4 B; G_gate = 2 W C_min; C_big = round(10,000 / W);
  G_min = smallest multiple of W C_min >= 10,000; n = G_min / (W C_min) - 1.
- extra calls = steps - evaluations / B; tail share = evaluations at
  b < B / 2 / all evaluations (the step share is printed, never decided on).
- job seconds = `s/game (worker)` x --chunk from the log's job lines
  (rounding +-0.005 s/game). idle = 1 - mean(job s) / max(job s) for a run
  with one chunk per worker.
- c_call band: [low without sync, high with sync] from profile_summary.md.
- prior drain gain at C_min = n x drain_s / (wall x G_min / G_run), drain_s =
  extra calls x c_call / W (one drain per worker in a one-chunk-per-worker run).
- idle_prod band = [sqrt((games per worker) / C_big) x idle_B, idle_B]; its
  upper end alone when the slowest worker holds the same spawn rank in every
  run (systematic). U_prod(C_big) = 1 / (1 - idle_prod) - 1;
  U_prod(C_min) = drain gain (no balance term). U* = U_prod(comparator).
- m = max(2%, largest same-arm pos/s spread (max - min) / min); s_idle = max -
  min of idle; m_U = m + s_idle. Threshold 5%. On a band: pass if its lower end
  >= 5% + margin, fail if its upper end < 5% - margin, else inconclusive.
  The prior stops the gate (no run) when the band's upper end < 5% - m.
- worker identity: run processes whose parent is the run's root, the W with
  the most sampled CPU, in pid (spawn) order. The slowest worker = the one
  with the most sampled CPU seconds (sum of %CPU x interval; same work per
  worker); a tie at the top gives no rank, and a run without a rank cannot
  make the slowness systematic. A worker's finish (last sample above 50 %CPU;
  pool workers idle after their job) is printed for information only.
- contamination: any run that summarize_6d flags contaminated or unmonitored
  blocks the decision: the verdict is "rerun", never pass / fail / stop.
- idle needed to pass: the idle_B at which the U_prod(C_big) band's lower end
  reaches 5% + m_U, for both cases (statistical: lower end = scale x idle_B;
  systematic: lower end = idle_B).
"""
import json
import math
import os
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_6d import INTERVAL_S, load, summarize  # noqa: E402

THRESHOLD, M_FLOOR, PROD_GAMES, BUSY_CPU = 0.05, 0.02, 10_000, 50.0
JOB_RE = re.compile(r"^job\s+(\d+)\s+games\s+(\d+)\s+pos\s+(\d+)\s.*?([\d.]+) s/game \(worker\)"
                    r"\s+([\d.]+) s/game \(wall\)")
CCALL_RE = re.compile(r"^- (without sync|with sync): \*\*([\d.]+)-([\d.]+) ms\*\*", re.M)


def symbols(W, B):
    c_min = 4 * B
    g_min = math.ceil(PROD_GAMES / (W * c_min)) * W * c_min
    c_big = round(PROD_GAMES / W)
    return {"W": W, "B": B, "C_min": c_min, "G_gate": 2 * W * c_min, "C_big": c_big,
            "G_big": W * c_big, "G_min": g_min, "n": g_min // (W * c_min) - 1}


def job_lines(log_path):
    jobs = []
    for line in open(log_path):
        mt = JOB_RE.match(line)
        if mt:
            jobs.append({"j": int(mt[1]), "games": int(mt[2]), "pos": int(mt[3]),
                         "s_game_worker": float(mt[4]), "s_game_wall": float(mt[5]),
                         "line": line.rstrip()})
    return jobs


def idle(job_s):
    return 1 - sum(job_s) / len(job_s) / max(job_s)


def batch_stats(meta, B):
    hist = {int(b): n for b, n in meta["batch_hist"].items()}
    steps = sum(hist.values())
    evals = sum(b * n for b, n in hist.items())
    return {"steps": steps, "evals": evals, "mean": evals / steps, "extra_calls": steps - evals / B,
            "tail_pos": sum(b * n for b, n in hist.items() if b < B / 2) / evals,
            "tail_steps": sum(n for b, n in hist.items() if b < B / 2) / steps}


def c_call_band(profile_md):
    got = {k: (float(lo), float(hi)) for k, lo, hi in CCALL_RE.findall(open(profile_md).read())}
    assert set(got) == {"without sync", "with sync"}, f"c_call lines not found in {profile_md}: {got}"
    return got["without sync"][0] / 1e3, got["with sync"][1] / 1e3


def workers(samples, W):
    """[(pid, finish seconds after the first sample, sampled CPU seconds)] in spawn order;
    [] without samples (such a run is unmonitored and blocks the verdict)."""
    if not samples:
        return []
    t = lambda s: datetime.strptime(s["utc"], "%Y-%m-%dT%H:%M:%SZ").timestamp()  # noqa: E731
    t0 = t(samples[0])
    roots = {s.get("root_pid") for s in samples} - {None}
    if not roots:  # older sampler rows: the root is the run process whose parent is not in the run
        pids = {p["pid"] for s in samples for p in s["run"]}
        roots = {p["pid"] for s in samples for p in s["run"] if p["ppid"] not in pids}
    cpu, finish = {}, {}
    for s in samples:
        for p in s["run"]:
            if p["ppid"] in roots:
                cpu[p["pid"]] = cpu.get(p["pid"], 0.0) + p["cpu_pct"] / 100 * INTERVAL_S
                if p["cpu_pct"] > BUSY_CPU:
                    finish[p["pid"]] = t(s) - t0
    top = sorted(cpu, key=cpu.get, reverse=True)[:W]
    assert len(top) == W and all(p in finish for p in top), f"expected {W} busy workers, got {cpu}"
    return [(p, finish[p], cpu[p]) for p in sorted(top)]


def slowest_rank(ws):
    """Spawn rank of the worker with the most sampled CPU seconds; None on a tie at the top
    or without workers."""
    if not ws:
        return None
    cpu = sorted((w[2] for w in ws), reverse=True)
    if len(cpu) > 1 and math.isclose(cpu[0], cpu[1], rel_tol=1e-9):
        return None
    return max(range(len(ws)), key=lambda i: ws[i][2])


def blocked(rows):
    return [r["name"] for r in rows if r["flags"]["contaminated"] or r["flags"]["unmonitored"]]


def idle_needed(scale, m_u):
    lo = 1 - 1 / (1 + THRESHOLD + m_u)
    return {"statistical": lo / scale, "systematic": lo}


def decide_band(lo, hi, threshold, margin):
    if lo >= threshold + margin:
        return "pass"
    if hi < threshold - margin:
        return "fail"
    return "inconclusive"


def spread(xs):
    return (max(xs) - min(xs)) / min(xs) if len(xs) > 1 else 0.0


def pct(x):
    return f"{x:.2%}"


def band(lo, hi):
    return f"{pct(lo)} .. {pct(hi)}"


def run_row(res, name, log, B, chunk, W):
    meta, samples = load(res, name)
    row = summarize(name, meta, samples)
    jobs = job_lines(log) if log else []
    job_s = [j["s_game_worker"] * chunk for j in jobs]
    ws = workers(samples, W)
    return {"name": name, "meta": meta, "flags": row["samples"], "batch": batch_stats(meta, B),
            "pos_per_s": meta["positions"] / meta["wall_seconds"], "jobs": jobs, "job_s": job_s,
            "workers": ws, "slowest_rank": slowest_rank(ws)}


def print_runs(rows):
    print("| run | positions | wall s | pos/s | mean batch | extra calls | tail share (pos) | "
          "tail share (steps) | job s min/mean/max | idle | slowest worker rank | flagged share | "
          "top foreign | contaminated |")
    print("|" + "---|" * 14)
    for r in rows:
        b, f, js = r["batch"], r["flags"], r["job_s"]
        names = {}
        for _, comm, _ in f["foreign_cpu_gt100"]:
            names[comm] = names.get(comm, 0) + 1
        top = ", ".join(f"{c} x{k}" for c, k in sorted(names.items(), key=lambda kv: -kv[1])[:3]) or "-"
        jt = f"{min(js):.0f} / {sum(js) / len(js):.0f} / {max(js):.0f}" if js else "n/a"
        it = pct(r["idle"]) if r.get("idle") is not None else "n/a"
        print(f"| {r['name']} | {r['meta']['positions']} | {r['meta']['wall_seconds']} | {r['pos_per_s']:.1f} | "
              f"{b['mean']:.1f} | {b['extra_calls']:.0f} | {pct(b['tail_pos'])} | {pct(b['tail_steps'])} | "
              f"{jt} | {it} | {r['slowest_rank']} | {pct(f['flagged_share'])} | {top} | "
              f"{'YES' if f['contaminated'] or f['unmonitored'] else 'no'} |")


def balance(b_rows, games_per_worker, sym):
    idles = [r["idle"] for r in b_rows]
    idle_b = sum(idles) / len(idles)
    ranks = {r["slowest_rank"] for r in b_rows}
    systematic = len(b_rows) > 1 and None not in ranks and len(ranks) == 1
    f = math.sqrt(games_per_worker / sym["C_big"])
    lo = idle_b if systematic else f * idle_b
    return {"idle_B": idle_b, "s_idle": max(idles) - min(idles), "scale": f, "systematic": systematic,
            "idle_prod": [lo, idle_b], "U_C_big": [1 / (1 - lo) - 1, 1 / (1 - idle_b) - 1]}


def report(out_dir, data):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "gate1.json"), "w") as fh:
        json.dump(data, fh, indent=1, default=str)


def prior(res, profile_md, out_dir, comparator, *cells):
    named = [c.split("=", 1) for c in cells]
    meta0, _ = load(res, named[0][0])
    B, chunk, games = meta0["args"]["lockstep_games"], meta0["args"]["chunk"], meta0["args"]["games"]
    W = games // chunk
    sym = symbols(W, B)
    rows = []
    for name, log in named:
        r = run_row(res, name, log, B, chunk, W)
        a = r["meta"]["args"]
        assert (a["lockstep_games"], a["chunk"], a["games"]) == (B, chunk, games), (name, a)
        assert len(r["jobs"]) == W, f"{name}: {len(r['jobs'])} job lines, expected {W} (one chunk per worker)"
        r["idle"] = idle(r["job_s"])
        rows.append(r)
    c_lo, c_hi = c_call_band(profile_md)
    extra = sum(r["batch"]["extra_calls"] for r in rows) / len(rows)
    wall = sum(r["meta"]["wall_seconds"] for r in rows) / len(rows)
    drain_s = [extra * c / W for c in (c_lo, c_hi)]
    drain = [sym["n"] * d / (wall * sym["G_min"] / games) for d in drain_s]
    bal = balance(rows, games / W, sym)
    m = max(M_FLOOR, spread([r["pos_per_s"] for r in rows]))
    m_u = m + bal["s_idle"]
    u = bal["U_C_big"] if comparator == "C_big" else drain
    stop = u[1] < THRESHOLD - m
    bad = blocked(rows)
    need = idle_needed(bal["scale"], m_u)
    print(f"# Gate 1, step 0 prior (no new run)\n\nSweep cells: {', '.join(n for n, _ in named)} "
          f"(first = winner). W {W}, B {B}, {games} games, chunk {chunk} (one chunk per worker).\n")
    print_runs(rows)
    print(f"\nSymbols: {sym}\n")
    print(f"- c_call band: {c_lo * 1e3:.2f} .. {c_hi * 1e3:.2f} ms per batched call (from {profile_md})")
    print(f"- extra calls (mean over runs) {extra:.0f}; drain_s per worker per drain "
          f"{drain_s[0]:.1f} .. {drain_s[1]:.1f} s; mean wall {wall:.1f} s")
    print(f"- prior drain gain at C_min ({sym['n']} drains per worker at G_min {sym['G_min']}) = "
          f"U_prod(C_min): **{band(*drain)}**")
    print(f"- idle per run: {', '.join(pct(r['idle']) for r in rows)}; idle_B {pct(bal['idle_B'])}, "
          f"s_idle {pct(bal['s_idle'])}; slowest worker spawn ranks {[r['slowest_rank'] for r in rows]} "
          f"({'one run: rank check needs two' if len(rows) == 1 else 'same in every run: systematic' if bal['systematic'] else 'not the same: statistical'})")
    print(f"- idle_prod band (scale {bal['scale']:.2f} to C_big {sym['C_big']}): {band(*bal['idle_prod'])}; "
          f"U_prod(C_big): **{band(*bal['U_C_big'])}** (biased high: an early finisher frees the GPU "
          f"for the rest; the plan's late-jobs check is vacuous for one chunk per worker, see the JSON)")
    print(f"- comparator {comparator}: prior U* = **{band(*u)}**; m {pct(m)} (pos/s spread of "
          f"{len(rows)} runs, floor 2%), m_U {pct(m_u)}")
    if comparator == "C_big":  # the C_min comparator has no balance term
        times = lambda x: (f"{x / bal['idle_B']:.2f}x the measured idle_B" if bal["idle_B"] > 0  # noqa: E731
                           else "the measured idle_B is 0")
        print(f"- idle_B needed for gate 1 to pass (U band lower end >= 5% + m_U = {pct(THRESHOLD + m_u)}): "
              f"{pct(need['statistical'])} if the imbalance is statistical ({times(need['statistical'])}), "
              f"{pct(need['systematic'])} if systematic ({times(need['systematic'])})")
    verdict = (f"RERUN first: contaminated or unmonitored: {', '.join(bad)}" if bad else
               f"STOP: the prior's upper end {pct(u[1])} < 5% - m = {pct(THRESHOLD - m)}; no gate-1 run. "
               f"Recommendation: --chunk {sym[comparator]}" if stop else
               f"RUN gate 1 (measure): upper end {pct(u[1])} >= 5% - m = {pct(THRESHOLD - m)}")
    print(f"\n**Decision: {verdict}**")
    report(out_dir, {"mode": "prior", "comparator": comparator, "symbols": sym, "c_call_s": [c_lo, c_hi],
                     "extra_calls": extra, "drain_s": drain_s, "U_C_min": drain, "balance": bal,
                     "U_star": u, "m": m, "m_U": m_u, "stop": stop and not bad, "blocked": bad,
                     "idle_needed": need if comparator == "C_big" else None, "verdict": verdict,
                     "late_jobs_check": "vacuous: with one chunk per worker and a common start, finish "
                                        "order equals s/game order by construction",
                     "runs": [{k: r[k] for k in ("name", "pos_per_s", "batch", "job_s", "idle", "workers",
                                                 "slowest_rank")} | {"jobs": r["jobs"], "flags": {
                                 k: r["flags"][k] for k in ("flagged_share", "max_consecutive_flagged",
                                                            "contaminated", "unmonitored")}} for r in rows]})
    return 0


def measure(res, workers_s, comparator, *runs):
    W = int(workers_s)
    arm = {"A": [], "B": []}
    for spec in runs:
        a, rest = spec.split(":", 1)
        arm[a].append(rest.split("=", 1))
    meta0, _ = load(res, arm["A"][0][0])
    B, games = meta0["args"]["lockstep_games"], meta0["args"]["games"]
    sym = symbols(W, B)
    assert games == sym["G_gate"], (games, sym)
    rows = {}
    for a, chunk in (("A", sym["C_min"]), ("B", 2 * sym["C_min"])):
        rows[a] = []
        for name, log in arm[a]:
            r = run_row(res, name, log, B, chunk, W)
            assert r["meta"]["args"]["chunk"] == chunk and r["meta"]["args"]["games"] == games, name
            assert len(r["jobs"]) == games // chunk, (name, len(r["jobs"]))
            r["busy"] = sum(r["job_s"]) / W
            r["idle"] = idle(r["job_s"]) if a == "B" else None
            rows[a].append(r)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    busy_a, busy_b = mean([r["busy"] for r in rows["A"]]), mean([r["busy"] for r in rows["B"]])
    d = busy_a - busy_b
    drain_gate = d / busy_b
    gain_drain = sym["n"] * d / (busy_b * sym["G_min"] / sym["G_gate"])
    tput = {a: sum(r["meta"]["positions"] for r in rs) / sum(r["meta"]["wall_seconds"] for r in rs)
            for a, rs in rows.items()}
    gain_b = tput["B"] / tput["A"] - 1
    bal = balance(rows["B"], sym["G_gate"] / W, sym)
    m = max(M_FLOOR, *(spread([r["pos_per_s"] for r in rs]) for rs in rows.values()))
    m_u = m + bal["s_idle"]
    u = bal["U_C_big"] if comparator == "C_big" else [gain_drain, gain_drain]
    bad = blocked(rows["A"] + rows["B"])
    verdict = f"rerun (contaminated or unmonitored: {', '.join(bad)})" if bad else decide_band(u[0], u[1], THRESHOLD, m_u)
    rounding = 0.005 * sym["G_gate"] / W
    print(f"# Gate 1 (measure)\n\nW {W}, B {B}, G_gate {games}; A = --chunk {sym['C_min']}, "
          f"B = --chunk {2 * sym['C_min']}.\n")
    print_runs(rows["A"] + rows["B"])
    print(f"\nSymbols: {sym}\n")
    print(f"- busy per worker: A {[round(r['busy'], 1) for r in rows['A']]}, B "
          f"{[round(r['busy'], 1) for r in rows['B']]} s (rounding +-{rounding:.1f} s)")
    print(f"- d = {d:.1f} s per drain per worker; drain_gate {pct(drain_gate)}; gain_drain (n {sym['n']}) "
          f"= U_prod(C_min) {pct(gain_drain)}")
    print(f"- gain_B = pos/s(B) / pos/s(A) - 1 = {tput['B']:.2f} / {tput['A']:.2f} - 1 = {pct(gain_b)}")
    print(f"- idle_B {pct(bal['idle_B'])} (s_idle {pct(bal['s_idle'])}); slowest ranks "
          f"{[r['slowest_rank'] for r in rows['B']]}; idle_prod {band(*bal['idle_prod'])}; "
          f"U_prod(C_big) {band(*bal['U_C_big'])} (biased high)")
    print(f"- comparator {comparator}: U* {band(*u)}; m {pct(m)}, m_U {pct(m_u)}; pred = U*")
    print(f"\n**Decision: {verdict}** (threshold 5%, margin m_U)")
    report(res, {"mode": "measure", "comparator": comparator, "symbols": sym, "busy_A": busy_a,
                 "busy_B": busy_b, "d": d, "drain_gate": drain_gate, "gain_drain": gain_drain,
                 "gain_B": gain_b, "balance": bal, "U_star": u, "m": m, "m_U": m_u, "blocked": bad, "verdict": verdict,
                 "runs": {a: [{k: r[k] for k in ("name", "pos_per_s", "batch", "job_s", "busy", "idle",
                                                  "workers", "slowest_rank", "jobs")} | {"flags": {
                             k: r["flags"][k] for k in ("flagged_share", "max_consecutive_flagged",
                                                        "contaminated", "unmonitored")}} for r in rs]
                          for a, rs in rows.items()}})
    return 0


def self_test():
    sym = symbols(8, 64)
    assert sym == {"W": 8, "B": 64, "C_min": 256, "G_gate": 4096, "C_big": 1250, "G_big": 10000,
                   "G_min": 10240, "n": 4}, sym
    s4 = symbols(4, 256)
    assert (s4["C_min"], s4["G_gate"], s4["C_big"], s4["G_min"], s4["n"]) == (1024, 8192, 2500, 12288, 2), s4
    line = ("job     3  games 511  pos  39000  400-30-81  capped 1  1.37 s/game (worker)  "
            "0.17 s/game (wall)  ETA 2.0 min  mean batch 33.1 | peak rss 450 MB\n")
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as fh:
        fh.write("8 jobs to run, 0 skipped\n" + line + "done: x\n")
    jobs = job_lines(fh.name)
    os.unlink(fh.name)
    assert len(jobs) == 1 and jobs[0]["j"] == 3 and jobs[0]["s_game_worker"] == 1.37, jobs
    assert abs(idle([100, 100, 100, 100]) - 0.0) < 1e-12 and abs(idle([50, 100]) - 0.25) < 1e-12
    meta = {"batch_hist": {"64": 100, "8": 50}}
    b = batch_stats(meta, 64)
    assert b["extra_calls"] == 150 - (6400 + 400) / 64 and abs(b["tail_pos"] - 400 / 6800) < 1e-12, b
    assert decide_band(0.08, 0.09, 0.05, 0.02) == "pass"
    assert decide_band(0.01, 0.02, 0.05, 0.02) == "fail"
    assert decide_band(0.02, 0.08, 0.05, 0.02) == "inconclusive"
    mk = lambda utc, run: {"utc": utc, "root_pid": 1, "run": run}  # noqa: E731
    w = lambda pid, cpu: {"pid": pid, "ppid": 1, "cpu_pct": cpu}  # noqa: E731
    samples = [mk("2026-10-04T00:00:00Z", [w(5, 0.1), w(7, 95), w(9, 90)]),
               mk("2026-10-04T00:00:05Z", [w(5, 0.1), w(7, 95), w(9, 10)]),
               mk("2026-10-04T00:00:10Z", [w(5, 0.1), w(7, 2), w(9, 1)])]
    ws = workers(samples, 2)
    assert [p for p, _, _ in ws] == [7, 9] and ws[0][1] == 5.0 and ws[1][1] == 0.0, ws
    assert slowest_rank(ws) == 0  # pid 7 has the most CPU seconds
    assert slowest_rank([(1, 99.0, 50.0), (2, 10.0, 60.0)]) == 1  # CPU seconds, not finish time
    assert slowest_rank([(1, 10.0, 60.0), (2, 99.0, 60.0)]) is None  # tie: no rank
    assert workers([], 2) == [] and slowest_rank([]) is None  # no samples: no crash, no rank
    s8 = symbols(8, 64)
    tie = [{"idle": 0.05, "slowest_rank": None}, {"idle": 0.05, "slowest_rank": None}]
    assert not balance(tie, 512, s8)["systematic"], "tied ranks must not narrow the band"
    same = [{"idle": 0.05, "slowest_rank": 3}, {"idle": 0.05, "slowest_rank": 3}]
    assert balance(same, 512, s8)["systematic"]
    flag = lambda c, u: {"name": "x", "flags": {"contaminated": c, "unmonitored": u}}  # noqa: E731
    assert blocked([flag(False, False)]) == [] and blocked([flag(True, False)]) == ["x"]
    assert blocked([flag(False, True)]) == ["x"]
    need = idle_needed(0.64, 0.02)
    assert abs(1 / (1 - need["systematic"]) - 1 - 0.07) < 1e-12 and abs(need["statistical"] * 0.64 - need["systematic"]) < 1e-12
    try:
        workers(samples, 3)
    except AssertionError:
        pass
    else:
        raise AssertionError("workers() accepted an idle tracker process as a worker")
    print("summarize_rolling self-test: ok")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        sys.exit(self_test())
    sys.exit({"prior": prior, "measure": measure}[sys.argv[1]](*sys.argv[2:]))
