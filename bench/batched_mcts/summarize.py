"""Print the §2.3 tables from a results dir. Aggregation, stated once:
split xN: mean over the N processes; total sims/s = sum over processes.
gpu grid: total pos/s = sum over the P processes; service time = mean over
processes of (wall / calls) (what a step costs that process); tail = max p99.
Refuses a results dir whose row counts do not match the cells run_all.sh
launches: a worker that died would otherwise shrink a total silently."""
import json, statistics as st, sys
R = sys.argv[1]
GRID = {f"P{P}_B{B}": P for P in (1, 4, 8) for B in (16, 64, 256)}


def rows(name, want):
    got = [json.loads(l) for l in open(f"{R}/{name}") if l.strip()]
    if len(got) != want:
        sys.exit(f"summarize: {name} has {len(got)} rows, want {want}")
    return got


solo = rows("split_solo.jsonl", 1)
x4 = rows("split_x4.jsonl", 4)
x8 = rows("split_x8.jsonl", 8)
grid = rows("gpu_grid.jsonl", sum(GRID.values()))
counts = {t: sum(r["tag"] == t for r in grid) for t in GRID}
if counts != GRID:
    sys.exit(f"summarize: gpu_grid rows per tag {counts}, want {GRID}")


def split_line(name, rs):
    m = lambda k: st.mean(r[k] for r in rs)
    per = [r["sims"] / r["wall_s"] for r in rs]
    print(f"  {name:5s}: {m('ms_per_sim'):.2f} | {m('net_ms_per_sim'):.2f} | {m('python_ms_per_sim'):.3f}; "
          f"{sum(per):.0f} total (per process {min(per):.0f}-{max(per):.0f})")


print("split (ms/sim: total | net | python; sims/s)")
split_line("solo", solo); split_line("x4", x4); split_line("x8", x8)
print("gpu grid: P x B | total pos/s | mean service ms | max p99 ms")
for tag in GRID:
    g = [r for r in grid if r["tag"] == tag]
    print(f"  {tag:8s} | {sum(r['pos_per_s'] for r in g):7.0f} | {st.mean(r['mean_ms'] for r in g):5.1f} | {max(r['p99_ms'] for r in g):5.1f}")
mi = json.load(open(f"{R}/micro.json"))
print("micro:", json.dumps({k: v for k, v in mi.items() if k not in ("kind", "git_head", "cwd", "torch", "python", "machine", "threads", "utc")}, indent=1))
