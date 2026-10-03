"""Measurements behind tasks/todo_batched_mcts.md §2.3. Read-only against the
repo; run from the worktree under test with PYTHONPATH=. (see run_all.sh).

Subcommands (each prints ONE json line):
  split <model> <seed>                 per-simulation cost split, this process
  gpu <model> <tag> <idx> <B> <secs> <device>   net-call throughput at batch B
  micro <model>                        state cost, MPS batch-1, numerics, memory, model switch
"""
import hashlib, json, os, platform, random, statistics as st, subprocess, sys, time
import chess, torch

MB = 2 ** 20


def manifest(model_path):
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"git_head": head, "cwd": os.getcwd(),
            "model_sha256": hashlib.sha256(open(model_path, "rb").read()).hexdigest()[:16],
            "torch": torch.__version__, "python": platform.python_version(),
            "machine": platform.machine(), "threads": torch.get_num_threads(),
            "load_avg": os.getloadavg(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def random_boards(n, seed, lo=4, hi=60):
    r = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(r.randint(lo, hi)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(r.choice(ms))
        if any(b.legal_moves):
            out.append(b)
    return out


def cmd_split(model_path, seed):
    """100-sim searches on 12 random openings x 3, CPU, 1 thread. The net call
    (createStateObj + forward + .item()) is timed by wrapping
    inference._forward_policy_value in THIS process only."""
    import play
    from chess_engine import inference
    from chess_engine.search.mcts import run_search
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    M = play.load_model(model_path, dev)
    real = inference._forward_policy_value
    acc = {"t": 0.0, "n": 0}

    def timed(*a, **k):
        t0 = time.perf_counter()
        r = real(*a, **k)
        acc["t"] += time.perf_counter() - t0
        acc["n"] += 1
        return r
    inference._forward_policy_value = timed
    boards = random_boards(12, seed, 6, 20)
    run_search(M, boards[0], dev, num_simulations=100)
    acc.update(t=0.0, n=0)
    t0 = time.perf_counter()
    sims = 0
    for b in boards:
        for _ in range(3):
            run_search(M, b, dev, num_simulations=100)
            sims += 100
    wall = time.perf_counter() - t0
    print(json.dumps({"kind": "split", "seed": seed, "sims": sims, "wall_s": wall,
                      "net_s": acc["t"], "net_calls": acc["n"],
                      "ms_per_sim": 1e3 * wall / sims, "net_ms_per_sim": 1e3 * acc["t"] / sims,
                      "python_ms_per_sim": 1e3 * (wall - acc["t"]) / sims, **manifest(model_path)}))


def cmd_gpu(model_path, tag, idx, B, secs, device):
    """Net calls at batch B for `secs` seconds. Each call: copy in, forward,
    copy both heads out (the sync). torch threads = 1, as production workers."""
    import play
    torch.set_num_threads(1)
    dev = torch.device(device)
    M = play.load_model(model_path, dev)
    x = torch.randint(0, 2, (B, 21, 8, 8)).float()

    def call():
        with torch.no_grad():
            p, v = M(x.to(dev))
            p.cpu(); v.cpu()
    for _ in range(20):
        call()
    lat = []
    t_end = time.perf_counter() + secs
    t0 = time.perf_counter()
    while time.perf_counter() < t_end:
        s = time.perf_counter(); call(); lat.append(time.perf_counter() - s)
    wall = time.perf_counter() - t0
    lat.sort()
    q = lambda f: 1e3 * lat[min(len(lat) - 1, int(f * len(lat)))]
    print(json.dumps({"kind": "gpu", "tag": tag, "idx": idx, "B": B, "secs": secs, "device": device,
                      "calls": len(lat), "wall_s": wall, "pos_per_s": len(lat) * B / wall,
                      "mean_ms": 1e3 * wall / len(lat), "p50_ms": q(0.5), "p90_ms": q(0.9),
                      "p99_ms": q(0.99), "max_ms": 1e3 * lat[-1], **manifest(model_path)}))


def cmd_micro(model_path):
    import play
    from chess_engine.inference import _legal_values
    from chess_engine.utils.state import createStateObj
    torch.set_num_threads(1)
    out = {"kind": "micro"}
    boards = random_boards(1000, 7)
    t = time.perf_counter()
    for b in boards:
        createStateObj(b)
    out["create_state_us"] = 1e6 * (time.perf_counter() - t) / len(boards)
    x = torch.stack([createStateObj(b) for b in boards])

    cpu = torch.device("cpu"); mps = torch.device("mps")
    Mc = play.load_model(model_path, cpu)
    n_params = sum(p.numel() for p in Mc.parameters())
    out["params"] = n_params; out["weights_mb"] = n_params * 4 / MB
    base_alloc = torch.mps.current_allocated_memory()
    Mm = play.load_model(model_path, mps)
    out["mps_alloc_1_model_mb"] = (torch.mps.current_allocated_memory() - base_alloc) / MB
    Mm2 = play.load_model(model_path, mps)
    out["mps_alloc_2_models_mb"] = (torch.mps.current_allocated_memory() - base_alloc) / MB

    with torch.no_grad():
        # MPS batch-1 latency
        for _ in range(20): Mm(x[:1].to(mps))[0].cpu()
        t = time.perf_counter()
        for i in range(200): Mm(x[i:i + 1].to(mps))[0].cpu()
        out["mps_b1_ms"] = 1e3 * (time.perf_counter() - t) / 200
        # numerics vs CPU batch-1, over legal-move logits and values
        pc = torch.cat([Mc(x[i:i + 1])[0] for i in range(len(boards))])
        vc = torch.cat([Mc(x[i:i + 1])[1] for i in range(len(boards))]).reshape(-1)
        def diffs(model, dev, B):
            ps, vs = [], []
            for i in range(0, len(boards), B):
                p, v = model(x[i:i + B].to(dev)); ps.append(p.cpu()); vs.append(v.cpu())
            p = torch.cat(ps); v = torch.cat(vs).reshape(-1)
            dl = max(float((_legal_values(b, p[i].permute(1, 2, 0))[1]
                            - _legal_values(b, pc[i].permute(1, 2, 0))[1]).abs().max())
                     for i, b in enumerate(boards))
            return {"max_abs_dlogit": dl, "max_abs_dvalue": float((v - vc).abs().max())}
        out["mps_b64_vs_cpu_b1"] = diffs(Mm, mps, 64)
        out["mps_b256_vs_cpu_b1"] = diffs(Mm, mps, 256)
        out["cpu_b64_vs_cpu_b1"] = diffs(Mc, cpu, 64)
        # memory during batch-64 calls + resident-model switch cost (3 repeats)
        xb = x[:64]
        def call(m):
            p, v = m(xb.to(mps)); p.cpu(); v.cpu()
        for _ in range(30): call(Mm); call(Mm2)
        out["mps_driver_mb_batch64"] = torch.mps.driver_allocated_memory() / MB
        sw = {"A_only_ms": [], "A_B_alternating_ms": []}
        for _ in range(3):
            for name, seq in (("A_only_ms", (Mm, Mm)), ("A_B_alternating_ms", (Mm, Mm2))):
                t = time.perf_counter()
                for _ in range(150):
                    for m in seq: call(m)
                sw[name].append(1e3 * (time.perf_counter() - t) / 300)
        out["model_switch"] = sw
    out.update(manifest(model_path))
    print(json.dumps(out))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "split":
        cmd_split(a[1], int(a[2]))
    elif a[0] == "gpu":
        cmd_gpu(a[1], a[2], int(a[3]), int(a[4]), float(a[5]), a[6])
    elif a[0] == "micro":
        cmd_micro(a[1])
    else:
        sys.exit(__doc__)
