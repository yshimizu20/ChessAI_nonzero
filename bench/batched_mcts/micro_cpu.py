"""Unprofiled micro-benchmarks behind tasks/todo_cpu_analysis.md §2b.
Run (from the checkout root, PYTHONPATH=.):
  python bench/batched_mcts/micro_cpu.py <model.pth>                 # claims 24-27, 32
  python bench/batched_mcts/micro_cpu.py <model.pth> --concurrent 8  # claims 28-29
Writes nothing; redirect stdout into bench/batched_mcts/results/micro/."""
import random, subprocess, sys, time
import chess, torch
from chess_engine.inference import _legal_move_indices
from chess_engine.utils.state import createStateObj
from match import load_model

def game_to(ply, rng):
    b = chess.Board()
    while len(b.move_stack) < ply and not b.is_game_over():
        b.push(rng.choice(list(b.legal_moves)))
    return b

def shared_copy(b):
    c = b.copy(stack=False); c.move_stack = b.move_stack[:]; c._stack = b._stack[:]; return c

def us(f, n=2000):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1e6

def forward_loop(model, x, seconds):
    def fwd():
        with torch.no_grad():
            p, v = model(x); return p.cpu(), v.cpu()
    for _ in range(20): fwd()
    t0, c0, n = time.perf_counter(), time.process_time(), 0
    while time.perf_counter() - t0 < seconds: fwd(); n += 1
    w, c = time.perf_counter() - t0, time.process_time() - c0
    return n, w / n * 1e3, c / n * 1e3, c / w

def main(model_path, concurrent=0):
    rng = random.Random(0); torch.set_num_threads(1)
    if concurrent:  # claims 28-29: this process is one of `concurrent`
        m = load_model(model_path, torch.device("mps"))
        x = torch.randn(64, 21, 8, 8).to("mps")
        n, wall, cpu, busy = forward_loop(m, x, 15)
        print(f"mps B=64 x{concurrent}: calls {n} wall/call {wall:.2f} ms "
              f"cpu/call {cpu:.2f} ms cpu-busy {busy:.0%}")
        return
    for ply in (40, 78, 110):
        b = game_to(ply, rng)
        print(f"ply {len(b.move_stack)}: Board.copy {us(b.copy):.1f} us | shared-move copy "
              f"{us(lambda: shared_copy(b)):.1f} us | push+pop "
              f"{us(lambda: (b.push(chess.Move.null()), b.pop())):.1f} us | "
              f"_legal_move_indices {us(lambda: _legal_move_indices(b)):.1f} us "
              f"({b.legal_moves.count()} moves)")
    for dev in ("cpu", "mps"):
        m = load_model(model_path, torch.device(dev))
        for B in (1, 64):
            x = torch.stack([createStateObj(game_to(30, rng)) for _ in range(B)]).to(dev)
            def fwd():
                with torch.no_grad():
                    p, v = m(x); return p.cpu(), v.cpu()
            t = us(fwd, 200 if B == 1 else 50)
            print(f"{dev} forward B={B}: {t:.1f} us per call, {t / B:.1f} us per position")
    # claim 32 (step 1 gate 1): CPU B=1, eager vs channels_last vs frozen
    m = load_model(model_path, torch.device("cpu")).eval()
    x = createStateObj(game_to(30, rng)).unsqueeze(0)
    ref = m(x)
    variants = {"eager": (m, x)}
    mcl = load_model(model_path, torch.device("cpu")).eval().to(memory_format=torch.channels_last)
    variants["channels_last"] = (mcl, x.contiguous(memory_format=torch.channels_last))
    with torch.no_grad():
        frozen = torch.jit.freeze(torch.jit.trace(mcl, variants["channels_last"][1]))
    variants["channels_last+freeze"] = (frozen, variants["channels_last"][1])
    for name, (mod, xx) in variants.items():
        def fwd():
            with torch.no_grad():
                p, v = mod(xx); return p, v
        p, v = fwd()
        d = max(float((p - ref[0]).abs().max()), float((v - ref[1]).abs().max()))
        print(f"cpu B=1 {name}: {us(fwd, 300):.1f} us, max abs diff vs eager {d:.1e}")

if __name__ == "__main__":
    if "--concurrent" in sys.argv:
        k = int(sys.argv[sys.argv.index("--concurrent") + 1])
        if "--child" not in sys.argv:
            procs = [subprocess.Popen([sys.executable, *sys.argv, "--child"]) for _ in range(k)]
            sys.exit(max(p.wait() for p in procs))
        main(sys.argv[1], concurrent=k)
    else:
        main(sys.argv[1])
