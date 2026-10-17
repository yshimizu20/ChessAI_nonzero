"""Tests for chess_engine/continuous_loop.py: the pure functions, LoopState and
the driver's step order / collapse stop (steps stubbed, nothing launched)."""

import json
import math
import os

import numpy as np
import pytest

from chess_engine import continuous_loop as cl


# buffer_dirs -------------------------------------------------------------------

def _manifest(gens):
    return [{"gen": g, "dir": f"d{g}"} for g in gens]


def test_buffer_dirs_ages_out_seed_generations():
    m = _manifest([-1, 0] + list(range(1, 13)))
    assert cl.buffer_dirs(m, 1) == ["d-1", "d0", "d1"]
    assert cl.buffer_dirs(m, 10) == [f"d{g}" for g in range(-1, 11)]   # 12 gens
    assert cl.buffer_dirs(m, 11) == [f"d{g}" for g in range(0, 12)]    # -1 aged out
    assert cl.buffer_dirs(m, 12) == [f"d{g}" for g in range(1, 13)]    # 0 aged out
    assert cl.buffer_dirs(list(reversed(m)), 3, keep=2) == ["d2", "d3"]  # oldest first


# two_stage_sample ----------------------------------------------------------------

def test_two_stage_sample_shape_and_bounds():
    parts = [f"p{i}" for i in range(20)]
    counts = [100 + 10 * i for i in range(20)]
    out = cl.two_stage_sample(parts, counts, 500, np.random.default_rng(0))
    names = [p for p, _ in out]
    assert names == sorted(names, key=parts.index)            # order of `parts`
    assert sum(len(r) for _, r in out) == 500
    drawn = sum(counts[parts.index(p)] for p in names)
    assert drawn >= 1000                                      # stage 1 holds >= 2n
    for p, rows in out:
        assert rows.dtype == np.int64 and (np.diff(rows) > 0).all()
        assert rows[0] >= 0 and rows[-1] < counts[parts.index(p)]


def test_two_stage_sample_stops_drawing_parts_at_2n():
    counts = [1000] * 50
    out = cl.two_stage_sample(list(range(50)), counts, 1000, np.random.default_rng(1))
    assert len(out) <= 2                                      # 2 parts reach 2n = 2000


def test_two_stage_sample_takes_everything_when_short():
    out = cl.two_stage_sample(["a", "b", "c"], [3, 0, 2], 100, np.random.default_rng(2))
    assert {p: r.tolist() for p, r in out} == {"a": [0, 1, 2], "c": [0, 1]}


def test_two_stage_sample_share_is_position_proportional():
    """Expected share per group = its share of positions, though group B's parts
    are 4x larger. A size-proportional stage-1 draw (plan Rev 2's wording) gives
    A ~0.19 here: big parts are weighted twice."""
    parts = [("A", i) for i in range(40)] + [("B", i) for i in range(10)]
    counts = [100] * 40 + [400] * 10                          # A 4000 pos, B 4000 pos
    shares = []
    for seed in range(300):
        out = cl.two_stage_sample(parts, counts, 500, np.random.default_rng(seed))
        a = sum(len(r) for p, r in out if p[0] == "A")
        shares.append(a / 500)
    assert abs(np.mean(shares) - 0.5) < 0.03, np.mean(shares)


def test_two_stage_sample_refuses_bad_input():
    rng = np.random.default_rng(0)
    for parts, counts, n in ((["a"], [5], 0), (["a"], [0], 5), (["a", "b"], [5], 5),
                             (["a"], [-1], 1)):
        with pytest.raises(ValueError):
            cl.two_stage_sample(parts, counts, n, rng)


def test_two_stage_sample_is_deterministic_in_the_seed():
    a = cl.two_stage_sample(list(range(30)), [50] * 30, 200, np.random.default_rng(7))
    b = cl.two_stage_sample(list(range(30)), [50] * 30, 200, np.random.default_rng(7))
    assert [(p, r.tolist()) for p, r in a] == [(p, r.tolist()) for p, r in b]


# wls_slope -------------------------------------------------------------------------

def test_wls_slope_exact_line_and_known_variance_se():
    pts = [(x, 2000 + 5 * x, 24.0) for x in range(13)]
    f = cl.wls_slope(pts)
    assert f["slope"] == pytest.approx(5.0) and f["intercept"] == pytest.approx(2000.0)
    assert f["se"] == pytest.approx(24.0 / math.sqrt(182.0))  # sum (x - 6)^2 = 182
    assert f["chi2_red"] == pytest.approx(0.0, abs=1e-12) and f["n"] == 13


def test_wls_slope_weights_points_by_inverse_variance():
    # a wild point with a huge SE barely moves the line
    pts = [(0, 0.0, 1.0), (1, 1.0, 1.0), (2, 2.0, 1.0), (3, 100.0, 1e4)]
    assert cl.wls_slope(pts)["slope"] == pytest.approx(1.0, abs=1e-4)
    # hand value: two points, slope = dy/dx, se = sqrt(s0^2 + s1^2) / dx
    f = cl.wls_slope([(0, 0.0, 3.0), (2, 4.0, 4.0)])
    assert f["slope"] == pytest.approx(2.0) and f["se"] == pytest.approx(5.0 / 2)
    assert math.isnan(f["chi2_red"])


def test_wls_slope_refuses_degenerate_input():
    for pts in ([], [(0, 1.0, 1.0)], [(1, 1.0, 1.0), (1, 2.0, 1.0)],
                [(0, 1.0, 0.0), (1, 2.0, 1.0)], [(0, 1.0, float("inf")), (1, 2.0, 1.0)]):
        with pytest.raises(ValueError):
            cl.wls_slope(pts)


# ladder_levels, collapse_stop, reading, ladder_point ---------------------------------

def test_ladder_levels_holds_until_the_fit_moves_more_than_60():
    start = [1940, 2040, 2140]
    assert cl.ladder_levels(None, start) == start
    assert cl.ladder_levels(float("nan"), start) == start
    assert cl.ladder_levels(2100.0, start) == start           # +60: hold
    assert cl.ladder_levels(1980.0, start) == start           # -60: hold
    assert cl.ladder_levels(2101.0, start) == [2000, 2100, 2200]
    assert cl.ladder_levels(1974.0, start) == [1870, 1970, 2070]
    assert cl.ladder_levels(1300.0, start) == [1320, 1420, 1520]   # clamped into range
    assert cl.ladder_levels(3300.0, [3000, 3100, 3200]) == [2990, 3090, 3190]


def test_collapse_stop_and_reading():
    assert cl.collapse_stop(-15.0, 2.0) and not cl.collapse_stop(-15.0, 2.6)
    assert not cl.collapse_stop(-14.0, 2.0)                   # -10 exactly is not < -10
    assert cl.reading(6.0, 2.5) == "PASS"
    assert cl.reading(-6.0, 2.5) == "FAIL"
    assert cl.reading(4.0, 2.5) == "INCONCLUSIVE"
    assert cl.reading(-5.0, 2.5) == "INCONCLUSIVE"


def test_ladder_point_prefers_fit_free_and_flags_the_fallback():
    ok = dict(games=1000, elo=2010.0, se=12.0, elo50=2037.0, se50=24.0, scale=866.0)
    assert cl.ladder_point(ok) | {} == dict(games=1000, levels=None, scale=866.0, elo=2037.0,
                                             se=24.0, stat="fit_free", flag=False)
    flat = dict(ok, se50=float("inf"))
    p = cl.ladder_point(flat)
    assert (p["elo"], p["se"], p["stat"], p["flag"]) == (2010.0, 12.0, "fit_elo", True)
    one_level = dict(games=10, elo=2010.0, se=40.0, error="games at one level only")
    assert cl.ladder_point(one_level)["stat"] == "fit_elo"
    none = dict(games=10, error="score 10/10: no finite Elo fits")
    p = cl.ladder_point(none)
    assert p["elo"] is None and p["flag"]


# commands --------------------------------------------------------------------------

def test_selfplay_cmd_is_gen_08s_shape():
    """gen_08/gen.log line 1, with this generation's model, out dir, games and seed."""
    cmd = cl.selfplay_cmd("PY", "/o", 3)
    flags = dict(zip(cmd[3::2], cmd[4::2]))
    assert cmd[:3] == ["PY", "-m", "chess_engine.selfplay_gen"]
    assert flags == {"--model": "/o/gen_2/model.pth", "--out-dir": "/o/gen_3/selfplay",
                     "--games": "25000", "--sims": "100", "--workers": "8",
                     "--seed": "403000", "--device": "mps", "--lockstep": "on",
                     "--lockstep-games": "64", "--chunk": "625", "--tree-reuse": "on"}
    assert cl.selfplay_cmd("PY", "/o", 1)[4] == cl.GEN03     # gen_0 = gen_03


def test_train_cmd_matches_the_plan():
    cmd = cl.train_cmd("PY", "/o", 2, ["/a", "/b"])
    s = " ".join(cmd)
    assert "--model /o/gen_1/model.pth --data /a /b " in s
    assert "--exclude-parts /o/holdout_parts.json /o/newest_parts.json" in s
    assert "--sample-positions 2000000 --sample-seed 2" in s
    assert "--holdout-dir /o/holdout /o/gen_2/holdout_newest" in s
    assert "--train both --epochs 1 --lr 1e-4 --export final --out /o/gen_2/model.pth" in s


def test_monitor_cmds():
    assert cl.m1_track([1940, 2040, 2140]) == "100:fixed:1940,2040,2140:1000"
    m4 = cl.match_cmd("PY", "/m.pth", "/o/gen_4/m4", "mcts", cl.m4_seed(4))
    s = " ".join(m4)
    assert f"--model-a /m.pth --model-b {cl.GEN03} --engine mcts --sims 100" in s
    assert "--games 500" in s and "--seed 500004" in s
    m3 = " ".join(cl.match_cmd("PY", "/m.pth", "/d", "value", cl.m3_seed(4)))
    assert "--engine value --games 500" in m3 and "--sims" not in m3
    d = cl.diag_cmd("PY", "/o", 5)
    assert d[3:6] == ["diag", "--model", "/o/gen_4/model.pth"]
    sf = cl.sf_elo_cmd("PY", "/w/bench/stockfish_elo/sf_elo.py", "/sf", "/m", "T", "/out")
    assert sf == ["PY", "/w/bench/stockfish_elo/sf_elo.py", "--model", "/m", "--stockfish",
                  "/sf", "--track", "T", "--workers", "12", "--out", "/out"]
    assert cl.sf_root("/w/bench/stockfish_elo/sf_elo.py") == "/w"


# LoopState ----------------------------------------------------------------------------

def test_loop_state_persists_and_resumes(tmp_path):
    s = cl.LoopState(str(tmp_path))
    s.add_buffer(-1, "a")
    s.add_buffer(-1, "a")                                     # idempotent
    s.mark(0, "m1", seconds=3.0)
    s.set_ladder(0, [1940, 2040, 2140])
    s.set_newest(2, ["x2", "y2"])
    s.set_newest(1, ["x1", "y1"])
    t = cl.LoopState(str(tmp_path))
    assert t.done(0, "m1") and not t.done(0, "m2") and not t.done(1, "m1")
    assert t.manifest == [{"gen": -1, "dir": "a"}]
    assert t.ladder(0) == [1940, 2040, 2140] and t.ladder(1) is None
    assert t.newest_parts() == ["x1", "y1", "x2", "y2"]
    assert t.generation() == -1
    t.mark(0, "monitor")
    assert cl.LoopState(str(tmp_path)).generation() == 0


def test_recover_train_removes_stale_files_only_without_a_model(tmp_path):
    s = cl.LoopState(str(tmp_path))
    g = tmp_path / "gen_3"
    g.mkdir()
    for name in ("train.report.json", "model.meta.json", "sample_mix.json", "train.log"):
        (g / name).write_text("{}")
    assert sorted(os.path.basename(p) for p in s.recover_train(3)) == [
        "model.meta.json", "sample_mix.json", "train.report.json"]
    assert (g / "train.log").exists()
    (g / "train.report.json").write_text("{}")
    (g / "model.pth").write_bytes(b"x")
    assert s.recover_train(3) == [] and (g / "train.report.json").exists()


def test_link_dir_is_idempotent_and_refuses_a_changed_target(tmp_path):
    a, b = tmp_path / "src" / "part_00000.npz", tmp_path / "other" / "part_00000.npz"
    for p in (a, b):
        p.parent.mkdir()
        p.write_bytes(b"x")
    d = tmp_path / "links"
    cl.link_dir(str(d), [str(a)])
    cl.link_dir(str(d), [str(a)])
    assert os.path.realpath(d / "part_00000.npz") == os.path.realpath(a)
    with pytest.raises(cl.StepFailed):
        cl.link_dir(str(d), [str(b)])


# driver: step order, resume, collapse stop, summary --------------------------------------

def _monitor(k, elo, se=24.0):
    return {"generation": k,
            "m1": {"elo": elo, "se": se, "stat": "fit_free", "flag": False, "scale": 866.0,
                   "levels_played": [1940, 2040, 2140], "fit_elo": [elo, 12.0]},
            "m2": {"elo": 1420.0, "se": 20.0, "stat": "fit_free", "flag": False,
                   "fit_elo": [1421.0, 10.0]},
            "m3": {"elo": 0.0, "elo_se": 20.0, "W": 1, "D": 2, "L": 1, "unfinished": 0},
            "m4": {"elo": 2.0 * k, "elo_se": 14.0, "W": 1, "D": 2, "L": 1, "unfinished": 0}}


class _FakeDriver(cl.Driver):
    def __init__(self, out, elo_of):
        super().__init__(out, "PY", "/w/bench/stockfish_elo/sf_elo.py", "/sf", 12)
        self.calls, self.elo_of = [], elo_of
        for name in ("selfplay", "train", "m1", "m2", "m3", "m4", "m5"):
            setattr(self, f"do_{name}", self._rec(name))

    def _rec(self, name):
        def f(k):
            self.calls.append((k, name))
        return f

    def setup(self):
        pass

    def do_monitor(self, k):
        self.calls.append((k, "monitor"))
        d = os.path.join(self.out, f"gen_{k}")
        os.makedirs(d, exist_ok=True)
        cl._write_json(_monitor(k, self.elo_of(k)), os.path.join(d, "monitor.json"))
        cl.write_summary(self.out)


def test_driver_step_order_and_resume(tmp_path):
    d = _FakeDriver(str(tmp_path), lambda k: 2000.0 + 5 * k)
    assert d.run(2) == 0
    assert d.calls == ([(0, s) for s in cl.STEPS_GEN0] + [(1, s) for s in cl.STEPS]
                       + [(2, s) for s in cl.STEPS])
    again = _FakeDriver(str(tmp_path), lambda k: 2000.0 + 5 * k)
    assert again.run(3) == 0
    assert again.calls == [(3, s) for s in cl.STEPS]           # 0..2 skipped
    text = (tmp_path / "summary.md").read_text()
    assert "M1 WLS slope over 4 points: +5.00" in text and "M4 WLS slope: +2.00" in text


def test_driver_collapse_stop_at_generation_6_only(tmp_path):
    d = _FakeDriver(str(tmp_path), lambda k: 2000.0 - 40 * k)
    assert d.run(12) == 0
    assert max(k for k, _ in d.calls) == 6
    assert "collapse stop at gen 6" in cl.LoopState(str(tmp_path)).stopped
    assert _FakeDriver(str(tmp_path), lambda k: 0.0).run(12) == 0  # stays stopped
    flat = tmp_path / "flat"
    d = _FakeDriver(str(flat), lambda k: 2000.0 - 3 * k)        # mild decline: no stop
    assert d.run(7) == 0 and max(k for k, _ in d.calls) == 7


def test_write_summary_handles_a_missing_m1_fit(tmp_path):
    for k, elo in ((0, 2037.0), (1, None), (2, 2050.0)):
        os.makedirs(tmp_path / f"gen_{k}")
        mon = _monitor(k, elo)
        if elo is None:
            mon["m1"].update(se=None, stat=None, flag=True)
        cl._write_json(mon, str(tmp_path / f"gen_{k}" / "monitor.json"))
    cl.write_summary(str(tmp_path))
    text = (tmp_path / "summary.md").read_text()
    assert "M1 WLS slope over 2 points: +6.50" in text
    assert "| 1 | [1940, 2040, 2140] | n/a | None |" in text
    assert "Reading undefined: generation(s) [1] have no M1 fit" in text
    assert "Reading if final: **undefined (missing points)**" in text
    assert "PASS" not in text and "M1(gen 2) - M1(gen 0) = +13.0" in text


def test_write_summary_names_m4_points_without_an_elo(tmp_path):
    for k in range(3):
        os.makedirs(tmp_path / f"gen_{k}")
        mon = _monitor(k, 2000.0 + k)
        if k == 2:
            mon["m4"].update(elo=None, elo_se=None, W=500, D=0, L=0)
        cl._write_json(mon, str(tmp_path / f"gen_{k}" / "monitor.json"))
    cl.write_summary(str(tmp_path))
    text = (tmp_path / "summary.md").read_text()
    assert "M4 WLS slope: +2.00 ± 19.80 Elo/gen (2 points; no finite Elo at gen(s) [2], left out)" in text
    assert "| 2 | n/a | 500-0-0 | 0 |" in text


def _write_monitor_inputs(g, m1_result):
    for name, res in (("m1", m1_result), ("m2", dict(games=1000, elo=1420.0, se=10.0,
                                                     elo50=1421.0, se50=20.0, scale=500.0))):
        os.makedirs(g / name)
        (g / name / "summary.json").write_text(json.dumps({"meta": {}, "results": [res]}))
    for name in ("m3", "m4"):
        os.makedirs(g / name)
        (g / name / "summary.json").write_text(json.dumps(
            {"games": 500, "W": 200, "D": 100, "L": 200, "unfinished": 0, "elo": 0.0,
             "elo_se": 14.0, "seconds": 1.0, "avg_plies": 90.0}))


def test_real_monitor_step_writes_monitor_and_stops_on_a_missing_m1_fit(tmp_path):
    d = cl.Driver(str(tmp_path), "PY", "/w/bench/stockfish_elo/sf_elo.py", "/sf", 12)
    d.state.set_ladder(0, [1940, 2040, 2140])
    _write_monitor_inputs(tmp_path / "gen_0", dict(games=1000, elo=2010.0, se=12.0,
                                                   elo50=2037.0, se50=24.0, scale=866.0))
    assert d.do_monitor(0) == {}
    mon = json.loads((tmp_path / "gen_0" / "monitor.json").read_text())
    assert mon["m1"]["elo"] == 2037.0 and mon["m1"]["levels_played"] == [1940, 2040, 2140]
    assert mon["m4"]["elo_se"] == 14.0 and "m5" not in mon
    d.state.set_ladder(1, [1940, 2040, 2140])
    g1 = tmp_path / "gen_1"
    _write_monitor_inputs(g1, dict(games=1000, error="score 0/1000: no finite Elo fits"))
    (g1 / "m5.json").write_text(json.dumps(
        {"prior_entropy_mean": 1.5, "pi_argmax_ne_prior_top1": 0.3, "mean_plies": 80.0,
         "W": 14000, "D": 1000, "L": 4500, "capped_share": 0.0015}))
    with pytest.raises(cl.StepFailed, match="M1 has no Elo fit"):
        d.do_monitor(1)
    assert json.loads((g1 / "monitor.json").read_text())["m1"]["elo"] is None


# kill safety -----------------------------------------------------------------------------

def test_run_step_child_inherits_the_driver_lock(tmp_path):
    """The child holds the flock too, so a SIGKILLed driver's orphaned step
    still blocks a second driver."""
    import fcntl
    import sys
    lock = open(tmp_path / "driver.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    d = cl.Driver(str(tmp_path), sys.executable, "/w/b/s/sf.py", "/sf", 12, lock_fd=lock.fileno())
    d.run_step([sys.executable, "-c", f"import os; os.fstat({lock.fileno()})"],
               str(tmp_path / "ok.log"))
    lock.close()
    no_lock = cl.Driver(str(tmp_path), sys.executable, "/w/b/s/sf.py", "/sf", 12)
    with pytest.raises(cl.StepFailed):
        no_lock.run_step([sys.executable, "-c", "import os; os.fstat(99)"],
                         str(tmp_path / "bad.log"))
    assert "EXIT 0" in (tmp_path / "ok.log").read_text()


def test_stale_selfplay_tmp_only_in_an_otherwise_empty_dir(tmp_path):
    sp = tmp_path / "selfplay"
    assert cl.stale_selfplay_tmp(str(sp)) == []                 # no dir
    sp.mkdir()
    assert cl.stale_selfplay_tmp(str(sp)) == []                 # empty
    (sp / "tmpab12.tmp").write_text("{")
    assert cl.stale_selfplay_tmp(str(sp)) == [str(sp / "tmpab12.tmp")]
    (sp / "part_00000.npz").write_bytes(b"x")
    assert cl.stale_selfplay_tmp(str(sp)) == []                 # a part: never touch
    (sp / "part_00000.npz").unlink()
    (sp / "meta.json").write_text("{}")
    assert cl.stale_selfplay_tmp(str(sp)) == []                 # meta present: resume path


def test_main_refuses_a_second_driver(tmp_path):
    import fcntl
    out = tmp_path / "cont"
    out.mkdir()
    with open(out / "driver.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cl.main(["run", "--out", str(out), "--generations", "0"]) == 1
