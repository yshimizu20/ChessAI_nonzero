"""Unit tests for the shared lockstep driver (chess_engine.search.lockstep).

Fake games and fake searches (no net, no chess): a fake search yields
`n` requests named "<board>#<j>" and returns a root holding the outputs it
received, so every test can check exactly what was batched with what, in
which order, and which search received which output.
"""

from collections import Counter

import pytest

from chess_engine.search import lockstep

M0, M1 = "net0", "net1"


@pytest.fixture
def fake_search(monkeypatch):
    """Patch the driver's search_coroutine; -> the list of (request, output)
    sends every search received, in order."""
    sends = []

    def search(board, n=1, **kw):
        assert "prior_temp" not in kw  # the driver strips it
        outs = []
        for j in range(n):
            request = f"{board}#{j}"
            out = yield request, True
            sends.append((request, out))
            outs.append(out)
        return ("root", board, tuple(outs))

    monkeypatch.setattr(lockstep, "search_coroutine", search)
    return sends


def recording_eval(calls, fail_on=None, exc=RuntimeError):
    def evaluate(model, boards, device, prior_temp):
        calls.append((model, list(boards)))
        if model == fail_on:
            raise exc("boom")
        return [("out", model, b) for b in boards]
    return evaluate


def game(name, moves, log=None):
    """A fake game: moves = [(requests, model_idx), ...]; returns (name, roots)."""
    roots = []
    for i, (n, model_idx) in enumerate(moves):
        roots.append((yield f"{name}{i}", {"n": n}, model_idx))
        if log is not None:
            log.append(("moved", name, i))
    return name, roots


def starts_of(spec, log=None):
    def make(name, moves):
        def make_game():
            if log is not None:
                log.append(("made", name))
            return game(name, moves, log)
        return make_game
    return [(name, make(name, moves)) for name, moves in spec]


def run(spec, models=(M0,), batch_games=2, calls=None, log=None, **kw):
    calls = [] if calls is None else calls
    hist = Counter()
    out = lockstep.run_lockstep(starts_of(spec, log), models, "cpu", 1.0, batch_games, hist,
                                evaluate=recording_eval(calls, **kw))
    return out, calls, hist


def test_one_model_batch_order_and_reinsertion(fake_search):
    """A finished search's game re-enters `live` at the end; refill only
    after the step."""
    spec = [("A", [(2, 0)]), ("B", [(1, 0), (1, 0)]), ("C", [(2, 0)]), ("D", [(1, 0)])]
    out, calls, hist = run(spec, batch_games=3)
    assert calls == [(M0, ["A0#0", "B0#0", "C0#0"]),
                     (M0, ["A0#1", "C0#1", "B1#0"]),   # B re-inserted after C
                     (M0, ["D0#0"])]                    # D enters after step 2 only
    assert hist == Counter({3: 2, 1: 1})
    assert out["A"] == ("A", [("root", "A0", (("out", M0, "A0#0"), ("out", M0, "A0#1")))])
    assert out["B"] == ("B", [("root", "B0", (("out", M0, "B0#0"),)),
                              ("root", "B1", (("out", M0, "B1#0"),))])
    assert set(out) == {"A", "B", "C", "D"}
    assert sorted(fake_search) == sorted((b, ("out", M0, b)) for _, bs in calls for b in bs)


def test_refill_only_after_the_step(fake_search):
    """A game that ends mid-step frees its slot for the next fill only: a
    survivor re-inserted later in the same step stays ahead of the newcomer,
    and the newcomer is made after every send of the step."""
    spec = [("A", [(1, 0)]), ("B", [(1, 0), (1, 0)]), ("C", [(1, 0)])]
    out, calls, _ = run(spec, batch_games=2, log=fake_search)  # one timeline
    assert calls == [(M0, ["A0#0", "B0#0"]), (M0, ["B1#0", "C0#0"])]
    assert fake_search.index(("made", "C")) > fake_search.index(("B0#0", ("out", M0, "B0#0")))


def test_two_models_group_order(fake_search):
    """Groups go 0 then 1 every step; inside a group, `live` order."""
    spec = [("X", [(1, 0), (1, 1)]), ("Y", [(1, 1), (1, 0)]), ("Z", [(1, 1), (1, 1)])]
    out, calls, hist = run(spec, models=(M0, M1), batch_games=3)
    assert calls == [(M0, ["X0#0"]), (M1, ["Y0#0", "Z0#0"]),
                     # live after step 1: X1 (m1), Y1 (m0), Z1 (m1), in send order
                     (M0, ["Y1#0"]), (M1, ["X1#0", "Z1#0"])]
    assert hist == Counter({1: 2, 2: 2})
    assert out["X"][1][1] == ("root", "X1", (("out", M1, "X1#0"),))
    assert out["Y"][1][1] == ("root", "Y1", (("out", M0, "Y1#0"),))


def test_empty_group_is_skipped(fake_search):
    out, calls, hist = run([("A", [(1, 1)])], models=(M0, M1))
    assert calls == [(M1, ["A0#0"])] and hist == Counter({1: 1})


def test_game_that_ends_at_its_first_move(fake_search):
    """A game that returns before any request is recorded and the queue
    moves on at once, in the same fill."""
    spec = [("E0", []), ("A", [(1, 0)]), ("E1", []), ("E2", []), ("B", [(1, 0)])]
    log = []
    out, calls, hist = run(spec, batch_games=2, log=log)
    assert out["E0"] == ("E0", []) and out["E2"] == ("E2", [])
    assert calls == [(M0, ["A0#0", "B0#0"])]
    assert log[:5] == [("made", "E0"), ("made", "A"), ("made", "E1"), ("made", "E2"),
                       ("made", "B")]


def test_all_games_end_without_a_request(fake_search):
    out, calls, hist = run([(f"E{i}", []) for i in range(50)], batch_games=2)
    assert len(out) == 50 and calls == [] and hist == Counter()


def test_search_that_ends_with_no_request(fake_search):
    """A search with no request hands its root straight back: the game's
    next move is searched in the same park, before any evaluation."""
    out, calls, _ = run([("A", [(0, 0), (0, 0), (1, 0)])], batch_games=1)
    assert calls == [(M0, ["A2#0"])]
    assert out["A"][1][:2] == [("root", "A0", ()), ("root", "A1", ())]


@pytest.mark.parametrize("exc", [RuntimeError, StopIteration])
def test_evaluator_exception_leaves_no_game_half_advanced(fake_search, exc):
    """Every group is evaluated before any search moves on, and an exception
    in the evaluator (even StopIteration) propagates instead of ending a game."""
    log = []
    spec = [("X", [(1, 0)]), ("Y", [(1, 1)]), ("Z", [(1, 0)])]
    with pytest.raises(exc):
        run(spec, models=(M0, M1), batch_games=3, log=log, fail_on=M1, exc=exc)
    assert fake_search == []  # model 0's group was evaluated but not delivered
    assert not any(e[0] == "moved" for e in log)


def test_evaluator_output_count_checked_before_any_send(fake_search):
    def short(model, boards, device, prior_temp):
        return [None] * (len(boards) - 1)

    starts = starts_of([("A", [(1, 0)]), ("B", [(1, 0)])])
    with pytest.raises(ValueError, match="1 outputs for 2"):
        lockstep.run_lockstep(starts, (M0,), "cpu", 1.0, 2, evaluate=short)
    assert fake_search == []


def test_batch_games_one_is_sequential(fake_search):
    log = []
    spec = [("A", [(2, 0), (1, 0)]), ("B", [(1, 0)]), ("C", [(3, 0)])]
    out, calls, hist = run(spec, batch_games=1, log=log)
    assert hist == Counter({1: 7}) and all(len(b) == 1 for _, b in calls)
    made = [e[1] for e in log if e[0] == "made"]
    assert made == ["A", "B", "C"]
    # each game is made only after the previous one finished
    assert log.index(("made", "B")) > log.index(("moved", "A", 1))
    assert log.index(("made", "C")) > log.index(("moved", "B", 0))


def test_batch_games_below_one_refused(fake_search):
    with pytest.raises(ValueError, match="batch_games"):
        run([("A", [(1, 0)])], batch_games=0)


def test_prior_temp_stripped_and_checked(fake_search):
    kwargs = {"n": 1, "prior_temp": 1.0}

    def g():
        yield "A", kwargs, 0
        return "done"

    out = lockstep.run_lockstep([("A", g)], (M0,), "cpu", 1.0, 1,
                                evaluate=recording_eval([]))
    assert out == {"A": "done"} and kwargs == {"n": 1, "prior_temp": 1.0}

    def bad():
        yield "A", {"n": 1, "prior_temp": 2.0}, 0

    with pytest.raises(ValueError, match="prior_temp"):
        lockstep.run_lockstep([("A", bad)], (M0,), "cpu", 1.0, 1,
                              evaluate=recording_eval([]))


@pytest.mark.parametrize("idx", [-1, 2])
def test_model_idx_out_of_range(fake_search, idx):
    with pytest.raises(ValueError, match="model_idx"):
        run([("A", [(1, idx)])], models=(M0, M1))


def test_default_evaluator_is_looked_up_at_call_time(fake_search, monkeypatch):
    calls = []
    monkeypatch.setattr(lockstep, "policy_value_eval_batch", recording_eval(calls))
    out = lockstep.run_lockstep(starts_of([("A", [(1, 0)])]), (M0,), "cpu", 1.0, 1)
    assert calls == [(M0, ["A0#0"])] and out["A"][0] == "A"


# Pipelined halves (halves=2) -------------------------------------------------

class Pipe:
    """Fake submit / collect for halves=2: a handle is the submitted boards;
    collect returns ("out", board) per board. Both append to `log` (one
    timeline with the searches' sends) and check that a submit never finds a
    call in flight, so every collect has exactly one outstanding call and
    collect(A) precedes submit(B)."""

    def __init__(self, log, fail_submit=None, fail_collect=None, exc=RuntimeError):
        self.log, self.outstanding = log, 0
        self.fail_submit, self.fail_collect, self.exc = fail_submit, fail_collect, exc

    def submit(self, model, boards, device):
        assert self.outstanding == 0, "two calls in flight"
        self.outstanding += 1
        self.log.append(("submit", list(boards)))
        if self.fail_submit in boards:
            raise self.exc("boom")
        return list(boards)

    def collect(self, handle, prior_temp):
        assert self.outstanding == 1
        self.outstanding -= 1
        self.log.append(("collect", handle))
        if self.fail_collect in handle:
            raise self.exc("boom")
        return [("out", b) for b in handle]


def run_halves(spec, sends, batch_games, models=(M0,), **kw):
    """run_lockstep(halves=2) with Pipe; games, searches and the pipe all log
    to `sends` (the fake_search list). -> (results, hist, pipe)."""
    pipe = Pipe(sends, **kw)
    hist = Counter()
    out = lockstep.run_lockstep(starts_of(spec, sends), models, "cpu", 1.0, batch_games, hist,
                                halves=2, submit=pipe.submit, collect=pipe.collect)
    return out, hist, pipe


def test_halves_fill_rule_and_loop_order(fake_search):
    """7 games, batch 4. Initial fill alternates (A C | B D); each refill
    joins the half just advanced (the fewer games); half 0's searches move
    while half 1's call is in flight and vice versa; a half with no game
    skips its submit and collect."""
    spec = [("A", [(1, 0)]), ("B", [(3, 0)]), ("C", [(2, 0)]), ("D", [(1, 0)]),
            ("E", [(2, 0)]), ("F", [(1, 0)]), ("G", [(1, 0)])]
    out, hist, pipe = run_halves(spec, fake_search, batch_games=4)

    def sent(*reqs):
        return [(r, ("out", r)) for r in reqs]

    assert fake_search == [
        ("made", "A"), ("made", "B"), ("made", "C"), ("made", "D"),
        ("submit", ["A0#0", "C0#0"]),                        # half 0
        ("collect", ["A0#0", "C0#0"]),                       # warm-up: nothing to advance
        ("submit", ["B0#0", "D0#0"]),                        # half 1
        *sent("A0#0"), ("moved", "A", 0), *sent("C0#0"),     # advance half 0
        ("made", "E"),                                       # refill joins half 0
        ("collect", ["B0#0", "D0#0"]),
        ("submit", ["C0#1", "E0#0"]),
        *sent("B0#0", "D0#0"), ("moved", "D", 0),            # advance half 1
        ("made", "F"),                                       # refill joins half 1
        ("collect", ["C0#1", "E0#0"]),
        ("submit", ["B0#1", "F0#0"]),
        *sent("C0#1"), ("moved", "C", 0), *sent("E0#0"),
        ("made", "G"),                                       # the last game, half 0
        ("collect", ["B0#1", "F0#0"]),
        ("submit", ["E0#1", "G0#0"]),
        *sent("B0#1", "F0#0"), ("moved", "F", 0),
        ("collect", ["E0#1", "G0#0"]),
        ("submit", ["B0#2"]),
        *sent("E0#1"), ("moved", "E", 0), *sent("G0#0"), ("moved", "G", 0),
        ("collect", ["B0#2"]),                               # half 0 empty: no submit
        *sent("B0#2"), ("moved", "B", 0),                    # half 0 skips its collect
    ]
    assert pipe.outstanding == 0
    assert hist == Counter({2: 5, 1: 1})
    assert out["B"] == ("B", [("root", "B0", tuple(("out", f"B0#{j}") for j in range(3)))])
    assert set(out) == set("ABCDEFG")


def test_halves_odd_batch_ties_to_half_zero(fake_search):
    """batch 3: the tie at one game each goes to half 0 (ceil / floor)."""
    spec = [(n, [(1, 0)]) for n in "ABC"]
    _, hist, _ = run_halves(spec, fake_search, batch_games=3)
    submits = [e[1] for e in fake_search if e[0] == "submit"]
    assert submits == [["A0#0", "C0#0"], ["B0#0"]] and hist == Counter({2: 1, 1: 1})


def test_halves_batch_one_uses_half_zero_only(fake_search):
    spec = [("A", [(2, 0)]), ("B", [(1, 0)])]
    out, hist, _ = run_halves(spec, fake_search, batch_games=1)
    submits = [e[1] for e in fake_search if e[0] == "submit"]
    assert submits == [["A0#0"], ["A0#1"], ["B0#0"]] and set(out) == {"A", "B"}


def test_halves_games_and_searches_that_end_without_a_request(fake_search):
    spec = [("E0", []), ("A", [(0, 0), (1, 0)]), ("E1", []), ("B", [(1, 0)])]
    out, hist, _ = run_halves(spec, fake_search, batch_games=2)
    submits = [e[1] for e in fake_search if e[0] == "submit"]
    assert submits == [["A1#0"], ["B0#0"]] and set(out) == {"E0", "E1", "A", "B"}
    assert out["A"][1][0] == ("root", "A0", ())
    out, hist, _ = run_halves([(f"E{i}", []) for i in range(9)], [], batch_games=2)
    assert len(out) == 9 and hist == Counter()


def test_halves_refuse_two_models_and_bad_values(fake_search):
    with pytest.raises(ValueError, match="exactly one model"):
        run_halves([("A", [(1, 0)])], fake_search, batch_games=2, models=(M0, M1))
    for halves in (0, 3):
        with pytest.raises(ValueError, match="halves must be 1 or 2"):
            lockstep.run_lockstep(starts_of([("A", [(1, 0)])]), (M0,), "cpu", 1.0, 2,
                                  halves=halves)
    with pytest.raises(ValueError, match="model_idx"):  # the shared park check
        run_halves([("A", [(1, 1)])], fake_search, batch_games=2)


@pytest.mark.parametrize("exc", [RuntimeError, StopIteration])
def test_halves_submit_exception_leaves_the_other_half_unadvanced(fake_search, exc):
    """Half 1's first submit raises after half 0's call was collected but
    before any of half 0's searches received its output; the error
    propagates (StopIteration too)."""
    spec = [(n, [(1, 0)]) for n in "ABCD"]
    with pytest.raises(exc):
        run_halves(spec, fake_search, batch_games=4, fail_submit="B0#0", exc=exc)
    assert ("collect", ["A0#0", "C0#0"]) in fake_search
    assert not any(isinstance(e[1], tuple) or e[0] == "moved" for e in fake_search)


@pytest.mark.parametrize("exc", [RuntimeError, StopIteration])
def test_halves_collect_exception_leaves_its_half_unadvanced(fake_search, exc):
    """Half 1's collect raises: none of its searches moved; half 0 had
    completed its step (advanced) and is not submitted again."""
    spec = [(n, [(2, 0)]) for n in "ABCD"]
    with pytest.raises(exc):
        run_halves(spec, fake_search, batch_games=4, fail_collect="B0#0", exc=exc)
    received = [e[0] for e in fake_search if isinstance(e[1], tuple)]
    assert received == ["A0#0", "C0#0"]
    assert fake_search[-1] == ("collect", ["B0#0", "D0#0"])


def test_halves_output_count_checked_before_any_send(fake_search):
    def short(handle, prior_temp):
        return [None] * (len(handle) - 1)

    starts = starts_of([("A", [(1, 0)]), ("B", [(1, 0)]), ("C", [(1, 0)])])
    with pytest.raises(ValueError, match="1 outputs for 2"):
        lockstep.run_lockstep(starts, (M0,), "cpu", 1.0, 3, halves=2,
                              submit=lambda m, boards, d: list(boards), collect=short)
    assert fake_search == []


def test_halves_default_submit_collect_looked_up_at_call_time(fake_search, monkeypatch):
    pipe = Pipe([])
    monkeypatch.setattr(lockstep, "submit_policy_value_batch", pipe.submit)
    monkeypatch.setattr(lockstep, "collect_policy_value_batch", pipe.collect)
    out = lockstep.run_lockstep(starts_of([("A", [(1, 0)])]), (M0,), "cpu", 1.0, 2, halves=2)
    assert pipe.log == [("submit", ["A0#0"]), ("collect", ["A0#0"])] and out["A"][0] == "A"
