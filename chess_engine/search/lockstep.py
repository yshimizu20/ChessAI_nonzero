"""One lockstep driver for self-play and the arena: many games in flight, the
position every search waits on evaluated in batched forwards.

Plan: tasks/todo_lockstep_driver.md in the main checkout. Callers:
selfplay_gen.play_chunk_lockstep (one model) and match.play_jobs_lockstep
(two models, "a" = index 0, "b" = index 1). Everything game-specific (noise,
temperature, records, side selection, tree reuse, the move pick) lives in the
caller's game generator; this module only batches.

A game is a generator. When a move is due it yields `(board, search_kwargs,
model_idx)`: the search_coroutine arguments for that move and the index into
`models` whose net evaluates it. It receives the searched root through
send() and finally returns its result. A search_kwargs `prior_temp` key, if
present, is removed and must equal the driver's `prior_temp` (prior_temp
belongs to the evaluator, and one batch has one).

Batch composition (what keeps a run byte-identical to the two loops this
replaced): every step groups the games in flight by model_idx, in index
order 0..n-1, games inside a group in `live` insertion order; a game whose
search finishes is deleted from `live` and re-inserted at the end when its
next search starts; `live` is refilled from the queue after the step only.
Every non-empty group is evaluated before any search receives its output,
so an evaluator exception leaves no game half-advanced. StopIteration is
caught only around a game's or a search's next()/send(), never around the
evaluator.

Checks the two loops did not have (they only change how a broken call
fails): batch_games < 1 is refused for self-play too (it used to end in a
KeyError, or return empty arrays for no games); an evaluator that returns a
wrong number of outputs raises before any search moves on (it used to be
truncated by zip); a request without prior_temp is accepted (the arena's
never carry one), and the caller's kwargs dict is not mutated.

Pipelined halves (halves=2, one model only; plan: tasks/todo_overnight_speed.md
§4 step 2). The games in flight are split in two halves, each with its own
`live` dict, and the net call is split in two: submit (encode, copy, launch
the forward, no wait) and collect (wait for the outputs, prior math). While
the device runs one half's forward, Python advances the other half:

    fill both halves; submit(A)
    while either half has a game:
        advance(B)   # deliver B's collected outputs to B's searches, refill
        collect(A)   # wait for A's forward
        submit(B)    # B's new requests
        swap A, B

At every collect exactly one call is in flight (the device stream runs in
order, so a collect also waits for every call queued before it; queuing two
would make the second wait behind the first). Warm-up: the first advance(B)
has nothing to deliver (B was filled with A, before the first submit), so B's
first submit follows A's first collect. Drain: a half with no game skips its
submit, and then its collect; the other half goes on alone, sequentially;
the loop ends when both halves are empty. A new game joins the half with
fewer games, ties to half 0, so the initial fill alternates (half 0 gets
ceil(batch_games / 2) games, half 1 floor) and a later refill always goes to
the half being advanced (the other half is full while the queue lasts); a
game never changes half. Per half the rules above hold: a half's outputs are
counted before any of its searches moves on, and an exception in a submit or
collect leaves no game of that half half-advanced (the other half may have
been advanced by then: its step completed). batch_hist counts each half's
forward. Each search is unchanged, so with per-board outputs (an identity
stub) the results equal halves=1's; real forwards of half the batch round
differently.

Virtual loss (a search with vl_k > 1; plan §4 step 3): such a search's
request may be a LIST of `(board, True)` (several leaves of one search,
mcts.search_coroutine; the driver creates every search with batched=True,
which a vl_k > 1 search requires). Every step flattens the positions of all requests
of a group (halves=2: of a half) into one evaluator call, in `live` order, a
list request's boards in its order, and splits the outputs back: a list
request gets the list of its outputs. The output count is checked against
the positions before any search moves on, and batch_hist counts positions
per call. A step with single requests only is exactly the bookkeeping above.

On any exception the driver closes every search in flight before it
propagates, so a search's `finally` returns its private board to the root
and clears its pending virtual losses (a vl_k > 1 search reserves path
counters in its tree while it waits); the games themselves are not closed.
"""

from collections import deque

from chess_engine.inference import (collect_policy_value_batch, policy_value_eval_batch,
                                    submit_policy_value_batch)
from chess_engine.search.mcts import search_coroutine


def _boards_of(request):
    """What `live` keeps of a search request: its board, or the list of the
    boards of a list request (virtual loss)."""
    if isinstance(request, list):
        return [board for board, _ in request]
    return request[0]


class _Games:
    """The game and search bookkeeping both loops share: the queue of games
    not started yet, the results of finished ones, and the games in flight,
    held in one `live` dict per half (`lives`), {key: (game, search,
    model_idx, request board or list of boards)}."""

    def __init__(self, starts, n_models, prior_temp, halves=1):
        self.queue, self.results = deque(starts), {}
        self.n_models, self.prior_temp = n_models, prior_temp
        self.lives = tuple({} for _ in range(halves))

    def close(self):
        """Close every search in flight (their finally blocks run)."""
        for live in self.lives:
            for _, search, _, _ in live.values():
                search.close()

    def park(self, live, key, game, root):
        """Deliver `root` to the game (None = start it), then park its next
        search's first request in `live`, or record the finished game. A
        loop: a search that finishes without a request (every simulation hit
        a terminal, or a reused root) hands its root straight back."""
        while True:
            try:
                board, kwargs, model_idx = next(game) if root is None else game.send(root)
            except StopIteration as done:
                self.results[key] = done.value
                return
            if not 0 <= model_idx < self.n_models:
                raise ValueError(f"model_idx {model_idx} out of range for {self.n_models} models")
            if "prior_temp" in kwargs:
                kwargs = dict(kwargs)
                # A statement, not an assert: python -O would strip the pop.
                if kwargs.pop("prior_temp") != self.prior_temp:
                    raise ValueError("lockstep batches share one prior_temp")
            search = search_coroutine(board, **kwargs, batched=True)  # list requests OK
            try:
                live[key] = (game, search, model_idx, _boards_of(next(search)))
                return
            except StopIteration as done:
                root = done.value

    def fill(self, lives, batch_games):
        """Top the `lives` up from the queue to `batch_games` games in all (a
        loop: games may end at once). A new game joins the dict with the
        fewest games, ties to the first."""
        while self.queue:
            sizes = [len(live) for live in lives]
            if sum(sizes) >= batch_games:
                return
            key, make_game = self.queue.popleft()
            self.park(lives[sizes.index(min(sizes))], key, make_game(), None)

    def deliver(self, live, keys, outs):
        """Send each search of `keys` (in `live`) its output, in order; a
        finished search's game is deleted from `live` and parked again (its
        next search, if any, re-enters at the end)."""
        for key, out in zip(keys, outs):
            game, search, model_idx, _ = live[key]
            try:
                live[key] = (game, search, model_idx, _boards_of(search.send(out)))
            except StopIteration as done:
                del live[key]
                self.park(live, key, game, done.value)


def _checked(outs, n):
    """`outs`, after checking there are `n`, one per position (before any
    search moves on)."""
    if len(outs) != n:
        raise ValueError(f"evaluator returned {len(outs)} outputs for {n} positions")
    return outs


def _flatten(live, keys):
    """-> (the positions `keys` wait on, in key order, a list request's boards
    in its order; sizes = per key the length of its list request or None for
    one board, or sizes None when no request is a list)."""
    boards, sizes = [], []
    for key in keys:
        request = live[key][3]
        if isinstance(request, list):
            boards += request
            sizes.append(len(request))
        else:
            boards.append(request)
            sizes.append(None)
    return boards, (sizes if any(size is not None for size in sizes) else None)


def _split(outs, sizes):
    """Outputs in _flatten's order -> one per key: its output, or the list of
    its outputs for a list request. sizes None: `outs` as it is."""
    if sizes is None:
        return outs
    per_key, i = [], 0
    for size in sizes:
        if size is None:
            per_key.append(outs[i])
            i += 1
        else:
            per_key.append(list(outs[i:i + size]))
            i += size
    return per_key


def run_lockstep(starts, models, device, prior_temp, batch_games, batch_hist=None,
                 evaluate=None, halves=1, submit=None, collect=None):
    """Play the games of `starts` with up to `batch_games` in flight. -> {key: result}.

    starts: ordered (key, make_game) pairs, keys distinct; make_game() is
    called when the game enters the batch (lazy). models: the nets a game's
    model_idx indexes. batch_hist (a Counter) counts the sizes of the batched
    forwards in positions, one entry per non-empty group (halves=2: per
    half) per step.
    evaluate: the batched evaluator, policy_value_eval_batch's signature
    (None = that function); callers pass their own module's name for it so
    the identity gates can patch it there. halves: 1 = one batched call per
    model per step (evaluate); 2 = the pipelined halves of the module
    docstring, one model only, through submit and collect
    (submit_policy_value_batch's and collect_policy_value_batch's
    signatures; None = those functions, passed by name as evaluate is).
    Each loop ignores the other's evaluator arguments.
    """
    if batch_games < 1:
        raise ValueError("lockstep needs batch_games >= 1")
    if halves not in (1, 2):
        raise ValueError(f"halves must be 1 or 2, got {halves!r}")
    if halves == 2 and len(models) != 1:
        raise ValueError(f"halves=2 needs exactly one model, got {len(models)}")
    games = _Games(starts, len(models), prior_temp, halves)
    try:
        if halves == 1:
            if evaluate is None:
                evaluate = policy_value_eval_batch
            _run_one(games, models, device, batch_games, batch_hist, evaluate)
        else:
            if submit is None:
                submit = submit_policy_value_batch
            if collect is None:
                collect = collect_policy_value_batch
            _run_halves(games, models[0], device, batch_games, batch_hist, submit, collect)
    except BaseException:
        games.close()  # module docstring: no search keeps a reservation
        raise
    return games.results


def _run_one(games, models, device, batch_games, batch_hist, evaluate):
    """halves=1: every step evaluates each model's group, then delivers."""
    live = games.lives[0]
    games.fill(games.lives, batch_games)
    while live:
        groups = [[] for _ in models]
        for key, (_, _, model_idx, _) in live.items():
            groups[model_idx].append(key)
        outs = []
        for model, keys in zip(models, groups):
            if keys:
                boards, sizes = _flatten(live, keys)
                if batch_hist is not None:
                    batch_hist[len(boards)] += 1
                outs.append(_split(_checked(evaluate(model, boards, device, games.prior_temp),
                                            len(boards)), sizes))
            else:
                outs.append(())
        for keys, group_outs in zip(groups, outs):
            games.deliver(live, keys, group_outs)
        games.fill(games.lives, batch_games)


def _run_halves(games, model, device, batch_games, batch_hist, submit, collect):
    """halves=2: the pipelined loop of the module docstring."""
    lives = games.lives
    pending = [None, None]  # per half: (keys, sizes, positions, handle) of its call in flight

    def start(h):  # submit half h's requests, if it has any
        live = lives[h]
        if live:
            keys = list(live)
            boards, sizes = _flatten(live, keys)
            if batch_hist is not None:
                batch_hist[len(boards)] += 1
            pending[h] = (keys, sizes, len(boards), submit(model, boards, device))

    def finish(h):  # collect half h's call -> (keys, outputs), or None
        if pending[h] is None:
            return None
        keys, sizes, n, handle = pending[h]
        pending[h] = None
        return keys, _split(_checked(collect(handle, games.prior_temp), n), sizes)

    games.fill(lives, batch_games)
    a, b, ready_b = 0, 1, None  # ready_b: B's collected (keys, outputs)
    start(a)
    while lives[0] or lives[1]:
        if ready_b is not None:
            games.deliver(lives[b], *ready_b)
        games.fill(lives, batch_games)
        ready_a = finish(a)
        start(b)
        a, b, ready_b = b, a, ready_a
