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
"""

from collections import deque

from chess_engine.inference import policy_value_eval_batch
from chess_engine.search.mcts import search_coroutine


def run_lockstep(starts, models, device, prior_temp, batch_games, batch_hist=None,
                 evaluate=None):
    """Play the games of `starts` with up to `batch_games` in flight. -> {key: result}.

    starts: ordered (key, make_game) pairs, keys distinct; make_game() is
    called when the game enters the batch (lazy). models: the nets a game's
    model_idx indexes. batch_hist (a Counter) counts the sizes of the batched
    forwards, one entry per non-empty group per step. evaluate: the batched
    evaluator, policy_value_eval_batch's signature (None = that function);
    callers pass their own module's name for it so the identity gates can
    patch it there.
    """
    if batch_games < 1:
        raise ValueError("lockstep needs batch_games >= 1")
    if evaluate is None:
        evaluate = policy_value_eval_batch
    queue, results, live = deque(starts), {}, {}

    def park(key, game, root):
        """Deliver `root` to the game (None = start it), then park its next
        search's first request in `live`, or record the finished game. A
        loop: a search that finishes without a request (every simulation hit
        a terminal, or a reused root) hands its root straight back."""
        while True:
            try:
                board, kwargs, model_idx = next(game) if root is None else game.send(root)
            except StopIteration as done:
                results[key] = done.value
                return
            if not 0 <= model_idx < len(models):
                raise ValueError(f"model_idx {model_idx} out of range for {len(models)} models")
            if "prior_temp" in kwargs:
                kwargs = dict(kwargs)
                # A statement, not an assert: python -O would strip the pop.
                if kwargs.pop("prior_temp") != prior_temp:
                    raise ValueError("lockstep batches share one prior_temp")
            search = search_coroutine(board, **kwargs)
            try:
                live[key] = (game, search, model_idx, next(search)[0])
                return
            except StopIteration as done:
                root = done.value

    def fill():
        """Top `live` up from the queue (a loop: games may end at once)."""
        while queue and len(live) < batch_games:
            key, make_game = queue.popleft()
            park(key, make_game(), None)

    fill()
    while live:
        groups = [[] for _ in models]
        for key, (_, _, model_idx, _) in live.items():
            groups[model_idx].append(key)
        outs = []
        for model, keys in zip(models, groups):
            if keys:
                if batch_hist is not None:
                    batch_hist[len(keys)] += 1
                group_outs = evaluate(model, [live[k][3] for k in keys], device, prior_temp)
                if len(group_outs) != len(keys):  # checked before any search moves on
                    raise ValueError(f"evaluator returned {len(group_outs)} outputs "
                                     f"for {len(keys)} positions")
                outs.append(group_outs)
            else:
                outs.append(())
        for keys, group_outs in zip(groups, outs):
            for key, out in zip(keys, group_outs):
                game, search, model_idx, _ = live[key]
                try:
                    live[key] = (game, search, model_idx, search.send(out)[0])
                except StopIteration as done:
                    del live[key]
                    park(key, game, done.value)
        fill()
    return results
