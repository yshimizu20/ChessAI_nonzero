"""Inference helpers: turn a trained ChessModel into a move picker.

These wrap the board -> canonical state -> policy/value forward pass so a game
loop (play.py) can ask the model for a move. There is no search: the model sees
one position and returns one move. This is a play / qualitative-inspection tool,
NOT a strength estimator.

The scoring path mirrors training/self-play exactly: canonicalize the board to
the side-to-move perspective, run the policy head, and index the (8, 8, 73)
output at (from_rank, from_file, plane) for each legal move's 73-plane encoding.
All legal moves are read with one gather (_legal_values), not one .item() per
move: this runs at every MCTS expansion.

Batched evaluation (policy_value_eval_batch, for lockstep self-play): one
forward for many boards, then policy_value_eval's prior math for all of them
at once (_priors_batch: one gather, a padded softmax, the same priors as
_priors_from_policy per board, bit for bit). It is also split in two for the
pipelined lockstep driver: submit_policy_value_batch starts the forward
without waiting, collect_policy_value_batch waits and does the prior math;
policy_value_eval_batch is the two back to back (on CPU the same ops, in the
same order, as before the split; on MPS the outputs reach the host through
queued copies and an event instead of two blocking .cpu() calls, the same
bits). A batched forward is NOT bit-identical
to batch-1 forwards, on CPU or MPS (logits differ by ~1e-4 batched on CPU,
~1e-5 on MPS), so results built on it are compared with tolerances, never
bytes.
"""

import math
from typing import NamedTuple

import chess
import torch
import torch.nn.functional as F

from chess_engine import rules
from chess_engine.utils.state import createStateBatch, createStateObj
from chess_engine.utils.utils import _MOVE_ENCODING_TABLE


def _forward_policy_value(model, board, device):
    """Single forward pass. Returns (policy (8, 8, 73) tensor, value float).

    value is the side-to-move value estimate in [-1, 1] (tanh applied, the
    model's inference default). This is the one primitive both the policy-logit
    extraction and the MCTS leaf evaluation share, so a caller never runs the
    net twice to get both heads.

    A policy-only model (PolicyModel) returns logits alone; value is then None.
    """
    state = createStateObj(board)
    with torch.no_grad():
        out = model(state.unsqueeze(0).to(device))  # (1,73,8,8)[, (1,1)]
    if isinstance(out, tuple):
        policy, value = out
        value = value.item()
    else:
        policy, value = out, None
    policy = policy.permute(0, 2, 3, 1).squeeze(0)  # (8, 8, 73)
    return policy, value


_NO_VALUE_HEAD = ("policy-only model has no value head; use engine=policy "
                  "or pass a ChessModel")


def _legal_move_indices(board):
    """(moves, ranks, files, planes): the legal moves in board.legal_moves
    order and, per move, where its logit sits in the (8, 8, 73) policy.

    Black-to-move moves are rotated 180 degrees (63 - sq) into the canonical
    frame, as create_legal_mask does, and looked up in _MOVE_ENCODING_TABLE
    (built from get_73_plane_move_encoding, so the same encodings). A move with
    no table entry is skipped, as the per-move encoder's ValueError used to
    skip it; no legal move lacks one (only same-square underpromotions do).
    """
    rotate = board.turn == chess.BLACK
    table = _MOVE_ENCODING_TABLE
    moves, ranks, files, planes = [], [], [], []
    for move in board.legal_moves:
        from_sq, to_sq = move.from_square, move.to_square
        if rotate:
            from_sq, to_sq = 63 - from_sq, 63 - to_sq
        encoding = table.get((from_sq, to_sq, move.promotion))
        if encoding is None:
            continue
        square, plane = encoding
        moves.append(move)
        ranks.append(square // 8)
        files.append(square % 8)
        planes.append(plane)
    return moves, ranks, files, planes


def _legal_values(board, policy):
    """(moves, vals): the legal moves (board.legal_moves order, unencodable
    ones skipped) and a 1-D CPU tensor of their logits, in the policy's dtype.

    One indexed gather replaces a per-move policy[rank, file, plane].item().
    It reads the same elements, so the values are equal; the order must stay
    board.legal_moves order because MCTS breaks PUCT ties by the first maximum
    in dict order. A non-CPU policy is copied to the CPU once (the old per-move
    .item() synchronized with the device every move).
    """
    moves, ranks, files, planes = _legal_move_indices(board)
    if policy.device.type != "cpu":
        policy = policy.cpu()
    index = torch.tensor((ranks, files, planes), dtype=torch.long)
    vals = policy[index[0], index[1], index[2]]
    return moves, vals


def _legal_logits_from_policy(board, policy):
    """{legal chess.Move: policy logit} given a (8, 8, 73) policy tensor.

    Moves that cannot be encoded in the 73-plane space are skipped (this should
    not happen for legal moves, but matches the self-play prototype's guard).
    Keys are in board.legal_moves order; values are Python floats of the
    policy's dtype (tolist() converts exactly as per-element .item() did).
    """
    moves, vals = _legal_values(board, policy)
    return dict(zip(moves, vals.tolist()))


def legal_move_logits(model, board, device):
    """Return {legal chess.Move: policy logit} for the side to move."""
    policy, _ = _forward_policy_value(model, board, device)
    return _legal_logits_from_policy(board, policy)


def policy_value_eval(model, board, device, prior_temp=1.0, prior_reshape=None):
    """One forward pass -> (priors, value) for MCTS leaf expansion.

    priors: {legal chess.Move: probability}, a softmax over the legal moves'
    logits only (÷ prior_temp; > 1 flattens, < 1 sharpens). This matches the
    training convention (log-softmax over legal moves) and, unlike normalizing
    raw logits by their sum, stays valid for negative logits. A float
    `prior_reshape` then moves that much mass onto rank 1 (reshape_priors;
    None = off).
    value: side-to-move value estimate in [-1, 1].

    The softmax input is cast to torch's default dtype: the old code rebuilt it
    with torch.tensor() from Python floats, which lands there whatever the
    policy dtype, and priors must stay equal (a bfloat16 policy or a float64
    default would otherwise change them). Keys are in board.legal_moves order.
    """
    policy, value = _forward_policy_value(model, board, device)
    if value is None:
        raise ValueError(_NO_VALUE_HEAD)
    return _priors_from_policy(board, policy, prior_temp, prior_reshape), value


def _priors_from_policy(board, policy, prior_temp, prior_reshape=None):
    """{legal chess.Move: prior} from a (8, 8, 73) policy: softmax over the
    legal moves' logits / prior_temp, then reshape_priors(prior_reshape), in
    board.legal_moves order ({} if no legal move is encodable).
    policy_value_eval's math, shared with the batched path so both compute
    priors the same way."""
    moves, vals = _legal_values(board, policy)
    if not moves:
        return {}
    scores = vals.to(torch.get_default_dtype())
    probs = F.softmax(scores / prior_temp, dim=0)
    return reshape_priors(dict(zip(moves, probs.tolist())), prior_reshape)


def reshape_priors(priors, delta):
    """Move `delta` of prior mass onto rank 1, taken from ranks 3-10.

    A synthetic copy of the gen_03 -> gen_08 prior shift
    (tasks/todo_prior_reshape_gen03.md): the move ranking is kept, only the
    mass moves. Moves are ranked by prior, descending, ties broken by UCI
    string. Band B = ranks 3..min(10, n) with mass m; delta is clipped to
    [-0.9 * p(rank 1), +0.9 * m] so no prior goes negative. Rank 1 gains d,
    each move in B is scaled by (1 - d / m); rank 2 and ranks 11+ are
    untouched, so the total is kept. delta < 0 moves mass the other way.

    Returns `priors` itself (no copy) when delta is None or 0, with fewer than
    3 moves, or when B holds no mass; otherwise a new dict in the same key
    order. A non-finite delta raises ValueError (NaN would pass the clip).
    """
    if not delta:
        return priors
    if not math.isfinite(delta):
        raise ValueError(f"prior_reshape must be finite, got {delta}")
    if len(priors) < 3:
        return priors
    ranked = sorted(priors, key=lambda mv: (-priors[mv], mv.uci()))
    band = ranked[2:10]
    m = sum(priors[mv] for mv in band)
    if m <= 0:  # nothing to scale (underflowed priors)
        return priors
    top = ranked[0]
    d = min(max(delta, -0.9 * priors[top]), 0.9 * m)
    out = dict(priors)
    out[top] += d
    scale = 1.0 - d / m
    for mv in band:
        out[mv] *= scale
    return out


class PendingBatch(NamedTuple):
    """A batched forward started by submit_policy_value_batch and not yet
    collected: the boards (for the per-board prior math), the net's two
    outputs and `done`, the MPS event that marks them on the host (None on
    other devices: the outputs stay on the device until _host_outputs)."""
    boards: list
    policy: torch.Tensor  # (B, 73, 8, 8)
    value: torch.Tensor   # (B, 1)
    done: object = None   # torch.mps.Event, MPS only


def submit_policy_value_batch(model, boards, device):
    """Start one forward for all `boards` -> a PendingBatch. Encodes
    (createStateBatch: the planes of createStateObj per board, in one pass),
    copies the batch to `device` and calls the net, but never waits for the
    result. A policy-only model raises here.

    On MPS it also queues both outputs' copies to the host (non_blocking) and
    records an event, which commits the queued work to the GPU without
    waiting. Without that, MPS holds the kernels until the next sync, so the
    GPU would sit idle while the caller works on the CPU; and a blocking
    .cpu() costs a sync round trip (~0.2-0.5 ms on this Mac) even after the
    GPU has finished. The copies are exact, so the outputs are the same bits
    a blocking .cpu() gives.

    The boards are read again by collect_policy_value_batch, so they must
    not change until then (a waiting search does not touch its board).
    """
    boards = list(boards)
    x = createStateBatch(boards).to(device)  # == stacked createStateObj, bit for bit
    with torch.no_grad():
        out = model(x)  # (B,73,8,8), (B,1)
    if not isinstance(out, tuple):
        raise ValueError(_NO_VALUE_HEAD)
    policy, value = out
    if policy.device.type != "mps":
        return PendingBatch(boards, policy, value)
    policy = policy.to("cpu", non_blocking=True)  # host tensors, filled by the GPU
    value = value.to("cpu", non_blocking=True)
    done = torch.mps.Event()
    done.record()
    return PendingBatch(boards, policy, value, done)


def _host_outputs(pending):
    """(policy (B, 8, 8, 73) on the CPU, [value float per board]) of a
    PendingBatch. Waits for the forward: on MPS for its event (the copies are
    queued already), elsewhere through one device->host copy per head (on an
    in-order stream, also for every call queued before it)."""
    if pending.done is not None:
        pending.done.synchronize()
    return (pending.policy.permute(0, 2, 3, 1).cpu(),
            pending.value.reshape(-1).cpu().tolist())


# (from_sq, to_sq, promotion) -> plane * 64 + square: where the move's logit
# sits in one board's policy as the net outputs it, (73, 8, 8) flattened; the
# entries of _MOVE_ENCODING_TABLE, as _legal_move_indices reads them.
_MOVE_FLAT_INDEX = {key: plane * 64 + square
                    for key, (square, plane) in _MOVE_ENCODING_TABLE.items()}

# Row-length buckets of _priors_batch's padded softmax, [1, 4), [4, 8),
# [8, 16), [16, inf): torch's CPU softmax sums a row shorter than its vector
# width (4 lanes for float64, 8 for float32 on NEON / AVX2, 16 on AVX-512) one
# lane after another, and a longer row lane-wise then as a tree, so a row is
# padded only to a length on the same side of every width.
_SOFTMAX_BUCKETS = (1, 4, 8, 16, math.inf)


def _legal_flat_indices(board):
    """(moves, flat): the legal moves as _legal_move_indices gives them
    (board.legal_moves order, Black rotated, unencodable ones skipped) and,
    per move, its _MOVE_FLAT_INDEX."""
    rotate = board.turn == chess.BLACK
    table = _MOVE_FLAT_INDEX
    moves, flat = [], []
    for move in board.legal_moves:
        from_sq, to_sq = move.from_square, move.to_square
        if rotate:
            from_sq, to_sq = 63 - from_sq, 63 - to_sq
        index = table.get((from_sq, to_sq, move.promotion))
        if index is None:
            continue
        moves.append(move)
        flat.append(index)
    return moves, flat


def _priors_batch(boards, policy, prior_temp, prior_reshape=None):
    """[_priors_from_policy(board, policy[i], prior_temp, prior_reshape) per
    board], bit for bit, from one gather and one softmax per row-length bucket
    instead of one of each per board. policy: (B, 8, 8, 73) on the CPU, as
    _host_outputs gives it.

    Every board's legal logits (_legal_flat_indices order) are read with one
    gather from the net's own (73, 8, 8) layout, cast to the default dtype and
    divided by prior_temp as _priors_from_policy does, then written into rows
    padded with -inf. -inf never wins a row's max and exp(-inf) adds an exact
    0.0 to its sum, so a padded row's softmax is the unpadded one's, bit for
    bit, while both lengths take the same reduction path: rows are padded
    only within a _SOFTMAX_BUCKETS bucket. reshape_priors then runs per board,
    as before; a board with no encodable legal move gets {}.
    """
    n = len(boards)
    legal = [_legal_flat_indices(b) for b in boards]
    counts = [len(moves) for moves, _ in legal]
    out = [{} for _ in boards]
    if not any(counts):
        return out
    counts_t = torch.tensor(counts)
    board_of = torch.repeat_interleave(torch.arange(n), counts_t)  # (T,): each logit's board
    start = torch.cumsum(counts_t, 0) - counts_t
    col = torch.arange(len(board_of)) - start[board_of]  # its place in its board's row
    index = torch.tensor([i for _, flat in legal for i in flat], dtype=torch.long)
    net_layout = policy.permute(0, 3, 1, 2).reshape(n, -1)  # (B, 73 * 64), a view if contiguous
    logits = net_layout[board_of, index]
    scores = logits.to(torch.get_default_dtype()) / prior_temp
    padded = torch.full((n, max(counts)), -math.inf, dtype=scores.dtype)
    padded[board_of, col] = scores
    probs = torch.empty_like(padded)  # rows and columns outside a board's moves stay unread
    for lo, hi in zip(_SOFTMAX_BUCKETS, _SOFTMAX_BUCKETS[1:]):
        rows = [i for i, c in enumerate(counts) if lo <= c < hi]
        if len(rows) == n:  # one bucket holds every board: no copy
            probs = F.softmax(padded, dim=1)
        elif rows:
            width = max(counts[i] for i in rows)
            probs[rows, :width] = F.softmax(padded[rows, :width], dim=1)
    values = probs[board_of, col].tolist()
    a = 0
    for i, (moves, _) in enumerate(legal):
        if moves:
            out[i] = reshape_priors(dict(zip(moves, values[a:a + len(moves)])), prior_reshape)
            a += len(moves)
    return out


def collect_policy_value_batch(pending, prior_temp=1.0, prior_reshape=None):
    """[(priors, value)] per board of a PendingBatch, in its boards' order:
    wait for the forward, then policy_value_eval's prior math for all boards
    at once (_priors_batch: the same priors, bit for bit)."""
    policy, values = _host_outputs(pending)
    return list(zip(_priors_batch(pending.boards, policy, prior_temp, prior_reshape), values))


def _forward_policy_value_batch(model, boards, device):
    """One forward for all `boards` -> (policy (B, 8, 8, 73) on the CPU,
    [value float per board]). One device->host copy per head.

    Not bit-identical to B calls of _forward_policy_value: a batched forward
    rounds differently (module docstring). A policy-only model raises.
    """
    return _host_outputs(submit_policy_value_batch(model, boards, device))


def policy_value_eval_batch(model, boards, device, prior_temp=1.0,
                            prior_reshape=None):
    """[(priors, value)] per board, in `boards` order: one forward for the
    whole batch, then policy_value_eval's per-board math. The two halves,
    submit_policy_value_batch and collect_policy_value_batch, back to back."""
    return collect_policy_value_batch(submit_policy_value_batch(model, boards, device),
                                      prior_temp, prior_reshape)


def select_policy_move(model, board, device, temperature=0.0, generator=None):
    """Pick a move from the policy head.

    temperature == 0: argmax over legal-move logits (deterministic).
    temperature  > 0: sample from softmax(logits / temperature) over legal moves.
    """
    logits = legal_move_logits(model, board, device)
    if not logits:
        raise ValueError("No encodable legal moves in this position")

    moves = list(logits.keys())
    values = torch.tensor([logits[m] for m in moves])

    if temperature and temperature > 0:
        probs = F.softmax(values / temperature, dim=0)
        idx = torch.multinomial(probs, 1, generator=generator).item()
        return moves[idx]
    return moves[int(torch.argmax(values).item())]


def select_value_move(model, board, device):
    """Value-head-only engine: 1-ply greedy over ALL legal moves, no policy.

    A checkmating move is played at once (the first one in board.legal_moves
    order). Any other finished child (rules.outcome: stalemate, insufficient
    material, 75-move, fivefold, threefold) scores 0, a draw. The other
    children get one batched forward; the move whose child has the LOWEST
    value wins (the child's side to move is the opponent, the same sign as
    select_policy_topk_value_move). Ties -> first in board.legal_moves order.

    Raises ValueError for a policy-only model (unless every child is finished,
    when the net is never run) and when `board` has no legal moves.
    """
    moves, scores, children = [], [], []
    for move in board.legal_moves:
        board.push(move)
        outcome = rules.outcome(board)
        if outcome is None:
            children.append(board.copy(stack=False))  # the state needs no history
        board.pop()
        if outcome is not None and outcome.termination == chess.Termination.CHECKMATE:
            return move
        moves.append(move)
        scores.append(None if outcome is None else 0.0)  # finished, not mate: a draw
    if not moves:
        raise ValueError("No legal moves in this position")

    if children:
        _, values = _forward_policy_value_batch(model, children, device)
        net_values = iter(values)
        scores = [next(net_values) if s is None else s for s in scores]
    best = min(range(len(moves)), key=scores.__getitem__)  # min keeps the first tie
    return moves[best]


def select_policy_topk_value_move(model, board, device, top_k=10):
    """EXPERIMENTAL hybrid: shortlist the top_k policy moves, then pick the one
    that minimizes the opponent's value after the move (1-ply lookahead).

    WARNING: the value head was NOT trained as a stationary position evaluation
    (targets are gamma-discounted and grow with game progress), so this is a
    rough heuristic, not a real value search. Prefer select_policy_move for
    inspection. Kept because the self-play prototype used this scheme.

    Sign note: after pushing our move it is the opponent to move, so the value
    is the opponent's expected result -- minimizing it maximizes ours.
    """
    policy, value = _forward_policy_value(model, board, device)
    if value is None:
        raise ValueError(_NO_VALUE_HEAD)
    logits = _legal_logits_from_policy(board, policy)
    if not logits:
        raise ValueError("No encodable legal moves in this position")

    shortlist = sorted(logits, key=logits.get, reverse=True)[:top_k]

    best_move, best_value = None, float("inf")
    for move in shortlist:
        board.push(move)
        state = createStateObj(board).unsqueeze(0).to(device)
        with torch.no_grad():
            _, value = model(state)
        board.pop()
        v = value.item()
        if v < best_value:
            best_move, best_value = move, v
    return best_move
