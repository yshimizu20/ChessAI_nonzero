"""C9 G1 (bundle row) of tasks/todo_overnight_speed.md §5: createStateBatch
equals torch.stack([createStateObj(b) for b in boards]) EXACTLY (torch.equal
and bytes) on 10,000 random-move positions (seeds 0-9, 1,000 each) plus the
hand-picked boards of tests/test_state_batch.py, encoded at once and in
chunks of 1, 7 and 64. The coverage (every castling combination with either
side to move, en passant with / without a legal capture, promotions,
Chess960, boards with / without a move stack) is asserted first.

Prints one JSON line; exit 0 pass, 1 mismatch or missing coverage.

Usage (checkout root, PYTHONPATH=.):
    python bench/batched_mcts/gate_state_batch.py
    python bench/batched_mcts/gate_state_batch.py --test   # a corrupted plane must raise
"""
import json
import sys

from chess_engine.utils.state import createStateBatch
from tests.test_state_batch import (assert_coverage, check_equal, coverage, hand_boards,
                                    random_positions)

SEEDS, PER_SEED = range(10), 1000


def main():
    boards = [b for seed in SEEDS for b in random_positions(PER_SEED, seed)]
    random_n = len(boards)
    boards += hand_boards()
    c = coverage(boards)
    row = {"gate": "C9_G1_state_batch", "positions": len(boards), "random": random_n,
           "hand": len(boards) - random_n, "chunks": [None, 1, 7, 64],
           "coverage": {"castle_combos": sum(bool(c[f"castle_{t}_{k}"])
                                             for t in "wb" for k in range(16)),
                        **{k: c[k] for k in ("black", "ep_capture_w", "ep_capture_b",
                                             "ep_no_capture_w", "ep_no_capture_b",
                                             "promotion_move", "promoted_piece",
                                             "cleaned_rights", "chess960", "with_stack",
                                             "no_stack")}}}
    try:
        assert_coverage(c, len(boards))
        check_equal(boards)
        row["identical"] = True
    except AssertionError as e:
        row["identical"], row["error"] = False, str(e)
    print(json.dumps(row), flush=True)
    return 0 if row["identical"] else 1


def self_test():
    boards = hand_boards() + random_positions(200, 0)
    check_equal(boards)
    for plane in (0, 11, 13, 20):
        def bad(chunk, plane=plane):
            x = createStateBatch(chunk)
            x[-1, plane, 3, 4] = 0.5  # not a value any plane holds
            return x
        try:
            check_equal(boards, bad)
        except AssertionError as e:
            assert f"planes [{plane}]" in str(e), str(e)
        else:
            raise AssertionError(f"a corrupted plane {plane} passed")
    print("gate_state_batch self-test: clean passes; a corrupted plane 0, 11, 13, 20 each raises")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    sys.exit(main())
