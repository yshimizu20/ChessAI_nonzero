# ChessAI_nonzero
[![Tests](https://github.com/yshimizu20/ChessAI_nonzero/actions/workflows/tests.yml/badge.svg)](https://github.com/yshimizu20/ChessAI_nonzero/actions/workflows/tests.yml)

## Description
This is a chess AI that uses the AlphaGo algorithm. It is written in Python and uses PyTorch for the neural network. The neural network is first trained using supervised learning on a dataset of chess games. Then, the neural network is trained using reinforcement learning by playing against itself. The neural network is then used to play against a human player.

## Current Status

### Strength vs Stockfish, by search budget

The current best network (`gen_03`: supervised learning on Lichess Elite games, then 3 generations
of self-play expert iteration) played Stockfish 19 with `UCI_LimitStrength` at a range of
`UCI_Elo` levels. The Elo below is the Stockfish level at which our engine scores 50%.

> **Stockfish was used for testing only.** It is the opponent in these evaluation games and
> nothing else. It was not used in training in any capacity: no Stockfish moves, evaluations,
> or labels are in the training data, and Stockfish results never select which model trains
> next. The network learns only from human games (Lichess Elite) and from its own self-play.
> All Stockfish code is in [`bench/stockfish_elo/`](bench/stockfish_elo/), and no training code
> imports it. The test [`tests/test_stockfish_containment.py`](tests/test_stockfish_containment.py)
> enforces this in CI. It fails if any other file refers to Stockfish or to any UCI engine, or if
> the Elo harness gains a training operation.

| Search budget (MCTS simulations per move) | Games | Elo | 95% CI |
| ---: | ---: | ---: | :---: |
| 0 (raw policy, no search) | 1000 | 1421 | 1390 – 1451 |
| 100 | 1000 | 2037 | 1989 – 2084 |
| 200 | 1000 | 2100 | 2067 – 2134 |
| 800 | 1240 | 2473 | 2431 – 2515 |
| 1600 | 1000 | 2526 | 2500 – 2552 |
| 3200 | 1000 | 2586 | 2560 – 2612 |

**Model:** a ResNet with 4 residual blocks × 64 channels and policy + value heads:
**383,830 parameters** in total.

**Compute:** because of compute constraints, all training was done on a single MacBook Pro GPU
(Apple M4 Pro, PyTorch MPS backend).

How to read these numbers:
- The scale is Stockfish's `UCI_Elo`, which Stockfish documents as approximately CCRL Blitz Elo.
  It is an engine-rating scale, not a FIDE or chess.com rating.
- Each opening is 6 random plies, played twice with colours swapped. Our side plays with
  temperature 0 and no exploration noise. A game that reaches 300 plies counts as a draw.
- The Elo comes from a logistic fit with a free slope (the 50% point), because the score falls
  more slowly across Stockfish levels than the standard 400-point curve predicts.
- Reproduce: [`bench/stockfish_elo/sf_elo.py`](bench/stockfish_elo/sf_elo.py). Every game
  (moves, result, Stockfish level) is in `bench/stockfish_elo/results*/games.jsonl`, and the fits
  are in the `summary.json` next to each file.

## Similar Projects
- [Chess Engine using the AlphaZero algorithm](https://github.com/yshimizu20/ChessAI_alphazero)
