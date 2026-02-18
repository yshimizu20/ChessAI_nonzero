"""
Script 1: Extract games 189121-189150 from lichess_elite_2020-09.pgn to debug.pgn.

These are the games that were being processed at training step 32357 when the NaN
loss crash occurred. Run this script first, then open debug.pgn in a PGN viewer,
then run debug_nan_loss.py to isolate which loss (policy or value) goes NaN.

Usage:
    python debug_find_game.py
"""

import chess.pgn

PGN_FILE = "data/training/lichess_elite_2020-09.pgn"
OUTPUT_FILE = "debug.pgn"
TARGET_START = 189121
TARGET_END = 189150

print(f"Scanning {PGN_FILE} for games {TARGET_START}-{TARGET_END}...")
print("This may take 1-2 minutes (scanning ~189K games)...")

games_written = 0

with open(PGN_FILE) as fp, open(OUTPUT_FILE, "w") as out:
    game_num = 0
    while True:
        game = chess.pgn.read_game(fp)
        if game is None:
            break
        game_num += 1

        if game_num % 10000 == 0:
            print(f"  scanned {game_num} games...")

        if TARGET_START <= game_num <= TARGET_END:
            print(game, file=out, end="\n\n")
            games_written += 1
            moves = list(game.mainline_moves())
            print(f"  game {game_num}: {game.headers.get('White', '?')} vs {game.headers.get('Black', '?')}, "
                  f"result={game.headers.get('Result', '?')}, moves={len(moves)}")

        if game_num >= TARGET_END:
            break

print(f"\nDone. Wrote {games_written} games to {OUTPUT_FILE}")
print(f"Next: inspect debug.pgn, then run: python debug_nan_loss.py")
