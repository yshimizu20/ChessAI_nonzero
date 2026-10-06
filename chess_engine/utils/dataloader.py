import torch
import os
import json

from chess_engine.utils import run_config
from chess_engine.utils.state import createData

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Safety cap on games consumed by a single refill. Reads normally stop as soon as
# the requested position count is met, so this only bounds the work done when
# positions are scarce (e.g. a long run of games dropped for unencodable moves).
MAX_GAMES_PER_READ = 200

# Consecutive refills that yield zero positions before we give up. Generous on
# purpose: a burst of dropped games (invalid result, unencodable move) legitimately
# returns nothing, so this only trips when every file is truly unreadable.
MAX_EMPTY_REFILLS = 1000


class DataLoader:
    def __init__(self, filename, training_mode=True, min_tc_seconds=None):
        self.filename = filename
        self.training_mode = training_mode
        # Base-clock floor in seconds; games below it are consumed but skipped.
        # None keeps every game.
        self.min_tc_seconds = min_tc_seconds
        self.fp = open(self.filename, "r")
        self.game_count = 0  # Track number of games processed from this file
        self.reached_eof = False  # Set by _create_data when the last read hit EOF

    def _create_data(self, step=200, min_positions=None):
        """Read games via createData, tracking game_count and wrapping at true EOF.

        Args mirror DataLoader.get_data: `step` caps games read, `min_positions`
        stops the read early once that many positions exist.
        """
        X, y, win, legal_masks, games_read, eof = createData(
            self.fp, step, training_mode=self.training_mode, return_stats=True,
            min_positions=min_positions, min_tc_seconds=self.min_tc_seconds,
        )

        # Exact count of games consumed from the file (includes games dropped for
        # invalid result / encoding errors, since they were still read).
        self.game_count += games_read

        # Wrap only on genuine EOF (read_game returned None), never on a short
        # position count: a burst of dropped games returns few positions mid-file
        # and must not be mistaken for end-of-file (which would skip the rest).
        self.reached_eof = eof
        if eof:
            self.fp.close()
            self.fp = open(self.filename, "r")
            self.game_count = 0  # Reset count when wrapping to start of file
            print("reached end of", self.filename)

        if self.training_mode:
            return X, y, win
        return X, y, win, legal_masks
    
    def get_position(self):
        """Return current file pointer position in bytes."""
        return self.fp.tell()
    
    def seek_to_position(self, position):
        """
        Seek to a specific byte position in the file.
        
        Args:
            position: Byte position to seek to
            
        Returns:
            True if seek successful, False otherwise
        """
        try:
            self.fp.seek(position)
            return True
        except (OSError, IOError) as e:
            print(f"Warning: failed to seek to position {position}: {e}")
            print("Starting from beginning of file instead.")
            self.fp.seek(0)
            return False

    def get_data(self, step=200, min_positions=None):
        """
        Read up to `step` games from this file.

        Args:
            step: Maximum number of games to read. Acts as a safety cap when
                  min_positions is given.
            min_positions: Stop as soon as at least this many positions exist. Games
                           are indivisible, so the result overshoots by up to the
                           last game's length. None reads up to `step` games (fewer
                           at end of file).

        Returns:
            X, y, win when training_mode is True
            X, y, win, legal_masks when training_mode is False
        """
        return self._create_data(step, min_positions=min_positions)


class DataLoaderCluster:
    def __init__(self, run_name, training_mode=True):
        # The run is a required argument, fixed for the cluster's lifetime. Every
        # path this cluster writes (cursor, training state, EOF marker) derives
        # from self.run_name, so a later change to CHESS_RUN cannot send its
        # writes to a different run than the one its loaders are reading for.
        # None is refused rather than read from CHESS_RUN: the entry point must
        # name the run. An unknown name raises rather than falling back.
        if run_name is None:
            raise ValueError("DataLoaderCluster needs an explicit run_name")
        self.run_name = run_config.resolve_run_name(run_name)
        # training_mode controls whether legal masks are generated
        # True = skip legal mask generation (faster)
        # False = generate legal masks for illegal move masking during training
        self.training_mode = training_mode
        # Every run reads the same corpus in the same order; a run differs only
        # in which games it keeps (run_config.RUNS) and which directory it writes.
        min_tc = run_config.min_tc_seconds(self.run_name)
        self.loaders = [
            DataLoader(
                f"data/training/lichess_elite_{yr}-{mo:02d}.pgn",
                training_mode=training_mode,
                min_tc_seconds=min_tc,
            )
            for yr in range(2020, 2026)
            for mo in range(1, 13)
            if f"lichess_elite_{yr}-{mo:02d}.pgn" in os.listdir("data/training")
        ]
        # Create checkpoint directory if it doesn't exist. Resolves to
        # runs/<run>/checkpoint; CHESS_CHECKPOINT_DIR overrides it so run.py can
        # redirect an --err-checkpoint resume at runs/<run>/error_checkpoint.
        checkpoint_dir = run_config.checkpoint_dir(self.run_name)
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.checkpoint_file = os.path.join(checkpoint_dir, "pgn_checkpoint.log")
        self.idx, self.training_checkpoint = self._load_checkpoint()

        # Position buffer (X, y, win, legal_masks). get_data returns a fixed number
        # of positions per call and keeps the remainder here for the next call, so
        # every batch has the same shape.
        self._buf = ([], [], [], [])
        self._empty_refills = 0

    def _load_checkpoint(self):
        """Load the PGN file index and training state from checkpoint file.
        Returns (idx, checkpoint_dict) tuple."""
        if not os.path.exists(self.checkpoint_file):
            print("No checkpoint found. Starting from first PGN file.")
            return 0, {}

        try:
            # Try to load as JSON (new format)
            try:
                with open(self.checkpoint_file, 'r') as f:
                    checkpoint = json.load(f)
                
                # Load separate .pth files for training state if they exist
                # Derive directory from self.checkpoint_file to respect CHESS_CHECKPOINT_DIR
                ckpt_dir = os.path.dirname(self.checkpoint_file)
                if os.path.exists(os.path.join(ckpt_dir, 'optimizer.pth')):
                    checkpoint['optimizer_state_dict'] = torch.load(os.path.join(ckpt_dir, 'optimizer.pth'), weights_only=False)
                if os.path.exists(os.path.join(ckpt_dir, 'scheduler.pth')):
                    checkpoint['scheduler_state_dict'] = torch.load(os.path.join(ckpt_dir, 'scheduler.pth'), weights_only=False)
                if os.path.exists(os.path.join(ckpt_dir, 'scaler.pth')):
                    checkpoint['scaler_state_dict'] = torch.load(os.path.join(ckpt_dir, 'scaler.pth'), weights_only=False)
                    
            except (json.JSONDecodeError, UnicodeDecodeError):
                # Fall back to torch.load for old binary format
                print("Loading checkpoint in old binary format (will convert to JSON on next save)...")
                checkpoint = torch.load(self.checkpoint_file, weights_only=False)
            
            # Extract PGN file position
            idx = checkpoint['pgn_idx']
            
            # Validate the index
            if not (0 <= idx < len(self.loaders)):
                print(f"Warning: checkpoint index {idx} out of bounds. Starting from 0.")
                return 0, {}
            
            # Restore file position and game count
            if 'pgn_position' in checkpoint:
                success = self.loaders[idx].seek_to_position(checkpoint['pgn_position'])
                if success:
                    print(f"Loaded checkpoint: resuming from PGN file index {idx}, position {checkpoint['pgn_position']}")
                else:
                    print(f"Loaded checkpoint: resuming from PGN file index {idx} (position restore failed, starting from beginning)")
            else:
                print(f"Loaded checkpoint: resuming from PGN file index {idx}")
            
            if 'game_count' in checkpoint:
                self.loaders[idx].game_count = checkpoint['game_count']
                print(f"Resuming from game ~{checkpoint['game_count']}")
            
            # Return both idx and full checkpoint (for training state)
            return idx, checkpoint

        except Exception as e:
            print(f"Warning: error loading checkpoint ({e}). Starting from 0.")
            return 0, {}

    def save_checkpoint(self, optimizer=None, scheduler=None, scaler=None, step=None):
        """Save the current PGN file index, position, game count, and training state to checkpoint file."""
        try:
            # Ensure checkpoint directory exists. Derived from checkpoint_file so a
            # CHESS_CHECKPOINT_DIR run writes its .pth files next to its own
            # pgn_checkpoint.log, the same directory _load_checkpoint reads them from.
            ckpt_dir = os.path.dirname(self.checkpoint_file) or "."
            os.makedirs(ckpt_dir, exist_ok=True)

            loader = self.loaders[self.idx]
            filename = loader.filename
            position = loader.get_position()
            game_count = loader.game_count
            
            # Build checkpoint metadata dictionary (JSON-serializable)
            checkpoint_metadata = {
                'pgn_idx': self.idx,
                'pgn_file': filename,
                'pgn_position': position,
                'game_count': game_count,
            }
            
            if step is not None:
                checkpoint_metadata['step'] = step
            
            if scheduler is not None:
                checkpoint_metadata['learning_rate'] = scheduler.get_last_lr()[0]
            
            # Save metadata as JSON (human-readable)
            with open(self.checkpoint_file, 'w') as f:
                json.dump(checkpoint_metadata, f, indent=2)
            
            # Save training state dictionaries as separate binary .pth files
            if optimizer is not None:
                torch.save(optimizer.state_dict(), os.path.join(ckpt_dir, 'optimizer.pth'))
            if scheduler is not None:
                torch.save(scheduler.state_dict(), os.path.join(ckpt_dir, 'scheduler.pth'))
            if scaler is not None:
                torch.save(scaler.state_dict(), os.path.join(ckpt_dir, 'scaler.pth'))
            
            print(f"Checkpoint saved: PGN file index {self.idx} ({filename}), position {position}, game ~{game_count}")
        except Exception as e:
            print(f"Warning: error saving checkpoint ({e})")

    def _refill(self, n_positions):
        """
        Top the position buffer up towards n_positions from the current PGN.

        Asks the loader for exactly the shortfall rather than a fixed number of
        games, so the buffer overshoots by at most one game instead of by a whole
        game-sized read. That keeps the carry-over small, which matters because
        buffered positions sit past the checkpointed byte offset and are skipped on
        resume.
        """
        loader = self.loaders[self.idx]
        shortfall = n_positions - len(self._buf[2])
        data = loader.get_data(MAX_GAMES_PER_READ, min_positions=shortfall)
        if self.training_mode:
            # Fast path: no legal masks
            X, y, win = data
            legal_masks = []
        else:
            # Slow path: generate legal masks for illegal move masking
            X, y, win, legal_masks = data

        for dst, src in zip(self._buf, (X, y, win, legal_masks)):
            dst.extend(src)

        if loader.reached_eof:
            # Record corpus progress here rather than in DataLoader: only the
            # cluster knows the wrapped file belongs to a training run. A bare
            # DataLoader (tests) or a TestLoader (validation) reaching EOF must
            # not append to the run's log.
            with open(run_config.log_path("log_training.txt", self.run_name), "a") as tfp:
                tfp.write(f"reached end of {loader.filename}\n")
            # File exhausted: advance to the next file for the next read.
            # (loader has already reopened its own file to the top.)
            self.idx = (self.idx + 1) % len(self.loaders)
            # Save checkpoint when switching to a new file
            self.save_checkpoint()

    def get_data(self, n_positions=200):
        """
        Return exactly n_positions positions, buffering the remainder.

        Note the unit: DataLoader.get_data counts *games*, this counts *positions*.

        Args:
            n_positions: Number of positions to return. Games are read until this
                         many accumulate; since a game is indivisible the last one
                         can overshoot, and that remainder stays buffered for the
                         next call.

        Returns:
            X, y, win when training_mode is True
            X, y, win, legal_masks when training_mode is False

        Raises:
            RuntimeError: if MAX_EMPTY_REFILLS consecutive reads yield no positions.

        Why a constant count: games vary in length, so reading a fixed number of
        games gave a batch whose shape changed almost every step. The MPS caching
        allocator cannot reuse a cached block for an unseen shape, so it kept
        reserving more (8.2 GB held to serve 370 MB of live tensors) until the
        process was OOM-killed.
        """
        while len(self._buf[2]) < n_positions:
            before = len(self._buf[2])
            self._refill(n_positions)
            if len(self._buf[2]) == before:
                self._empty_refills += 1
                if self._empty_refills >= MAX_EMPTY_REFILLS:
                    loader = self.loaders[self.idx]
                    # Name the filter when one is active: a run with a floor
                    # rejecting every game in a file looks identical from here to
                    # a corrupt corpus, and that ambiguity cost a debugging
                    # session once already (2023-02 carries no TimeControl
                    # header, so the 300s floor rejected all 267k of its games).
                    cause = (
                        f"every game was rejected by the >= {loader.min_tc_seconds}s "
                        f"time-control filter, or the PGN files are unreadable"
                        if loader.min_tc_seconds is not None
                        else "PGN files may be unreadable"
                    )
                    raise RuntimeError(
                        f"{MAX_EMPTY_REFILLS} consecutive reads produced no positions "
                        f"(currently {loader.filename}); {cause}."
                    )
            else:
                self._empty_refills = 0

        batch = tuple(lst[:n_positions] for lst in self._buf)
        for lst in self._buf:
            del lst[:n_positions]

        if self.training_mode:
            return batch[0], batch[1], batch[2]
        return batch


class TestLoader(DataLoader):
    def __init__(self, filename):
        # TestLoader always uses training_mode=False to generate legal masks for evaluation.
        # No time-control filter, deliberately: every run is scored on the same
        # held-out positions, so their loss and accuracy curves stay comparable.
        super().__init__(filename, training_mode=False)
        X, y, win, legal_masks = self.get_data(100)
        self.X = torch.stack(X, dim=0)
        self.y = torch.stack(y, dim=0)
        self.win = torch.stack(win).unsqueeze(1)
        self.legal_masks = torch.stack(legal_masks, dim=0)
        self.fp.close()
