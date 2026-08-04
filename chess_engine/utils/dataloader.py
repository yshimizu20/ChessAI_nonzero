import torch
import os
import json

from chess_engine.utils.state import createData

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DataLoader:
    def __init__(self, filename, training_mode=True):
        self.filename = filename
        self.training_mode = training_mode
        self.fp = open(self.filename, "r")
        self.game_count = 0  # Track number of games processed from this file
        self.reached_eof = False  # Set by _create_data when the last read hit EOF

    def _create_data(self, step=200):
        X, y, win, legal_masks, games_read, eof = createData(
            self.fp, step, training_mode=self.training_mode, return_stats=True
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
            with open("log_training.txt", "a") as tfp:
                tfp.write(f"reached end of {self.filename}\n")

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

    def get_data(self, step=200):
        return self._create_data(step)


class DataLoaderCluster:
    def __init__(self, training_mode=True):
        # training_mode controls whether legal masks are generated
        # True = skip legal mask generation (faster)
        # False = generate legal masks for illegal move masking during training
        self.training_mode = training_mode
        self.loaders = [
            DataLoader(f"data/training/lichess_elite_{yr}-{mo:02d}.pgn", training_mode=training_mode)
            for yr in range(2020, 2026)
            for mo in range(1, 13)
            if f"lichess_elite_{yr}-{mo:02d}.pgn" in os.listdir("data/training")
        ]
        # Create checkpoint directory if it doesn't exist
        # CHESS_CHECKPOINT_DIR env var allows run.py to redirect to error_checkpoint/
        checkpoint_dir = os.environ.get("CHESS_CHECKPOINT_DIR", "checkpoint")
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.checkpoint_file = os.path.join(checkpoint_dir, "pgn_checkpoint.log")
        self.idx, self.training_checkpoint = self._load_checkpoint()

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

    def get_data(self, step=200):
        if self.training_mode:
            # Fast path: no legal masks
            loader = self.loaders[self.idx]
            X, y, win = loader.get_data(step)
            if loader.reached_eof:
                # File exhausted: advance to the next file for the next read.
                # (loader has already reopened its own file to the top.)
                self.idx = (self.idx + 1) % len(self.loaders)
                # Save checkpoint when switching to a new file
                self.save_checkpoint()
                # Only top up when the tail read was empty (e.g. an empty file),
                # so the trainer never receives an empty batch.
                if len(win) == 0:
                    new_X, new_y, new_win = self.loaders[self.idx].get_data(step)
                    X.extend(new_X)
                    y.extend(new_y)
                    win.extend(new_win)
            return X, y, win
        else:
            # Slow path: generate legal masks for illegal move masking
            loader = self.loaders[self.idx]
            X, y, win, legal_masks = loader.get_data(step)
            if loader.reached_eof:
                self.idx = (self.idx + 1) % len(self.loaders)
                # Save checkpoint when switching to a new file
                self.save_checkpoint()
                if len(win) == 0:
                    new_X, new_y, new_win, new_legal_masks = self.loaders[self.idx].get_data(step)
                    X.extend(new_X)
                    y.extend(new_y)
                    win.extend(new_win)
                    legal_masks.extend(new_legal_masks)
            return X, y, win, legal_masks


class TestLoader(DataLoader):
    def __init__(self, filename):
        # TestLoader always uses training_mode=False to generate legal masks for evaluation
        super().__init__(filename, training_mode=False)
        X, y, win, legal_masks = self.get_data(100)
        self.X = torch.stack(X, dim=0)
        self.y = torch.stack(y, dim=0)
        self.win = torch.stack(win).unsqueeze(1)
        self.legal_masks = torch.stack(legal_masks, dim=0)
        self.fp.close()
