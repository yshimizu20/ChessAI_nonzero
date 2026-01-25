import torch
import os

from chess_engine.utils.state import createData

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DataLoader:
    def __init__(self, filename, training_mode=True):
        self.filename = filename
        self.training_mode = training_mode
        self.fp = open(self.filename, "r")
        self.game_count = 0  # Track number of games processed from this file

    def _create_data(self, step=200):
        X, y, win, legal_masks = createData(self.fp, step, training_mode=self.training_mode)
        
        # Increment game_count - createData tries to process 'step' games
        # Even if some are skipped, this gives us a rough progress indicator
        if len(win) > 0:
            self.game_count += step
        
        if len(win) < step:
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
    def __init__(self):
        # DataLoaderCluster is always in training mode (no legal masks)
        self.loaders = [
            DataLoader(f"data/training/lichess_elite_{yr}-{mo:02d}.pgn", training_mode=True)
            for mo in range(1, 13)
            for yr in range(2020, 2024)
            if f"lichess_elite_{yr}-{mo:02d}.pgn"
            in os.listdir("data/training")
        ]
        self.checkpoint_file = "pgn_checkpoint.log"
        self.idx = self._load_checkpoint()

    def _load_checkpoint(self):
        """Load the PGN file index from checkpoint file, or return 0 if not found.
        Also restores file position and game count if available."""
        if not os.path.exists(self.checkpoint_file):
            print("No checkpoint found. Starting from first PGN file.")
            return 0
        
        try:
            with open(self.checkpoint_file, "r") as f:
                lines = f.readlines()
                
                # Parse checkpoint data
                idx = None
                position = None
                game_count = None
                
                for line in lines:
                    if line.startswith("index:"):
                        idx = int(line.split(":", 1)[1].strip())
                    elif line.startswith("position:"):
                        position = int(line.split(":", 1)[1].strip())
                    elif line.startswith("game_count:"):
                        game_count = int(line.split(":", 1)[1].strip())
                
                # Validate the index
                if idx is None:
                    print("Warning: checkpoint file malformed (no index). Starting from 0.")
                    return 0
                    
                if not (0 <= idx < len(self.loaders)):
                    print(f"Warning: checkpoint index {idx} out of bounds. Starting from 0.")
                    return 0
                
                # Restore file position if available
                if position is not None:
                    success = self.loaders[idx].seek_to_position(position)
                    if success:
                        print(f"Loaded checkpoint: resuming from PGN file index {idx}, position {position}")
                    else:
                        print(f"Loaded checkpoint: resuming from PGN file index {idx} (position restore failed, starting from beginning)")
                else:
                    print(f"Loaded checkpoint: resuming from PGN file index {idx} (no position saved, starting from beginning)")
                
                # Restore game count if available
                if game_count is not None:
                    self.loaders[idx].game_count = game_count
                    print(f"Resuming from game ~{game_count}")
                
                return idx
                
        except Exception as e:
            print(f"Warning: error loading checkpoint ({e}). Starting from 0.")
            return 0

    def save_checkpoint(self):
        """Save the current PGN file index, position, and game count to checkpoint file."""
        try:
            loader = self.loaders[self.idx]
            filename = loader.filename
            position = loader.get_position()
            game_count = loader.game_count
            
            with open(self.checkpoint_file, "w") as f:
                f.write(f"index: {self.idx}\n")
                f.write(f"file: {filename}\n")
                f.write(f"position: {position}\n")
                f.write(f"game_count: {game_count}\n")
            print(f"Checkpoint saved: PGN file index {self.idx} ({filename}), position {position}, game ~{game_count}")
        except Exception as e:
            print(f"Warning: error saving checkpoint ({e})")

    def get_data(self, step=200):
        X, y, win = self.loaders[self.idx].get_data(step)
        if len(win) < step:
            self.idx += 1
            if self.idx == len(self.loaders):
                self.idx = 0
            # Save checkpoint when switching to a new file
            self.save_checkpoint()
            new_X, new_y, new_win = self.loaders[self.idx].get_data(step - len(win))
            X.extend(new_X)
            y.extend(new_y)
            win.extend(new_win)

        return X, y, win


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
