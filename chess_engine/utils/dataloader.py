import torch
import os

from chess_engine.utils.state import createData

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DataLoader:
    def __init__(self, filename):
        self.filename = filename
        self.fp = open(self.filename, "r")

    def _create_data(self, step=200):
        X, y, win, legal_masks = createData(self.fp, step)
        if len(win) < step:
            self.fp.close()
            self.fp = open(self.filename, "r")
            print("reached end of", self.filename)
            with open("log_training.txt", "a") as tfp:
                tfp.write(f"reached end of {self.filename}\n")

        return X, y, win, legal_masks

    def get_data(self, step=200):
        return self._create_data(step)


class DataLoaderCluster:
    def __init__(self):
        self.loaders = [
            DataLoader(f"chess_engine/datasets/train/lichess_elite_{yr}-{mo:02d}.pgn")
            for mo in range(1, 13)
            for yr in range(2020, 2024)
            if f"lichess_elite_{yr}-{mo:02d}.pgn"
            in os.listdir("chess_engine/datasets/train")
        ]
        self.idx = 0

    def get_data(self, step=200):
        X, y, win, legal_masks = self.loaders[self.idx].get_data(step)
        if len(win) < step:
            self.idx += 1
            if self.idx == len(self.loaders):
                self.idx = 0
            new_X, new_y, new_win, new_legal_masks = self.loaders[self.idx].get_data(step - len(win))
            X.extend(new_X)
            y.extend(new_y)
            win.extend(new_win)
            legal_masks.extend(new_legal_masks)

        return X, y, win, legal_masks


class TestLoader(DataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        X, y, win, legal_masks = self.get_data(10)
        self.X = torch.stack(X, dim=0)
        self.y = torch.stack(y, dim=0)
        self.win = torch.stack(win).unsqueeze(1)
        self.legal_masks = torch.stack(legal_masks, dim=0)
        self.fp.close()
