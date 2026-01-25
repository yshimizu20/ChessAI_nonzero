import chess
import chess.pgn
import torch

from chess_engine.utils.utils import uci_dict, uci_table


# Number of input channels for the state representation
# This should match the model's input channels
STATE_CHANNELS = 18


def createStateObj(board):
    """
    Convert board state into an 18 x 8 x 8 tensor.
    
    Simplified state representation (18 planes):
    - Planes 0-5: White pieces (pawn, knight, bishop, rook, queen, king)
    - Planes 6-11: Black pieces (pawn, knight, bishop, rook, queen, king)
    - Plane 12: White can castle queenside
    - Plane 13: White can castle kingside
    - Plane 14: Black can castle queenside
    - Plane 15: Black can castle kingside
    - Plane 16: Side to move (1 = white, 0 = black)
    - Plane 17: En passant square
    
    Note: Attack/mobility planes and net piece value were removed to simplify
    the representation and let the convolutional network learn these patterns
    from piece positions directly.
    """
    state = torch.zeros((STATE_CHANNELS, 8, 8), dtype=torch.float32)

    piece_map = board.piece_map()
    piece_types = [
        piece.piece_type - 1 if piece.color == chess.WHITE else piece.piece_type + 5
        for piece in board.piece_map().values()
    ]
    squares = [square for square in piece_map.keys()]
    state[
        piece_types,
        [square // 8 for square in squares],
        [square % 8 for square in squares],
    ] = 1.0

    # Castling rights and side to move
    state[12, :, :] = float(board.has_queenside_castling_rights(chess.WHITE))
    state[13, :, :] = float(board.has_kingside_castling_rights(chess.WHITE))
    state[14, :, :] = float(board.has_queenside_castling_rights(chess.BLACK))
    state[15, :, :] = float(board.has_kingside_castling_rights(chess.BLACK))
    state[16, :, :] = float(board.turn)

    # En passant square
    if board.ep_square is not None:
        state[17, board.ep_square // 8, board.ep_square % 8] = 1.0

    return state


tag = {"1/2-1/2": 0.0, "1-0": 1.0, "0-1": -1.0}


def create_legal_mask(board):
    """
    Create a boolean mask indicating which moves are legal for the given position.
    
    Args:
        board: A chess.Board object representing the current position
        
    Returns:
        A tensor of shape (1968,) with True for legal moves, False otherwise
    """
    mask = torch.zeros(1968, dtype=torch.bool)
    for move in board.legal_moves:
        move_str = str(move)
        if move_str in uci_dict:
            mask[uci_dict[move_str]] = True
    return mask


def createData(fp, n_data=200, gamma=0.99):
    """
    Create training data from PGN games.
    
    Args:
        fp: File pointer to the PGN file
        n_data: Number of games to process
        gamma: Discount factor for value targets (0.99-0.999 recommended).
               Positions closer to the game's end get higher weight.
               
    Returns:
        X: List of state tensors (18 x 8 x 8)
        y: List of one-hot encoded target moves (1968,)
        win: List of value targets
        legal_masks: List of boolean masks indicating legal moves (1968,)
    """
    X, y, win, legal_masks = [], [], [], []

    for i in range(n_data):
        game = chess.pgn.read_game(fp)
        if game is None:
            if len(X) == 0:
                return [], [], [], []
            return X, y, win, legal_masks

        try:
            w = tag[game.headers["Result"]]
        except KeyError:
            continue

        board = game.board()

        lst = list(game.mainline_moves())
        len_lst = len(lst)
        for idx, move in enumerate(lst[:-1]):
            # Create legal move mask BEFORE pushing the move
            legal_mask = create_legal_mask(board)
            
            X.append(createStateObj(board))
            board.push(move)
            y_ele = torch.zeros(1968, dtype=torch.float32)
            try:
                y_ele[uci_dict[str(move)]] = 1.0
            except KeyError:
                X.pop()
                break
            y.append(y_ele)
            legal_masks.append(legal_mask)
            
            # Gamma-based discounting: positions closer to end get higher weight
            # plies_to_end counts how many moves remain after this position
            plies_to_end = len_lst - 1 - idx
            value_target = w * (gamma ** plies_to_end)
            win.append(torch.tensor(value_target, dtype=torch.float32))

    return X, y, win, legal_masks
