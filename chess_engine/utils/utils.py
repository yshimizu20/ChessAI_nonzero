import chess

def create_uci_labels():
    """
    Creates the labels for the universal chess interface into an array and returns them
    :return:
    """
    labels_array = []
    letters = ["a", "b", "c", "d", "e", "f", "g", "h"]
    numbers = ["1", "2", "3", "4", "5", "6", "7", "8"]
    promoted_to = ["q", "r", "b", "n"]

    for l1 in range(8):
        for n1 in range(8):
            destinations = (
                [(t, n1) for t in range(8)]
                + [(l1, t) for t in range(8)]
                + [(l1 + t, n1 + t) for t in range(-7, 8)]
                + [(l1 + t, n1 - t) for t in range(-7, 8)]
                + [
                    (l1 + a, n1 + b)
                    for (a, b) in [
                        (-2, -1),
                        (-1, -2),
                        (-2, 1),
                        (1, -2),
                        (2, -1),
                        (-1, 2),
                        (2, 1),
                        (1, 2),
                    ]
                ]
            )
            for (l2, n2) in destinations:
                if (l1, n1) != (l2, n2) and l2 in range(8) and n2 in range(8):
                    move = letters[l1] + numbers[n1] + letters[l2] + numbers[n2]
                    labels_array.append(move)
    for l1 in range(8):
        l = letters[l1]
        for p in promoted_to:
            labels_array.append(l + "2" + l + "1" + p)
            labels_array.append(l + "7" + l + "8" + p)
            if l1 > 0:
                l_l = letters[l1 - 1]
                labels_array.append(l + "2" + l_l + "1" + p)
                labels_array.append(l + "7" + l_l + "8" + p)
            if l1 < 7:
                l_r = letters[l1 + 1]
                labels_array.append(l + "2" + l_r + "1" + p)
                labels_array.append(l + "7" + l_r + "8" + p)
    return labels_array


uci_table = create_uci_labels()
uci_dict = {label: i for i, label in enumerate(uci_table)}


# ============================================================================
# 73-Plane Move Encoding (AlphaZero Format)
# ============================================================================


def get_73_plane_move_encoding(move):
    """
    Convert a chess.Move to (from_square, plane_index) format using AlphaZero's 73-plane encoding.

    The 73 planes encode all possible move types:
    - Planes 0-55: Queen-style moves (8 directions × 7 distances)
      - Planes 0-6: North (N, NN, NNN, ..., NNNNNNN)
      - Planes 7-13: NorthEast
      - Planes 14-20: East
      - Planes 21-27: SouthEast
      - Planes 28-34: South
      - Planes 35-41: SouthWest
      - Planes 42-48: West
      - Planes 49-55: NorthWest
    - Planes 56-63: Knight moves (8 L-shaped jumps in clockwise order)
      - 56: NNE (2 up, 1 right)
      - 57: ENE (1 up, 2 right)
      - 58: ESE (1 down, 2 right)
      - 59: SSE (2 down, 1 right)
      - 60: SSW (2 down, 1 left)
      - 61: WSW (1 down, 2 left)
      - 62: WNW (1 up, 2 left)
      - 63: NNW (2 up, 1 left)
    - Planes 64-72: Underpromotions (3 directions × 3 pieces = 9)
      - 64-66: Forward (N, B, R)
      - 67-69: Capture-right (N, B, R)
      - 70-72: Capture-left (N, B, R)

    Note: Queen promotions are encoded as regular North moves (planes 0-6).

    Args:
        move: chess.Move object (must be in canonical form if from Black's perspective)

    Returns:
        Tuple of (from_square, plane_index):
        - from_square: 0-63 (square index: rank * 8 + file)
        - plane_index: 0-72 (which of the 73 move types)

    Raises:
        ValueError: If the move cannot be encoded (shouldn't happen for legal moves)
    """
    from_square = move.from_square
    to_square = move.to_square

    # Calculate rank and file differences
    from_rank, from_file = from_square // 8, from_square % 8
    to_rank, to_file = to_square // 8, to_square % 8

    rank_diff = to_rank - from_rank
    file_diff = to_file - from_file

    # Handle underpromotions (planes 64-72)
    if move.promotion and move.promotion != chess.QUEEN:
        # Map promotion piece to index: N=0, B=1, R=2
        promotion_map = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
        piece_idx = promotion_map[move.promotion]

        if file_diff == 0:  # Forward promotion
            plane_index = 64 + piece_idx
        elif file_diff == 1:  # Capture right
            plane_index = 67 + piece_idx
        elif file_diff == -1:  # Capture left
            plane_index = 70 + piece_idx
        else:
            raise ValueError(f"Invalid underpromotion move: {move}")

        return from_square, plane_index

    # Handle knight moves (planes 56-63)
    if abs(rank_diff) + abs(file_diff) == 3 and rank_diff != 0 and file_diff != 0:
        # Map knight moves to plane indices (clockwise from NNE)
        knight_moves = [
            (2, 1),   # NNE - plane 56
            (1, 2),   # ENE - plane 57
            (-1, 2),  # ESE - plane 58
            (-2, 1),  # SSE - plane 59
            (-2, -1), # SSW - plane 60
            (-1, -2), # WSW - plane 61
            (1, -2),  # WNW - plane 62
            (2, -1),  # NNW - plane 63
        ]
        try:
            knight_idx = knight_moves.index((rank_diff, file_diff))
            return from_square, 56 + knight_idx
        except ValueError:
            raise ValueError(f"Invalid knight move: {move}")

    # Handle queen-style moves (planes 0-55)
    # Determine direction (8 compass directions)
    if rank_diff == 0 and file_diff == 0:
        raise ValueError(f"Move has no displacement: {move}")

    # Normalize to direction and distance
    max_distance = max(abs(rank_diff), abs(file_diff))
    if max_distance == 0:
        raise ValueError(f"Invalid move distance: {move}")

    # Determine if move is a valid queen-style move (straight or diagonal)
    if rank_diff == 0:  # Horizontal
        direction_rank, direction_file = 0, file_diff // abs(file_diff)
        distance = abs(file_diff)
    elif file_diff == 0:  # Vertical
        direction_rank, direction_file = rank_diff // abs(rank_diff), 0
        distance = abs(rank_diff)
    elif abs(rank_diff) == abs(file_diff):  # Diagonal
        direction_rank = rank_diff // abs(rank_diff)
        direction_file = file_diff // abs(file_diff)
        distance = abs(rank_diff)
    else:
        raise ValueError(f"Move is not a valid queen-style move: {move}")

    # Map direction to base plane (0-7 for the 8 directions, each with 7 distances)
    direction_map = {
        (1, 0): 0,   # North
        (1, 1): 1,   # NorthEast
        (0, 1): 2,   # East
        (-1, 1): 3,  # SouthEast
        (-1, 0): 4,  # South
        (-1, -1): 5, # SouthWest
        (0, -1): 6,  # West
        (1, -1): 7,  # NorthWest
    }

    if (direction_rank, direction_file) not in direction_map:
        raise ValueError(f"Invalid direction for move: {move}")

    direction_idx = direction_map[(direction_rank, direction_file)]

    # Distance should be 1-7
    if distance < 1 or distance > 7:
        raise ValueError(f"Invalid distance {distance} for move: {move}")

    plane_index = direction_idx * 7 + (distance - 1)

    return from_square, plane_index


def decode_73_plane_move(from_square, plane_index):
    """
    Convert (from_square, plane_index) back to a chess.Move object.

    Args:
        from_square: 0-63 (square index)
        plane_index: 0-72 (which of the 73 move types)

    Returns:
        chess.Move object

    Raises:
        ValueError: If indices are out of range
    """
    if not (0 <= from_square <= 63):
        raise ValueError(f"Invalid from_square: {from_square}")
    if not (0 <= plane_index <= 72):
        raise ValueError(f"Invalid plane_index: {plane_index}")

    from_rank, from_file = from_square // 8, from_square % 8

    # Handle underpromotions (planes 64-72)
    if plane_index >= 64:
        promotion_pieces = [chess.KNIGHT, chess.BISHOP, chess.ROOK]

        if 64 <= plane_index <= 66:  # Forward promotion
            piece_idx = plane_index - 64
            to_rank = from_rank + 1  # Assumes White's perspective (canonicalized)
            to_file = from_file
            promotion = promotion_pieces[piece_idx]
        elif 67 <= plane_index <= 69:  # Capture right
            piece_idx = plane_index - 67
            to_rank = from_rank + 1
            to_file = from_file + 1
            promotion = promotion_pieces[piece_idx]
        elif 70 <= plane_index <= 72:  # Capture left
            piece_idx = plane_index - 70
            to_rank = from_rank + 1
            to_file = from_file - 1
            promotion = promotion_pieces[piece_idx]
        else:
            raise ValueError(f"Invalid underpromotion plane: {plane_index}")

        if not (0 <= to_rank <= 7 and 0 <= to_file <= 7):
            raise ValueError(f"Underpromotion results in off-board square")

        to_square = to_rank * 8 + to_file
        return chess.Move(from_square, to_square, promotion=promotion)

    # Handle knight moves (planes 56-63)
    if 56 <= plane_index <= 63:
        knight_moves = [
            (2, 1),   # NNE
            (1, 2),   # ENE
            (-1, 2),  # ESE
            (-2, 1),  # SSE
            (-2, -1), # SSW
            (-1, -2), # WSW
            (1, -2),  # WNW
            (2, -1),  # NNW
        ]
        rank_diff, file_diff = knight_moves[plane_index - 56]
        to_rank = from_rank + rank_diff
        to_file = from_file + file_diff

        if not (0 <= to_rank <= 7 and 0 <= to_file <= 7):
            raise ValueError(f"Knight move results in off-board square")

        to_square = to_rank * 8 + to_file
        return chess.Move(from_square, to_square)

    # Handle queen-style moves (planes 0-55)
    direction_idx = plane_index // 7
    distance = (plane_index % 7) + 1

    directions = [
        (1, 0),   # North
        (1, 1),   # NorthEast
        (0, 1),   # East
        (-1, 1),  # SouthEast
        (-1, 0),  # South
        (-1, -1), # SouthWest
        (0, -1),  # West
        (1, -1),  # NorthWest
    ]

    if direction_idx >= len(directions):
        raise ValueError(f"Invalid direction index: {direction_idx}")

    rank_step, file_step = directions[direction_idx]
    to_rank = from_rank + rank_step * distance
    to_file = from_file + file_step * distance

    if not (0 <= to_rank <= 7 and 0 <= to_file <= 7):
        raise ValueError(f"Queen-style move results in off-board square")

    to_square = to_rank * 8 + to_file

    # Check if this is a queen promotion (pawn reaching 8th rank without underpromotion)
    # In canonical form, this means moving to rank 7 from rank 6
    if from_rank == 6 and to_rank == 7 and rank_step == 1:
        # This is a queen promotion
        return chess.Move(from_square, to_square, promotion=chess.QUEEN)

    return chess.Move(from_square, to_square)


# ============================================================================
# Precomputed lookup table for fast move encoding
# ============================================================================

# Maps (from_square, to_square, promotion) -> (from_square, plane_index)
# Built once at module import time to eliminate repeated encoding computation
_MOVE_ENCODING_TABLE = {}

def _build_move_encoding_table():
    """
    Precompute the 73-plane encoding for all valid chess moves.

    This generates ~4,096 entries for (from_sq, to_sq) pairs, plus entries
    for underpromotions. Lookup is O(1) vs O(log n) branching in the original
    get_73_plane_move_encoding() function.

    Called automatically at module import time.
    """

    for from_sq in range(64):
        for to_sq in range(64):
            if from_sq == to_sq:
                continue

            # Regular moves (no promotion)
            move = chess.Move(from_sq, to_sq)
            try:
                encoding = get_73_plane_move_encoding(move)
                _MOVE_ENCODING_TABLE[(from_sq, to_sq, None)] = encoding
            except ValueError:
                # Invalid move geometry (not on the 73-plane encoding space)
                pass

            # Promotion moves
            for promo in [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]:
                move = chess.Move(from_sq, to_sq, promotion=promo)
                try:
                    encoding = get_73_plane_move_encoding(move)
                    _MOVE_ENCODING_TABLE[(from_sq, to_sq, promo)] = encoding
                except ValueError:
                    pass

# Build the table at module import time
_build_move_encoding_table()
