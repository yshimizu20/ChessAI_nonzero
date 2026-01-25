"""
Tests for board canonicalization logic.

These tests verify that the canonical representation correctly handles
color symmetry and move encoding for both White and Black positions.
"""

import chess
import torch
import pytest

from chess_engine.utils.state import (
    rot,
    canonicalize_move,
    createStateObj,
    create_legal_mask,
    STATE_CHANNELS,
)
from chess_engine.utils.utils import uci_dict


class TestRotationHelper:
    """Test the 180-degree rotation helper function."""

    def test_rotation_identity(self):
        """Verify that rot(rot(sq)) == sq for all squares."""
        for sq in range(64):
            assert rot(rot(sq)) == sq, f"Rotation identity failed for square {sq}"

    def test_rotation_corners(self):
        """Verify corner square rotations."""
        assert rot(0) == 63  # a1 -> h8
        assert rot(7) == 56  # h1 -> a8
        assert rot(56) == 7  # a8 -> h1
        assert rot(63) == 0  # h8 -> a1

    def test_rotation_center(self):
        """Verify center square rotations."""
        # d4 (square 27) and e5 (square 36) are symmetric
        assert rot(27) == 36
        assert rot(36) == 27


class TestMoveCanonalization:
    """Test move canonicalization for Black positions."""

    def test_no_rotation_for_white(self):
        """White moves should not be rotated."""
        move = chess.Move.from_uci("e2e4")
        canonical = canonicalize_move(move, rotate=False)
        assert canonical == move

    def test_rotation_for_black(self):
        """Black moves should be rotated 180 degrees."""
        # e7e5 for Black should become e2e4 in canonical coordinates
        move = chess.Move.from_uci("e7e5")
        canonical = canonicalize_move(move, rotate=True)
        # e7 is square 52, e5 is square 36
        # rot(52) = 11 (e2), rot(36) = 27 (e4)
        expected = chess.Move(from_square=11, to_square=27)
        assert canonical == expected

    def test_promotion_preserved(self):
        """Promotion piece should be preserved during rotation."""
        # Test pawn promotion
        move = chess.Move.from_uci("e7e8q")  # Black pawn promotes
        canonical = canonicalize_move(move, rotate=True)
        assert canonical.promotion == chess.QUEEN


class TestSymmetricPositions:
    """Test that symmetric White/Black positions produce identical tensors."""

    def test_starting_position_symmetry(self):
        """Test that a single king in mirrored positions produces same tensor."""
        # White king at e2, White to move
        board_white = chess.Board("8/8/8/8/8/8/4K3/8 w - - 0 1")
        state_white = createStateObj(board_white)
        
        # Black king at e7 (180-degree rotation of e2), Black to move
        # e2 is square 12, e7 is square 52, and rot(52) = 11 which is... wait
        # Actually e2 is rank 1 (0-indexed), file 4, so square 8+4 = 12
        # e7 is rank 6, file 4, so square 48+4 = 52
        # rot(52) = 63-52 = 11, which is rank 1, file 3 = d2
        # We need: rot(12) = 63-12 = 51 which is rank 6, file 3 = d7
        # So if White king is on e2 (sq 12), the mirror for Black should be on d7 (sq 51)
        # Actually, let's use a simpler test - king on e1 for white, e8 for black
        
        # Simplest test: White king on e1 (sq 4)
        board_white = chess.Board("8/8/8/8/8/8/8/4K3 w - - 0 1")
        state_white = createStateObj(board_white)
        
        # Black king on e8 (sq 60), which when rotated is rot(60) = 3 = d1
        # We want the BLACK king to appear at e1 in canonical coords
        # e1 = sq 4, so rot(4) = 59 = d8
        # So Black king should be on d8 for it to appear at e1 canonically
        board_black = chess.Board("3k4/8/8/8/8/8/8/8 b - - 0 1")
        state_black = createStateObj(board_black)
        
        # Check that side-to-move kings are in the same position
        assert torch.equal(state_white[5], state_black[5]), \
            "Mirrored kings should be in same canonical position"

    def test_mirror_position_produces_same_canonical_tensor(self):
        """Test that mirrored positions produce identical canonical tensors."""
        # Create a position with White to move
        # White king on e2 (sq 12), White rook on a1 (sq 0)
        board_white = chess.Board("8/8/8/8/8/8/4K3/R7 w - - 0 1")
        state_white = createStateObj(board_white)
        
        # Create the 180-degree rotated position with Black to move
        # e2 (sq 12) rotates to sq 51 (d7)
        # a1 (sq 0) rotates to sq 63 (h8)
        # So Black king on d7, Black rook on h8
        board_black = chess.Board("7r/3k4/8/8/8/8/8/8 b - - 0 1")
        state_black = createStateObj(board_black)
        
        # The canonical representations should be identical
        assert torch.equal(state_white, state_black), \
            "Mirrored positions should produce identical canonical tensors"

    def test_pawn_structure_symmetry(self):
        """Test that symmetric pawn structures produce identical tensors."""
        # White pawns on e4 (sq 28), d4 (sq 27), White king on e1 (sq 4)
        board_white = chess.Board("8/8/8/8/3PP3/8/8/4K3 w - - 0 1")
        state_white = createStateObj(board_white)
        
        # Rotated positions:
        # e4 (sq 28) -> rot(28) = 35 (d5)
        # d4 (sq 27) -> rot(27) = 36 (e5)
        # e1 (sq 4) -> rot(4) = 59 (d8)
        # So Black pawns on d5, e5, Black king on d8
        board_black = chess.Board("3k4/8/8/3pp3/8/8/8/8 b - - 0 1")
        state_black = createStateObj(board_black)
        
        # The canonical representations should be identical
        assert torch.equal(state_white, state_black), \
            "Symmetric pawn structures should produce identical canonical tensors"


class TestLegalMask:
    """Test that legal move masks work correctly with canonicalization."""

    def test_move_in_mask_white(self):
        """Verify that a legal White move is in the mask."""
        board = chess.Board()  # Starting position, White to move
        mask = create_legal_mask(board)
        
        # e2e4 should be legal
        move_str = "e2e4"
        if move_str in uci_dict:
            idx = uci_dict[move_str]
            assert mask[idx], f"Legal move {move_str} should be in mask"

    def test_move_in_mask_black(self):
        """Verify that a legal Black move is canonicalized and in the mask."""
        board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        mask = create_legal_mask(board)
        
        # e7e5 is legal for Black
        # After canonicalization, this becomes e2e4 in the mask
        canonical_move_str = "e2e4"  # e7->e5 rotated is e2->e4
        if canonical_move_str in uci_dict:
            idx = uci_dict[canonical_move_str]
            assert mask[idx], f"Canonical move {canonical_move_str} should be in mask"

    def test_all_legal_moves_in_mask(self):
        """Verify that all legal moves are present in the mask."""
        board = chess.Board()
        mask = create_legal_mask(board)
        rotate = board.turn == chess.BLACK
        
        for move in board.legal_moves:
            canonical = canonicalize_move(move, rotate)
            move_str = str(canonical)
            if move_str in uci_dict:
                idx = uci_dict[move_str]
                assert mask[idx], f"Legal move {move_str} should be in mask"

    def test_illegal_moves_not_in_mask(self):
        """Verify that illegal moves are not in the mask."""
        board = chess.Board()
        mask = create_legal_mask(board)
        
        # e2e5 is not legal from starting position (pawn can't move 3 squares)
        illegal_move_str = "e2e5"
        if illegal_move_str in uci_dict:
            idx = uci_dict[illegal_move_str]
            assert not mask[idx], f"Illegal move {illegal_move_str} should not be in mask"


class TestStateChannels:
    """Test that the state representation has the correct number of channels."""

    def test_state_channels_count(self):
        """Verify STATE_CHANNELS is 17."""
        assert STATE_CHANNELS == 17

    def test_state_tensor_shape(self):
        """Verify that createStateObj produces correct shape."""
        board = chess.Board()
        state = createStateObj(board)
        assert state.shape == (17, 8, 8), f"Expected shape (17, 8, 8), got {state.shape}"

    def test_no_turn_plane(self):
        """Verify that the turn plane has been removed."""
        board_white = chess.Board()
        state_white = createStateObj(board_white)
        
        board_black = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        state_black = createStateObj(board_black)
        
        # Both should have 17 channels (no turn plane)
        assert state_white.shape[0] == 17
        assert state_black.shape[0] == 17


class TestCastlingRights:
    """Test castling rights encoding in canonical representation."""

    def test_white_castling_rights(self):
        """Test White's castling rights are encoded as side-to-move."""
        board = chess.Board()  # White to move with castling rights
        state = createStateObj(board)
        
        # Planes 12-13 are side-to-move castling rights
        assert state[12, 0, 0] == 1.0, "White queenside castling should be set"
        assert state[13, 0, 0] == 1.0, "White kingside castling should be set"

    def test_black_castling_rights(self):
        """Test Black's castling rights are encoded as side-to-move."""
        board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        state = createStateObj(board)
        
        # Planes 12-13 are side-to-move castling rights (Black in this case)
        assert state[12, 0, 0] == 1.0, "Black queenside castling should be set"
        assert state[13, 0, 0] == 1.0, "Black kingside castling should be set"

    def test_no_castling_rights(self):
        """Test position with no castling rights."""
        board = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
        state = createStateObj(board)
        
        # All castling planes should be 0
        assert state[12, 0, 0] == 0.0
        assert state[13, 0, 0] == 0.0
        assert state[14, 0, 0] == 0.0
        assert state[15, 0, 0] == 0.0


class TestEnPassant:
    """Test en passant encoding in canonical representation."""

    def test_en_passant_white(self):
        """Test en passant square encoding for White."""
        # Position after 1. e4 d5 2. e5 with e.p. square on d6
        board = chess.Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2")
        state = createStateObj(board)
        
        # En passant square d6 is square 43
        # Should be set in plane 16
        assert state[16, 43 // 8, 43 % 8] == 1.0, "En passant square should be set"

    def test_en_passant_black(self):
        """Test en passant square encoding for Black (canonicalized)."""
        # Position with Black to move and e.p. square
        board = chess.Board("rnbqkbnr/pppp1ppp/8/8/4Pp2/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 2")
        state = createStateObj(board)
        
        # En passant square e3 (square 20) should be rotated
        # rot(20) = 43
        assert state[16, 43 // 8, 43 % 8] == 1.0, \
            "En passant square should be set in canonical coordinates"

    def test_no_en_passant(self):
        """Test position with no en passant square."""
        board = chess.Board()
        state = createStateObj(board)
        
        # Plane 16 should be all zeros
        assert state[16].sum() == 0.0, "No en passant square should be set"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
