# Chess AI Test Suite

This directory contains comprehensive unit tests for the Chess AI model's critical calculations.

## Test Files

- `test_gamma_discounting.py` - Tests for gamma-based value discounting
- `test_value_targets.py` - Tests for value target calculations with side-to-move perspective  
- `conftest.py` - Shared fixtures and utilities
- `test_games.pgn` - Real game fixtures for testing (2 games from Lichess Elite)
- `README.md` - This file

## Test Coverage

### Gamma Discounting Tests (`test_gamma_discounting.py`)

Tests for the gamma-based value target discounting mechanism using **real Lichess Elite games**:

- **Plies-to-end calculation**: Verifies correct distance calculation from game end
- **Gamma decay**: Tests exponential decay with different gamma values (0.99, 0.95, 0.9)
- **Weight distribution**: Confirms positions closer to game end have higher weight
- **Edge cases**: Tests first position, last position, and gamma=1.0 (no decay)
- **Monotonic decay**: Verifies weights increase monotonically toward game end
- **Specific calculations**: Validates exact gamma^plies calculations

### Value Target Tests (`test_value_targets.py`)

Tests for value target calculations with side-to-move perspective using **real games**:

- **Side-to-move adjustments**: Tests proper sign flipping based on whose turn it is
- **Game result encoding**: Verifies white win=1.0, black win=-1.0, draw=0.0
- **Sign consistency**: Checks consecutive positions have opposite signs
- **Complete game sequences**: End-to-end tests with actual Lichess games
- **Magnitude progression**: Confirms value magnitude increases toward game end

### Test Data

All tests use **real games from Lichess Elite** stored in `tests/test_games.pgn`:
- Game 1: IM globito vs alphafischer2019 (1-0) - 53 move Sicilian Defense
- Game 2: Lefjonjuv vs lamomia (1-0) - 56 move English Opening

These are actual high-level games (2300+ ELO) ensuring tests reflect real-world scenarios.

## Running the Tests

### Prerequisites

Make sure you have the `chess` conda environment activated and pytest installed:

```bash
conda activate chess
# pytest should already be installed, but if not:
# conda install pytest
```

### Run All Tests

```bash
# From the project root
python -m pytest tests/ -v
```

### Run Specific Test File

```bash
python -m pytest tests/test_gamma_discounting.py -v
python -m pytest tests/test_value_targets.py -v
```

### Run Specific Test

```bash
python -m pytest tests/test_gamma_discounting.py::TestGammaDiscounting::test_gamma_decay -v
```

## Test Results

All 35 tests pass successfully:

- **20 gamma discounting tests** - Including parameterized tests for multiple gamma values
- **15 value target tests** - Including end-to-end game sequence tests

Tests run in < 0.1 seconds, making them ideal for rapid iteration and CI/CD.

## Key Formulas Tested

### Gamma Discounting

```python
plies_to_end = len_lst - 1 - idx
side = 1.0 if side_to_move == chess.WHITE else -1.0
value_target = side * w * (gamma**plies_to_end)
```

Where:
- `len_lst`: Total moves in game
- `idx`: Current position index
- `w`: Game result (1.0 = white wins, -1.0 = black wins, 0.0 = draw)
- `gamma`: Discount factor (typically 0.99)

### Why This Matters

The gamma discounting ensures that:
1. Positions near the end of the game have higher weight (more certain outcomes)
2. Early positions are discounted because the connection to the final result is weaker
3. The value is always from the perspective of the side to move (positive = good, negative = bad)

## Adding New Tests

To add new tests:

1. Add test methods to existing test classes in `test_gamma_discounting.py` or `test_value_targets.py`
2. Use `@pytest.mark.parametrize` for testing multiple values
3. Follow naming convention: `test_<what_it_tests>`
4. Include clear assertions with descriptive error messages

Example:

```python
def test_new_feature(self):
    """Test description of what this verifies."""
    expected = calculate_expected_value(...)
    actual = my_calculation(...)
    assert actual == expected, f"Expected {expected}, got {actual}"
```
