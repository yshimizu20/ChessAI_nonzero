# Project instructions

## Running tests locally
CI runs the full suite on every push. Locally, only run what the change can affect.

- After a change, run: `python tests/affected.py -- -n 4`
  It selects the test files whose imports (or conftest's) reach a file changed
  since the last push, and passes everything after `--` to pytest.
- Do NOT run the full suite (`pytest`, `pytest tests/`) locally unless the user
  asks for it. `affected.py` already runs everything when a change needs it
  (conftest.py, requirements.txt, or a file it cannot place).
- If it reports "nothing to run", the change cannot affect any test: say so and
  move on. Do not run pytest anyway.
- To see why a file was selected: `python tests/affected.py --explain --list`.
- While iterating on one failing test, run that test directly
  (`pytest tests/test_x.py::test_y`), then `affected.py` once at the end.
- Before quoting a test duration, check `uptime`: other sessions' benchmarks can
  make the same run 4x slower.
