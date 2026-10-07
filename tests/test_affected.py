"""tests/affected.py: which test files a change selects, on a miniature repo."""
import textwrap

import pytest

from tests.affected import select


def _write(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))


@pytest.fixture
def repo(tmp_path):
    _write(tmp_path, {
        "lib/__init__.py": "from lib.impl import fn\n",     # re-export
        "lib/impl.py": "def fn(): pass\n",
        "pkg/__init__.py": "",
        "pkg/other.py": "import json\n",
        "common.py": "",
        "pkg/lazy.py": "",
        "tool.py": "import pkg.other\n",
        "gone_user.py": "",
        "tests/__init__.py": "",
        "tests/conftest.py": """
            def fixture():
                import common      # nested, as an autouse fixture does
        """,
        "tests/test_reexport.py": "from lib import fn\n",
        "tests/test_nested.py": """
            def test_x():
                import pkg.lazy
        """,
        "tests/test_subprocess.py": """
            import subprocess, sys
            def test_x():
                subprocess.run([sys.executable, "-c", "import tool"])
        """,
        "tests/test_deleted.py": "import pkg.removed\n",
        "tests/test_data.py": 'PATH = "tests/games.pgn"\n',
        "tests/test_script.py": """
            import subprocess, sys
            def test_x():
                subprocess.run([sys.executable, "gone_user.py", "--flag"])
        """,
        "prose.py": '"""Note: gone_user.py is documented here."""\n',
        "tests/games.pgn": "",
    })
    return tmp_path


ALL_TESTS = ["tests/test_data.py", "tests/test_deleted.py",
             "tests/test_nested.py", "tests/test_reexport.py",
             "tests/test_script.py", "tests/test_subprocess.py"]


@pytest.mark.parametrize("changed, want", [
    (["lib/impl.py"], ["tests/test_reexport.py"]),            # via __init__
    (["pkg/lazy.py"], ["tests/test_nested.py"]),              # import in a def
    (["pkg/other.py"], ["tests/test_subprocess.py"]),         # string -> tool
    (["tests/test_data.py"], ["tests/test_data.py"]),         # itself
    (["pkg/removed.py"], ["tests/test_deleted.py"]),          # deleted module
    (["gone_user.py"], ["tests/test_script.py"]),             # "X.py" argv
    (["tests/games.pgn"], ["tests/test_data.py"]),            # data it names
])
def test_a_change_selects_exactly_the_tests_that_see_it(repo, changed, want):
    selected, reasons = select(changed, root=repo)
    assert selected == want, reasons


def test_a_module_conftest_imports_selects_every_test(repo):
    """conftest's fixtures run for every test, so its imports are shared."""
    selected, _ = select(["common.py"], root=repo)
    assert selected == ALL_TESTS


def test_package_init_change_selects_its_importers(repo):
    selected, _ = select(["pkg/__init__.py"], root=repo)
    # every test that imports anything under pkg runs pkg/__init__.py first
    assert selected == ["tests/test_deleted.py", "tests/test_nested.py",
                        "tests/test_subprocess.py"]


@pytest.mark.parametrize("changed", [
    ["prose.py"],                        # a module no test imports
    ["Readme.md"], ["notebooks/a.ipynb"], ["bench/x.py"], [".github/ci.yml"],
    [],
])
def test_changes_no_test_can_see_select_nothing(repo, changed):
    selected, reasons = select(changed, root=repo)
    assert selected == [], reasons


@pytest.mark.parametrize("changed", [
    ["tests/conftest.py"], ["requirements.txt"], ["conda_env.yml"],
])
def test_unplaceable_or_global_changes_run_everything(repo, changed):
    selected, _ = select(changed, root=repo)
    assert selected == "all"


def test_data_named_by_conftest_runs_everything(repo):
    _write(repo, {"tests/conftest.py": 'PGN = "tests/shared.pgn"\n',
                  "tests/shared.pgn": ""})
    selected, _ = select(["tests/shared.pgn"], root=repo)
    assert selected == "all"


def test_the_real_repo_maps_a_search_change_through_the_package():
    """On this repo: mcts.py reaches tests that only import chess_engine.search."""
    selected, reasons = select(["chess_engine/search/mcts.py"])
    assert "tests/test_mcts.py" in selected
    assert "tests/test_value_net_train.py" in selected     # from ...search import
    assert "tests/test_73_plane_encoding.py" not in selected, reasons


def test_the_real_repo_does_not_send_every_model_edit_everywhere():
    """A docstring mentioning run.py once linked conftest to the whole trainer;
    a pure board-encoding test must not depend on the network's code."""
    selected, reasons = select(["chess_engine/model/model.py"])
    assert "tests/test_73_plane_encoding.py" not in selected, reasons
