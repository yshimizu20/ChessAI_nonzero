"""
Two runs of the same config must never share an on-disk artifact.

The runs differ only in which slice of the shared PGN corpus they train on, so
they reach the same step numbers at the same time and would otherwise overwrite
each other's model_{step}.pth, optimizer state, PGN cursor and logs.
"""
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import torch

import run
from chess_engine import supervised_learning as sl
from chess_engine.utils import dataloader, run_config
from chess_engine.utils.state import (
    RAPID_MIN_ESTIMATED_SECONDS,
    createData,
    event_is_rapid_or_slower,
    time_control_base_seconds,
)

from tests.conftest import close_training_data

REPO_ROOT = Path(__file__).parent.parent


# --- run name resolution ------------------------------------------------------

def test_unset_run_resolves_to_default(monkeypatch):
    monkeypatch.delenv("CHESS_RUN", raising=False)
    assert run_config.resolve_run_name() == "default"
    assert run_config.run_dir() == os.path.join("runs", "default")


def test_env_selects_the_run(monkeypatch):
    monkeypatch.setenv("CHESS_RUN", "10m")
    assert run_config.resolve_run_name() == "10m"
    assert run_config.run_dir() == os.path.join("runs", "10m")


def test_unknown_run_is_rejected(monkeypatch):
    monkeypatch.setenv("CHESS_RUN", "nope")
    with pytest.raises(ValueError):
        run_config.resolve_run_name()


def test_empty_run_env_falls_back_to_default(monkeypatch):
    """An exported-but-blank CHESS_RUN must not be treated as a run named ''."""
    monkeypatch.setenv("CHESS_RUN", "")
    assert run_config.resolve_run_name() == "default"


# --- run.py argument handling ------------------------------------------------

def _run_py(args, env_extra=None):
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    env.pop("CHESS_RUN", None)
    env.pop(run_config.ERR_CHECKPOINT_ENV, None)
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "run.py", *args],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120,
    )


@pytest.mark.parametrize(
    "args,env_extra",
    [
        (["--run", "nope"], None),      # unknown name via flag
        (["--run"], None),              # flag with no value
        (["--run", "--debug"], None),   # value swallowed by the next flag
        ([], {"CHESS_RUN": "nope"}),    # unknown name inherited from the environment
    ],
)
def test_bad_run_name_exits_nonzero_before_training(args, env_extra):
    """
    Must fail loudly, and fail before any run state is touched: build_data opens
    the corpus and seeks the run's cursor, so a late failure would already have
    touched a run. run.py picks the device just before build_data, so seeing its
    banner means we got too far.
    """
    proc = _run_py(args, env_extra)
    assert proc.returncode != 0, proc.stdout
    combined = proc.stdout + proc.stderr
    assert "run" in combined.lower()
    assert "Using device:" not in combined, "reached device/data setup before failing"


@pytest.fixture
def run_main(tiny_corpus, monkeypatch):
    """Call run.main for real up to the training call, which is captured instead.

    Parsing, the environment handling and build_data all run over tiny_corpus;
    only train() and the device choice are replaced. Returns a function that
    runs main(argv) and returns the kwargs train() was called with.
    """
    # run.main writes both variables straight into os.environ. monkeypatch.delenv
    # records nothing for a variable that is absent, so save and restore by hand.
    names = ("CHESS_RUN", run_config.ERR_CHECKPOINT_ENV)
    saved = {name: os.environ.pop(name, None) for name in names}
    monkeypatch.setattr(run, "select_device", lambda: torch.device("cpu"))
    built = []

    def _main(argv):
        calls = []
        monkeypatch.setattr(run, "train", lambda data, **kw: calls.append((data, kw)))
        run.main(argv)
        (data, kwargs), = calls
        built.append(data)
        return data, kwargs

    yield _main
    for data in built:
        close_training_data(data)
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def test_run_py_trains_the_flag_run_whatever_the_environment_says(run_main, monkeypatch):
    """
    Replaces the old guard against an import-order mistake. The trainer is
    already imported here (this module imports it), with CHESS_RUN naming the
    other run: under the old design that froze 'default' and run.py had to
    abort. Now nothing is frozen at import, so --run alone picks the run, and
    every directory handed to train() belongs to it.
    """
    monkeypatch.setenv("CHESS_RUN", "default")
    data, kwargs = run_main(["run.py", "--run", "10m"])

    assert data.run_name == "10m"
    assert data.cluster.checkpoint_file == os.path.join("runs", "10m", "checkpoint", "pgn_checkpoint.log")
    assert data.saved_models_dir == os.path.join("runs", "10m", "checkpoint", "saved_models")
    assert [ldr.min_tc_seconds for ldr in data.cluster.loaders] == [300]
    assert kwargs["start_step"] == 0 and kwargs["model_path"] is None
    assert kwargs["device"] == torch.device("cpu")
    # Any name-less run_config call later in the process agrees with --run.
    assert os.environ["CHESS_RUN"] == "10m"
    assert not os.path.exists(os.path.join("runs", "default"))


def test_run_py_resumes_the_latest_model_from_the_run_save_dir(run_main):
    """run.py reads weights back from the directory train() saves them to."""
    models = os.path.join("runs", "10m", "checkpoint", "saved_models")
    os.makedirs(models)
    for step in (5000, 10000):
        open(os.path.join(models, f"model_{step}.pth"), "w").close()

    data, kwargs = run_main(["run.py", "--run", "10m"])
    assert data.saved_models_dir == models
    assert kwargs["model_path"] == os.path.join(models, "model_10000.pth")
    assert kwargs["start_step"] == 10000


def test_run_py_clears_an_inherited_error_checkpoint_flag(run_main, monkeypatch):
    """
    An exported CHESS_ERR_CHECKPOINT must not survive into a run launched without
    --err-checkpoint: it would resume from the error dump while the banner reports
    a normal run.
    """
    monkeypatch.setenv(run_config.ERR_CHECKPOINT_ENV, "1")
    data, _ = run_main(["run.py", "--run", "10m"])

    assert run_config.ERR_CHECKPOINT_ENV not in os.environ
    assert data.cluster.checkpoint_file == os.path.join("runs", "10m", "checkpoint", "pgn_checkpoint.log")
    assert not os.path.exists(os.path.join("runs", "10m", "error_checkpoint"))


# --- directory isolation ------------------------------------------------------

ARTIFACT_RESOLVERS = [
    run_config.run_dir,
    run_config.checkpoint_dir,
    run_config.saved_models_dir,
    run_config.error_checkpoint_dir,
]


@pytest.mark.parametrize("resolver", ARTIFACT_RESOLVERS, ids=lambda r: r.__name__)
def test_runs_never_share_a_directory(resolver, monkeypatch):
    monkeypatch.delenv(run_config.ERR_CHECKPOINT_ENV, raising=False)
    assert resolver("default") != resolver("10m")


@pytest.mark.parametrize("resolver", ARTIFACT_RESOLVERS, ids=lambda r: r.__name__)
def test_runs_never_share_a_directory_during_an_error_resume(resolver, monkeypatch):
    """--err-checkpoint moves the checkpoint dir; it must stay inside the run."""
    monkeypatch.setenv(run_config.ERR_CHECKPOINT_ENV, "1")
    assert resolver("default") != resolver("10m")
    for name in ("default", "10m"):
        assert Path(resolver(name)).parts[:2] == ("runs", name)


def test_error_resume_actually_redirects_the_checkpoint_dir(monkeypatch):
    """
    Pins that the flag does something. The parametrized test above passes even if
    CHESS_ERR_CHECKPOINT were ignored outright, since both runs stay distinct
    either way.
    """
    monkeypatch.delenv(run_config.ERR_CHECKPOINT_ENV, raising=False)
    assert run_config.checkpoint_dir("10m") == os.path.join("runs", "10m", "checkpoint")

    monkeypatch.setenv(run_config.ERR_CHECKPOINT_ENV, "1")
    assert run_config.checkpoint_dir("10m") == run_config.error_checkpoint_dir("10m")
    # Weights follow the cursor into the error dump rather than splitting off.
    assert run_config.saved_models_dir("10m") == os.path.join(
        "runs", "10m", "error_checkpoint", "saved_models"
    )


def test_no_env_var_can_redirect_a_run_to_an_arbitrary_path(monkeypatch):
    """
    Regression: an inherited CHESS_CHECKPOINT_DIR used to override the resolved
    directory outright, so `CHESS_CHECKPOINT_DIR=runs/default/checkpoint
    python run.py --run 10m` wrote 10m's filtered training over the 125k-step
    default run. Paths are now derived from the run name alone.
    """
    monkeypatch.setenv("CHESS_CHECKPOINT_DIR", os.path.join("runs", "default", "checkpoint"))
    monkeypatch.delenv(run_config.ERR_CHECKPOINT_ENV, raising=False)
    assert run_config.checkpoint_dir("10m") == os.path.join("runs", "10m", "checkpoint")
    assert run_config.saved_models_dir("10m") == os.path.join(
        "runs", "10m", "checkpoint", "saved_models"
    )


@pytest.mark.real_run_logs
def test_log_path_is_run_scoped_and_creates_its_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHESS_RUN", "10m")
    path = run_config.log_path("log_0.txt")
    assert path == os.path.join("runs", "10m", "log_0.txt")
    assert os.path.isdir(os.path.join("runs", "10m"))
    # The other run's identically-named log is a different file.
    assert path != run_config.log_path("log_0.txt", "default")


# --- the trainer: importable, and every write lands in its run ---------------

def test_importing_the_trainer_does_no_work(tmp_path):
    """
    Importing supervised_learning (and run.py, self_play, dataloader) must not
    pick a device, open the corpus or resolve a run. Run in a fresh interpreter
    whose cwd is an empty directory: any read of data/ would raise there, any
    write would leave a file behind, and CHESS_RUN is garbage, so resolving the
    run at import would raise too.
    """
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "CHESS_RUN": "no-such-run"}
    env.pop(run_config.ERR_CHECKPOINT_ENV, None)
    proc = subprocess.run(
        [sys.executable, "-c",
         "import chess_engine.supervised_learning, chess_engine.self_play, run"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "", proc.stdout
    assert os.listdir(tmp_path) == []


def test_the_loss_lives_outside_the_trainer():
    """self_play and the debug scripts import the loss without the trainer."""
    from chess_engine import losses, self_play

    assert sl.masked_label_smoothing_loss is losses.masked_label_smoothing_loss
    assert self_play.masked_label_smoothing_loss is losses.masked_label_smoothing_loss


def _train_one_step(monkeypatch, data, **kwargs):
    """One real optimizer step on CPU, saving at its end."""
    monkeypatch.setattr(sl, "batch_size", 8)
    monkeypatch.setattr(sl, "SAVE_EVERY_STEPS", 1)
    sl.train(data, start_step=0, end_step=1, device=torch.device("cpu"), **kwargs)


def _files_under(root):
    return sorted(
        os.path.relpath(os.path.join(d, f), root)
        for d, _, files in os.walk(root)
        for f in files
    )


@pytest.mark.real_run_logs
def test_train_writes_every_artifact_inside_its_run_dir(tiny_corpus, monkeypatch):
    """
    Real training step, not a source scan. The log, the periodic model save, the
    optimizer/scheduler state and the PGN cursor must all land under runs/10m/,
    with CHESS_RUN naming the other run to show the environment does not steer it.
    """
    monkeypatch.setenv("CHESS_RUN", "default")
    monkeypatch.delenv(run_config.ERR_CHECKPOINT_ENV, raising=False)
    data = sl.build_data("10m")
    try:
        _train_one_step(monkeypatch, data)
    finally:
        close_training_data(data)

    run_dir = os.path.join("runs", "10m")
    ckpt = os.path.join(run_dir, "checkpoint")
    written = [f for f in _files_under(tiny_corpus) if not f.startswith("data" + os.sep)]
    assert set(written) == {
        os.path.join(run_dir, "log_0.txt"),
        os.path.join(ckpt, "saved_models", "model_1.pth"),
        os.path.join(ckpt, "pgn_checkpoint.log"),
        os.path.join(ckpt, "optimizer.pth"),
        os.path.join(ckpt, "scheduler.pth"),
    }, written
    log = (tiny_corpus / run_dir / "log_0.txt").read_text()
    assert "Step 1 of 1" in log and "Top-1 Acc:" in log


def test_a_nan_dump_resumes_only_into_its_own_run(tiny_corpus, monkeypatch, run_main):
    """
    The NaN guard dumps into the error_checkpoint/ of the run being trained, and
    `run.py --err-checkpoint` reads it back as one unit: weights, optimizer state
    and cursor from that one directory. The other run's --err-checkpoint does not
    see it.
    """
    monkeypatch.setattr(sl, "masked_label_smoothing_loss", lambda *a, **k: torch.tensor(float("nan")))
    data = sl.build_data("10m")
    try:
        with pytest.raises(RuntimeError, match="NaN or Inf"):
            _train_one_step(monkeypatch, data)
    finally:
        close_training_data(data)

    err = os.path.join("runs", "10m", "error_checkpoint")
    assert sorted(os.listdir(err)) == ["optimizer.pth", "pgn_checkpoint.log", "saved_models", "scheduler.pth"]
    assert not os.path.exists(os.path.join("runs", "default"))

    resumed, kwargs = run_main(["run.py", "--run", "10m", "--err-checkpoint"])
    assert resumed.cluster.checkpoint_file == os.path.join(err, "pgn_checkpoint.log")
    assert resumed.saved_models_dir == os.path.join(err, "saved_models")
    assert kwargs["model_path"] == os.path.join(err, "saved_models", "model_0.pth")
    assert "optimizer_state_dict" in resumed.cluster.training_checkpoint

    other, kwargs = run_main(["run.py", "--run", "default", "--err-checkpoint"])
    assert other.cluster.checkpoint_file == os.path.join(
        "runs", "default", "error_checkpoint", "pgn_checkpoint.log"
    )
    assert kwargs["model_path"] is None
    assert other.cluster.training_checkpoint == {}


# --- writers actually land inside the run directory ---------------------------

def _pgn(*time_controls):
    """One 1-ply game per time control, each a white win."""
    return "".join(
        f'[Result "1-0"]\n[TimeControl "{tc}"]\n\n1. e4 1-0\n\n' for tc in time_controls
    )


@pytest.fixture
def dataloader_for_run(tmp_path, monkeypatch):
    """chdir into tmp_path and return the dataloader module.

    The cluster takes its run as an argument now, so there is nothing to reload.
    CHESS_RUN is set to garbage: a cluster that consulted it would raise.
    """
    def _load():
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("CHESS_RUN", "no-such-run")
        return dataloader

    return _load


@pytest.mark.real_run_logs
def test_eof_marker_is_written_inside_the_run_dir(tmp_path, dataloader_for_run):
    """Real write, not a source scan: the EOF marker must not hit the repo root."""
    training = tmp_path / "data" / "training"
    training.mkdir(parents=True)
    (training / "lichess_elite_2020-01.pgn").write_text(_pgn("600+0", "600+0", "600+0"))

    dl = dataloader_for_run()
    cluster = dl.DataLoaderCluster("10m", training_mode=True)
    try:
        cluster.get_data(5)      # 3 positions, wrap, 3 more -> EOF marker written
    finally:
        for ldr in cluster.loaders:
            ldr.fp.close()

    marker = tmp_path / "runs" / "10m" / "log_training.txt"
    assert marker.exists()
    assert "lichess_elite_2020-01.pgn" in marker.read_text()
    assert not (tmp_path / "log_training.txt").exists()
    assert not (tmp_path / "runs" / "default").exists()


def test_a_bare_dataloader_never_writes_the_corpus_log(tmp_path, dataloader_for_run):
    """
    Regression: the EOF marker used to be written by DataLoader itself, so any
    test or TestLoader that wrapped a temporary PGN appended a line of noise to
    the real run's log. Only the cluster, which owns the corpus, writes it.
    """
    dl = dataloader_for_run()
    pgn = tmp_path / "tiny.pgn"
    pgn.write_text(_pgn("600+0"))

    loader = dl.DataLoader(str(pgn), training_mode=True, min_tc_seconds=300)
    loader.get_data(5)
    assert loader.reached_eof is True
    loader.fp.close()

    assert not (tmp_path / "runs" / "10m" / "log_training.txt").exists()
    assert not (tmp_path / "log_training.txt").exists()


def test_a_hostile_checkpoint_env_var_cannot_redirect_a_real_cluster(tmp_path, dataloader_for_run, monkeypatch):
    """
    The round-1 critical bug, exercised through an actual writer rather than a
    resolver: `CHESS_CHECKPOINT_DIR=runs/default/checkpoint python run.py --run 10m`
    used to make the 10m run save its cursor over the 130k-step default run.
    """
    training = tmp_path / "data" / "training"
    training.mkdir(parents=True)
    (training / "lichess_elite_2020-01.pgn").write_text(_pgn("600+0"))
    monkeypatch.setenv("CHESS_CHECKPOINT_DIR", os.path.join("runs", "default", "checkpoint"))

    dl = dataloader_for_run()
    cluster = dl.DataLoaderCluster("10m", training_mode=True)
    try:
        cluster.save_checkpoint(step=1)
    finally:
        for ldr in cluster.loaders:
            ldr.fp.close()

    assert (tmp_path / "runs" / "10m" / "checkpoint" / "pgn_checkpoint.log").exists()
    assert not (tmp_path / "runs" / "default").exists()
    assert not (tmp_path / "checkpoint").exists()


def test_cluster_plumbs_the_run_filter_into_every_loader(tmp_path, dataloader_for_run):
    """
    End-to-end plumbing: the run name 10m must reach DataLoader.min_tc_seconds. The
    filter tests below pass min_tc_seconds to createData directly, so they would
    still pass with this wiring broken.
    """
    training = tmp_path / "data" / "training"
    training.mkdir(parents=True)
    (training / "lichess_elite_2020-01.pgn").write_text(_pgn("600+0"))

    dl = dataloader_for_run()
    cluster = dl.DataLoaderCluster("10m", training_mode=True)
    try:
        assert cluster.run_name == "10m"
        assert [ldr.min_tc_seconds for ldr in cluster.loaders] == [300]
        # The cursor was created under this run, not the default one.
        assert cluster.checkpoint_file == os.path.join("runs", "10m", "checkpoint", "pgn_checkpoint.log")
        assert not (tmp_path / "runs" / "default").exists()
        assert not (tmp_path / "checkpoint").exists()
    finally:
        for ldr in cluster.loaders:
            ldr.fp.close()


def test_default_run_plumbs_no_filter(tmp_path, dataloader_for_run):
    training = tmp_path / "data" / "training"
    training.mkdir(parents=True)
    (training / "lichess_elite_2020-01.pgn").write_text(_pgn("60+0"))

    dl = dataloader_for_run()
    cluster = dl.DataLoaderCluster("default", training_mode=True)
    try:
        assert [ldr.min_tc_seconds for ldr in cluster.loaders] == [None]
    finally:
        for ldr in cluster.loaders:
            ldr.fp.close()


@pytest.mark.parametrize("bad", [None, "", "nope"])
def test_cluster_refuses_a_missing_or_unknown_run(bad, tmp_path, dataloader_for_run, monkeypatch):
    """No fallback to CHESS_RUN or the default run, and nothing written first."""
    dl = dataloader_for_run()
    # A valid name in the environment, so a None that fell back to it would pass.
    monkeypatch.setenv("CHESS_RUN", "10m")
    with pytest.raises(ValueError):
        dl.DataLoaderCluster(bad, training_mode=True)
    assert not (tmp_path / "runs").exists()


# --- time-control filter ------------------------------------------------------

@pytest.mark.parametrize(
    "header,expected",
    [
        ("300+0", 300),
        ("180+2", 180),
        ("600", 600),
        ("900+10", 900),
        ("-", None),                # correspondence / unlimited
        ("", None),
        (None, None),
        ("bogus+1", None),
        ("40/7200:3600", None),     # multi-stage; lichess never emits these
    ],
)
def test_time_control_base_seconds(header, expected):
    assert time_control_base_seconds(header) == expected


def test_filter_keeps_only_games_at_or_above_the_floor(tmp_path):
    path = tmp_path / "mixed.pgn"
    path.write_text(_pgn("180+0", "300+0", "60+0", "600+0", "180+2"))

    with open(path) as fp:
        X, y, win, _, games_read, eof = createData(
            fp, 10, training_mode=True, return_stats=True, min_tc_seconds=300
        )

    # 300+0 and 600+0 survive; the boundary value is kept, not dropped.
    assert len(X) == 2
    # Every game was consumed from the file, including the rejected ones, so the
    # byte cursor and game_count stay truthful about progress through the file.
    assert games_read == 5
    assert eof is True


def test_filter_rejects_games_with_no_usable_time_control(tmp_path):
    """Correspondence "-" is rejected, and so is a headerless game with no Event.

    A missing TimeControl falls back to the Event category, but a game carrying
    neither header proves nothing about its clock and is still dropped.
    """
    path = tmp_path / "odd.pgn"
    path.write_text(
        '[Result "1-0"]\n\n1. e4 1-0\n\n'            # no TimeControl, no Event
        + _pgn("-", "600+0")
    )

    with open(path) as fp:
        X, _, _, _, games_read, _ = createData(
            fp, 10, training_mode=True, return_stats=True, min_tc_seconds=300
        )

    assert len(X) == 1        # only 600+0
    assert games_read == 3


def test_no_filter_keeps_every_game(tmp_path):
    path = tmp_path / "mixed.pgn"
    path.write_text(_pgn("180+0", "300+0", "60+0", "600+0", "180+2"))

    with open(path) as fp:
        X, _, _, _, games_read, eof = createData(fp, 10, training_mode=True, return_stats=True)

    assert len(X) == 5
    assert games_read == 5


def test_filtered_read_leaves_the_cursor_where_an_unfiltered_read_does(tmp_path):
    """
    The filter's fast path probes headers and seeks back for keepers. If that
    left the cursor anywhere else, the saved pgn_position would resume mid-game.
    """
    path = tmp_path / "mixed.pgn"
    path.write_text(_pgn("180+0", "300+0", "60+0", "600+0", "180+2"))

    with open(path) as a, open(path) as b:
        createData(a, 10, training_mode=True, return_stats=True, min_tc_seconds=300)
        createData(b, 10, training_mode=True, return_stats=True)
        assert a.tell() == b.tell()


def test_filtered_read_resumes_exactly_where_it_stopped(tmp_path):
    """
    Two filtered reads over one handle must see each kept game exactly once: the
    seek-back must not replay a game or skip past an unread one.
    """
    path = tmp_path / "mixed.pgn"
    path.write_text(_pgn("600+0", "180+0", "900+0", "60+0", "1800+0"))

    with open(path) as fp:
        first, _, _, _, read1, eof1 = createData(
            fp, 100, training_mode=True, return_stats=True,
            min_positions=2, min_tc_seconds=300,
        )
        second, _, _, _, read2, eof2 = createData(
            fp, 100, training_mode=True, return_stats=True, min_tc_seconds=300
        )

    assert len(first) == 2 and eof1 is False
    assert len(second) == 1 and eof2 is True      # 1800+0, the last keeper
    assert read1 + read2 == 5                      # every game consumed once


def test_filter_respects_min_positions_early_stop(tmp_path):
    """min_positions must stop the read without scanning the rest of the file."""
    path = tmp_path / "many.pgn"
    path.write_text(_pgn(*(["600+0"] * 6)))

    with open(path) as fp:
        X, _, _, _, games_read, eof = createData(
            fp, 100, training_mode=True, return_stats=True,
            min_positions=2, min_tc_seconds=300,
        )

    assert len(X) == 2
    assert games_read == 2
    assert eof is False


def test_filter_respects_the_n_data_cap(tmp_path):
    """The games cap counts games consumed, including ones the filter rejected."""
    path = tmp_path / "blitz.pgn"
    path.write_text(_pgn(*(["60+0"] * 10)))

    with open(path) as fp:
        X, _, _, _, games_read, eof = createData(
            fp, 4, training_mode=True, return_stats=True, min_tc_seconds=300
        )

    assert len(X) == 0
    assert games_read == 4
    assert eof is False        # capped, not exhausted


def test_run_filters():
    assert run_config.min_tc_seconds("default") is None
    assert run_config.min_tc_seconds("10m") == 300


# --- Event fallback for exports with no TimeControl header ---------------------

def _pgn_no_tc(*events):
    """One 1-ply game per Event name, none carrying a TimeControl header.

    Mirrors the 2023-02 to 2024-01 export: Event and EventType present, no
    TimeControl, no clock comments.
    """
    return "".join(
        f'[Event "{ev}"]\n[Result "1-0"]\n\n1. e4 1-0\n\n' for ev in events
    )


@pytest.mark.parametrize(
    "event,expected",
    [
        ("Rated Rapid game", True),
        ("Rated Classical game", True),
        ("Rated Blitz game", False),
        ("Rated Bullet game", False),
        ("Rated Blitz tournament NBSXpR6l", False),
        # Whole-token match: an id containing the word must not promote a blitz game.
        ("Rated Blitz tournament rapidfire", False),
        ("rated rapid game", True),          # case-insensitive
        ("", False),
        (None, False),
    ],
)
def test_event_is_rapid_or_slower(event, expected):
    assert event_is_rapid_or_slower(event) is expected


def test_missing_time_control_falls_back_to_the_event_category(tmp_path):
    """
    2023-02 through 2024-01 carry no TimeControl header, so the 300s floor
    rejected all 267k games of 2023-02 and training died on the empty-refill
    guard. Those files are filtered by category instead.
    """
    path = tmp_path / "no_tc.pgn"
    path.write_text(_pgn_no_tc(
        "Rated Blitz game",
        "Rated Rapid game",
        "Rated Classical game",
        "Rated Blitz tournament NBSXpR6l",
        "Rated Bullet game",
    ))

    with open(path) as fp:
        X, _, _, _, games_read, eof = createData(
            fp, 10, training_mode=True, return_stats=True, min_tc_seconds=300
        )

    assert len(X) == 2        # rapid and classical
    assert games_read == 5
    assert eof is True


def test_event_fallback_does_not_override_a_present_time_control(tmp_path):
    """
    The fallback applies only when the header is absent. A game that declares an
    unusable control ("-") is one game's unusual clock, not a missing field, and
    stays rejected however its Event reads.
    """
    path = tmp_path / "conflict.pgn"
    path.write_text(
        '[Event "Rated Classical game"]\n[Result "1-0"]\n[TimeControl "-"]\n\n1. e4 1-0\n\n'
        '[Event "Rated Rapid game"]\n[Result "1-0"]\n[TimeControl "60+0"]\n\n1. e4 1-0\n\n'
    )

    with open(path) as fp:
        X, _, _, _, games_read, _ = createData(
            fp, 10, training_mode=True, return_stats=True, min_tc_seconds=300
        )

    assert len(X) == 0
    assert games_read == 2


def test_event_fallback_keeps_nothing_above_the_rapid_boundary(tmp_path):
    """
    "Rapid" means only >= 480s estimated, so it cannot prove a higher floor. A
    run whose floor exceeds that must keep nothing rather than guess.
    """
    path = tmp_path / "no_tc.pgn"
    path.write_text(_pgn_no_tc("Rated Rapid game", "Rated Classical game"))

    with open(path) as fp:
        X, _, _, _, games_read, _ = createData(
            fp, 10, training_mode=True, return_stats=True,
            min_tc_seconds=RAPID_MIN_ESTIMATED_SECONDS + 1,
        )

    assert len(X) == 0
    assert games_read == 2


def test_unfiltered_run_reads_time_control_less_files_unchanged(tmp_path):
    """The fallback is filter-only: an unfiltered run still keeps every game."""
    path = tmp_path / "no_tc.pgn"
    path.write_text(_pgn_no_tc("Rated Blitz game", "Rated Rapid game"))

    with open(path) as fp:
        X, _, _, _, games_read, _ = createData(fp, 10, training_mode=True, return_stats=True)

    assert len(X) == 2
    assert games_read == 2


def test_empty_refill_guard_names_the_filter(tmp_path, dataloader_for_run):
    """
    The old message blamed unreadable PGNs for what was a filter rejecting every
    game, which is what made the 2023-02 failure hard to read.
    """
    training = tmp_path / "data" / "training"
    training.mkdir(parents=True)
    (training / "lichess_elite_2020-01.pgn").write_text(_pgn_no_tc("Rated Blitz game"))

    dl = dataloader_for_run()
    monkeypatch_max = dl.MAX_EMPTY_REFILLS
    dl.MAX_EMPTY_REFILLS = 2
    try:
        cluster = dl.DataLoaderCluster("10m", training_mode=True)
        with pytest.raises(RuntimeError, match="rejected by the >= 300s time-control filter"):
            cluster.get_data(1)
    finally:
        dl.MAX_EMPTY_REFILLS = monkeypatch_max
        for ldr in cluster.loaders:
            ldr.fp.close()
