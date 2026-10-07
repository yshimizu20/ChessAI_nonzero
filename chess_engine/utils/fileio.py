"""File and provenance helpers shared by the training loops.

Atomic writes, JSON sidecars, git HEAD, checkpoint hashing and the
saved_models guard. Moved verbatim from rl_policy.py and
detach_policy.py so the live expert-iteration loop does not import
finished experiments.
"""

import hashlib
import json
import os
import subprocess
import tempfile


def cpu_state_dict(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _atomic_write(write, path):
    """write(fileobj) to a fresh temp file beside `path`, then os.replace it in."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(os.path.dirname(path))
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _fsync_dir(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(obj, path):
    _atomic_write(lambda f: f.write((json.dumps(obj, indent=2) + "\n").encode()), path)


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _under_saved_models(path):
    """True if `path`, as given or with symlinks resolved, passes through a
    directory named saved_models."""
    return any("saved_models" in os.path.normpath(p).split(os.sep)
               for p in (path, os.path.realpath(path)))
