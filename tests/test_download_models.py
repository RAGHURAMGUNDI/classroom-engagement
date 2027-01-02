"""download_models.py --from-release: REST fallback and plain messages instead of tracebacks (no network)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import download_models as dm  # noqa: E402

FILES = {"lightweight__pose.onnx": b"pose-bytes", "lightweight__det.onnx": b"det-bytes"}


def _sums(files):
    return "".join(f"{hashlib.sha256(b).hexdigest()}  ./{n.replace('__', '/')}\n" for n, b in files.items())


class FakeGh:
    """Stands in for subprocess.run: 'gh release download' fails (as when only REST is allowed),
    'gh api' serves the release listing and each asset."""

    def __init__(self, release_ok=False, api_ok=True, files=None, remote="git@github.com:someone/fork-repo.git\n"):
        self.files = dict(files or FILES)
        self.files["SHA256SUMS.txt"] = _sums(files or FILES).encode()
        self.release_ok, self.api_ok, self.remote, self.calls = release_ok, api_ok, remote, []

    def __call__(self, cmd, check=False, capture_output=False, text=False, stdout=None):
        self.calls.append(cmd)
        if cmd[:2] == ["git", "remote"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=self.remote)
        if cmd[:3] == ["gh", "release", "download"]:
            if not self.release_ok:
                raise subprocess.CalledProcessError(1, cmd)
            dest = Path(cmd[cmd.index("-D") + 1])
            for n, b in self.files.items():
                (dest / n).write_bytes(b)
            return subprocess.CompletedProcess(cmd, 0)
        if cmd[:2] == ["gh", "api"]:
            if not self.api_ok:
                raise subprocess.CalledProcessError(1, cmd)
            path = cmd[-1]
            if "/releases/tags/" in path:
                assets = [{"id": i, "name": n} for i, n in enumerate(self.files)]
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"assets": assets}))
            name = list(self.files)[int(path.rsplit("/", 1)[1])]
            stdout.write(self.files[name])
            return subprocess.CompletedProcess(cmd, 0)
        raise AssertionError(cmd)


def test_rest_fallback_installs_checked_files(tmp_path):
    gh = FakeGh()
    dm.from_release(tmp_path, run=gh)
    assert (tmp_path / "lightweight" / "pose.onnx").read_bytes() == b"pose-bytes"
    assert (tmp_path / "lightweight" / "det.onnx").read_bytes() == b"det-bytes"
    api = [c[-1] for c in gh.calls if c[:2] == ["gh", "api"]]
    assert api[0] == "repos/someone/fork-repo/releases/tags/models-v1"     # repo taken from the clone's remote


def test_release_download_used_when_it_works(tmp_path):
    gh = FakeGh(release_ok=True)
    dm.from_release(tmp_path, run=gh)
    assert (tmp_path / "lightweight" / "pose.onnx").exists()
    assert not any(c[:2] == ["gh", "api"] for c in gh.calls)


def test_checksum_mismatch_installs_nothing(tmp_path):
    gh = FakeGh()
    gh.files["lightweight__pose.onnx"] = b"tampered"
    with pytest.raises(SystemExit, match="Checksum mismatch"):
        dm.from_release(tmp_path, run=gh)
    assert not (tmp_path / "lightweight" / "pose.onnx").exists()


def test_not_logged_in_is_a_plain_message(tmp_path):
    with pytest.raises(SystemExit, match="gh auth login"):
        dm.from_release(tmp_path, run=FakeGh(api_ok=False))


def test_gh_missing_is_a_plain_message(tmp_path):
    def no_gh(cmd, **kw):
        raise FileNotFoundError("gh")
    with pytest.raises(SystemExit, match="not installed"):
        dm.from_release(tmp_path, run=no_gh)


@pytest.mark.parametrize("url,repo", [
    ("https://github.com/RAGHURAMGUNDI/classroom-engagement\n", "RAGHURAMGUNDI/classroom-engagement"),
    ("https://github.com/a/b.git\n", "a/b"),
    ("git@github.com:a/b.git\n", "a/b"),
    ("/some/local/path\n", dm.DEFAULT_REPO),
])
def test_repo_from_git(url, repo):
    assert dm._repo_from_git(lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=url)) == repo
