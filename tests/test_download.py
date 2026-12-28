from __future__ import annotations

import http.server
import threading
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from fabric.data import download
from fabric.data.download import DownloadProblem, take, unpack, where_to

FILES = {
    "Set/copy (labelled)/test/images/a.jpg": b"photo a" * 9000,
    "Set/copy (labelled)/test/labels/a.txt": b"0 0.1 0.1 0.2 0.1 0.2 0.2",
    "Set/copy (labelled)/train/images/b.jpg": b"not needed" * 90000,
    "Set/originals/Defect Free/c.jpg": b"photo c" * 5000,
    "Set/copy (labelled)/data.yaml": b"names: [x]",
}


class Site(http.server.BaseHTTPRequestHandler):
    """Answers with parts of one archive, and sometimes breaks the connection halfway."""

    archive = b""
    breaks = 0
    sent = 0

    def do_GET(self) -> None:
        first, _, last = self.headers["Range"].removeprefix("bytes=").partition("-")
        start, end = int(first), int(last or len(self.archive) - 1)
        if start >= len(self.archive):
            self.send_error(416)
            return
        data = self.archive[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.archive)}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if type(self).breaks and len(data) > 1:
            type(self).breaks -= 1
            data = data[: len(data) // 2]
        type(self).sent += len(data)
        self.wfile.write(data)

    def log_message(self, *_: object) -> None:
        pass


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    archive = tmp_path / "set.zip"
    with zipfile.ZipFile(archive, "w") as made:
        for name, data in FILES.items():
            made.writestr(name, data)
    Site.archive, Site.breaks, Site.sent = archive.read_bytes(), 0, 0
    monkeypatch.setattr(download.time, "sleep", lambda _: None)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/set.zip"
    server.shutdown()


def test_takes_only_the_needed_files(site: str, tmp_path: Path):
    out = tmp_path / "out"
    assert take(site, where_to, out) == 4
    taken = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert taken == {
        "labelled/images/a.jpg",
        "labelled/labels/a.txt",
        "clean/c.jpg",
        "labelled/data.yaml",
    }
    assert (out / "clean/c.jpg").read_bytes() == FILES["Set/originals/Defect Free/c.jpg"]


def test_continues_after_a_broken_connection(site: str, tmp_path: Path):
    Site.breaks = 3
    saved = download.download(site, tmp_path / "copy.zip")
    assert saved.read_bytes() == Site.archive
    assert Site.sent < 1.2 * len(Site.archive)  # it went on where it stopped


def test_a_complete_file_is_not_fetched_again(site: str, tmp_path: Path):
    download.download(site, tmp_path / "copy.zip")
    before = Site.sent
    download.download(site, tmp_path / "copy.zip")
    assert Site.sent == before


@pytest.mark.parametrize("name", ["../evil.txt", "/evil.txt", "C:/evil.txt", "a/../../evil.txt"])
def test_an_archive_that_writes_elsewhere_is_refused(name: str, tmp_path: Path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as made:
        made.writestr(name, b"x")
    with pytest.raises(DownloadProblem, match="unsafe"):
        unpack(bad, tmp_path / "out")


def test_wrong_files_are_noticed():
    with pytest.raises(DownloadProblem, match="aren't the expected"):
        download.check(download.BDFD9, "0" * 64)
