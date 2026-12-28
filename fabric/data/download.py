"""Fetches the two photo sets and checks that they are exactly the expected files.

Both are published under CC BY 4.0, which allows any use as long as the authors are named; the
README does. The files come from the publisher's own "Download all" link.

BDFD9 is needed completely. FabriD's archive (885 MB) holds every photo twice, and this project
only tests on it, so only the needed files are taken out of the online archive (about 190 MB).
"""

from __future__ import annotations

import hashlib
import io
import logging
import shutil
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

log = logging.getLogger(__name__)
ATTEMPTS = 40


class DownloadProblem(RuntimeError):
    """The files aren't what they should be. The text says what to do."""


@dataclass(frozen=True)
class Source:
    key: str  # folder name in data/raw
    title: str
    authors: str
    dataset: str  # id and version at the publisher
    version: int
    download_mb: int
    fingerprint: str  # SHA-256: see fetch_bdfd9 and fetch_fabrid for what it covers

    @property
    def page(self) -> str:
        return f"https://data.mendeley.com/datasets/{self.dataset}/{self.version}"

    @property
    def link(self) -> str:
        return f"https://data.mendeley.com/public-api/zip/{self.dataset}/download/{self.version}"


BDFD9 = Source(
    key="bdfd9",
    title="BDFD9: phone photos of nine kinds of fabric fault from four garment factories",
    authors="Prious Chandra Nath, Farhin Zahra, Aminul Islam, MD. Meraz Ahasan Shah, "
    "M. Saef Ullah Miah, M. Mostafizur Rahman",
    dataset="z49cc7zvfc",
    version=3,
    download_mb=771,
    fingerprint="fe07759078d138b87d0f7fd5511476f4efc4f985095741daa60f83af9139a539",
)
FABRID = Source(
    key="fabrid",
    title="FabriD: fabric images with needle marks, holes, stains, missing yarn, or no fault",
    authors="Sabbir Ahmed, Tahmina Islam, Md Shoeb Sardar, Nishat Mahzabin, "
    "Khandoker Nosiba Arifin, Musad Hasan, Hasibur Rahman",
    dataset="vncdwps24r",
    version=5,
    download_mb=190,
    fingerprint="72354d64f187c46226c25297623803aac8cc241335be630f9893e662a6c9752d",
)
SOURCES = (BDFD9, FABRID)


def ask(link: str, first: int, last: int | None = None):
    """Opens the file at the link from one byte on (or up to another). The site forwards the
    request to its storage, which can answer with just that part."""
    part = f"bytes={first}-{'' if last is None else last}"
    return urllib.request.urlopen(urllib.request.Request(link, headers={"Range": part}), timeout=60)


# --- BDFD9: the whole archive ---------------------------------------------------------------------


def fetch_bdfd9(source: Source, folder: Path) -> int:
    """The publisher packs the original archive again for every download, so the checksum is the
    one of the archive inside."""
    outer = download(source.link, folder / "download.zip")
    inner = folder / "BDFD9_v3.zip"
    with zipfile.ZipFile(outer) as opened:
        name = next((n for n in opened.namelist() if PurePosixPath(n).name == inner.name), None)
        if name is None:
            raise DownloadProblem(
                f"The archive doesn't contain {inner.name}. Look at {source.page}."
            )
        with opened.open(name) as packed, inner.open("wb") as file:
            shutil.copyfileobj(packed, file, 1 << 20)
    with inner.open("rb") as file:
        check(source, hashlib.file_digest(file, "sha256").hexdigest())
    return unpack(inner, folder / "photos")


def download(link: str, target: Path) -> Path:
    """Saves the file, and continues a download that was cut off."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    for attempt in range(ATTEMPTS):
        if target.is_file():
            return target
        have = part.stat().st_size if part.is_file() else 0
        try:
            with ask(link, have) as answer:
                if have and answer.status != 206:
                    have = 0  # the server can't continue, so it starts from the beginning
                total = have + int(answer.headers["Content-Length"])
                with part.open("ab" if have else "wb") as file:
                    shutil.copyfileobj(answer, file, 1 << 20)
            if part.stat().st_size >= total:
                part.replace(target)
        except urllib.error.HTTPError as error:
            if error.code != 416:  # 416: nothing is left to send, so the file was complete
                raise DownloadProblem(
                    f"The site answered {error.code}. Try again later."
                ) from error
            part.replace(target)
        except OSError as error:
            log.warning("connection lost (%s), attempt %d", error, attempt + 1)
            time.sleep(3)
    if target.is_file():
        return target
    raise DownloadProblem("The download kept breaking off. Run the command again to continue.")


def unpack(archive: Path, folder: Path) -> int:
    """Unpacks into the folder, and refuses an archive that tries to write anywhere else."""
    with zipfile.ZipFile(archive) as opened:
        for name in opened.namelist():
            safe_name(name)
        opened.extractall(folder)  # also compares every file with its checksum
        return len(opened.namelist())


def safe_name(name: str) -> PurePosixPath:
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in name:
        raise DownloadProblem(f"The archive contains an unsafe path: {name!r}")
    return path


# --- FabriD: a few files out of an online archive -------------------------------------------------


class OnlineFile(io.RawIOBase):
    """A file on a server, read in parts. zipfile can open it like a file on disk."""

    def __init__(self, link: str) -> None:
        self.link, self.position = link, 0
        with ask(link, 0, 0) as answer:
            self.size = int(answer.headers["Content-Range"].rpartition("/")[2])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = start + offset
        return self.position

    def readinto(self, buffer) -> int:
        last = min(self.position + len(buffer), self.size) - 1
        if last < self.position:
            return 0
        for attempt in range(ATTEMPTS):
            try:
                with ask(self.link, self.position, last) as answer:
                    data = answer.read()
                break
            except OSError as error:
                log.warning("connection lost (%s), attempt %d", error, attempt + 1)
                time.sleep(3)
        else:
            raise DownloadProblem("The connection kept breaking off. Run the command again.")
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def where_to(name: str) -> str | None:
    """Which files of FabriD's archive are needed, and their (much shorter) place on disk."""
    path = safe_name(name)
    folder = path.parent.as_posix()
    if folder.endswith("/test/images"):
        return f"labelled/images/{path.name}"
    if folder.endswith("/test/labels"):
        return f"labelled/labels/{path.name}"
    if folder.endswith("/Defect Free"):
        return f"clean/{path.name}"
    return "labelled/data.yaml" if path.name == "data.yaml" else None


def fetch_fabrid(source: Source, folder: Path) -> int:
    count = take(source.link, where_to, folder / "photos")
    check(source, fingerprint(folder / "photos"))
    return count


def take(link: str, place: Callable[[str], str | None], folder: Path) -> int:
    """Takes the wanted files out of an online archive without downloading the rest."""
    with zipfile.ZipFile(io.BufferedReader(OnlineFile(link), buffer_size=8 << 20)) as opened:
        wanted = [(item, place(item.filename)) for item in opened.infolist() if not item.is_dir()]
        wanted = [(item, to) for item, to in wanted if to]
        for item, to in sorted(wanted, key=lambda pair: pair[0].header_offset):
            target = folder / to
            if target.is_file() and target.stat().st_size == item.file_size:
                continue  # here already, from a run that was cut off
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(opened.read(item))
    return len(wanted)


def fingerprint(folder: Path) -> str:
    """One checksum over the names and contents of all files in the folder."""
    lines = (
        f"{path.relative_to(folder).as_posix()} {zlib.crc32(path.read_bytes()):08x}\n"
        for path in sorted(files_in(folder), key=lambda p: p.relative_to(folder).as_posix())
    )
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def files_in(folder: Path) -> Iterable[Path]:
    return (path for path in folder.rglob("*") if path.is_file())


# --- Both -----------------------------------------------------------------------------------------


def check(source: Source, found: str) -> None:
    if found != source.fingerprint:
        raise DownloadProblem(
            f"{source.key}: the files aren't the expected ones (checksum {found[:12]}...). "
            f"Look at {source.page}."
        )


def get(source: Source, raw: Path) -> Path:
    """The folder with the unpacked photos. Does nothing when they are there already."""
    folder = raw / source.key
    done = folder / "complete"
    if not done.is_file():
        fetch = {BDFD9.key: fetch_bdfd9, FABRID.key: fetch_fabrid}[source.key]
        count = fetch(source, folder)
        done.write_text(f"{count} files from {source.page}\n", encoding="utf-8")
    return folder / "photos"
