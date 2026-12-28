"""The phone page's version number is a checksum of its files.

Phones keep the page and the model for use without internet. They fetch a new copy only when
sw.js changes, so a forgotten version number would leave old models on phones forever.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

VERSION = re.compile(r'const VERSION = "fabric-phone-(\w+)";')


def stamp(folder: Path, *, write: bool) -> bool:
    """True when the version number was right already."""
    worker = folder / "sw.js"
    text = worker.read_bytes().decode()
    digest = hashlib.sha256()
    # Sorted as text: Windows and Linux put paths with capital letters in a different order.
    files = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()}
    for name, path in sorted(files.items()):
        # The number itself is left out, or it would change its own checksum.
        content = VERSION.sub("", text).encode() if path == worker else path.read_bytes()
        digest.update(name.encode() + b"\0")
        digest.update(hashlib.sha256(content).digest())
    wanted = f'const VERSION = "fabric-phone-{digest.hexdigest()[:12]}";'
    fresh = wanted in text
    if write and not fresh:
        worker.write_bytes(VERSION.sub(wanted, text, count=1).encode())
    return fresh
