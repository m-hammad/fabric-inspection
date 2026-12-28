"""Logging: ids, counts and timings only. Never a photo's file name or a password."""

from __future__ import annotations

import logging
import re

SECRETS = (
    re.compile(r"(?i)((?:password|token|secret)\s*[=:]\s*)[^\s,;]+"),
    re.compile(r"(?i)(postgres(?:ql)?(?:\+\w+)?://[^:/\s]+:)[^@\s]+"),
)


class HideSecrets(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        hidden = message
        for pattern in SECRETS:
            hidden = pattern.sub(r"\1[hidden]", hidden)
        if hidden != message:
            record.msg, record.args = hidden, None
        return True


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(HideSecrets())
    logging.basicConfig(level=level.upper(), handlers=[handler], force=True)
    for name in ("alembic", "PIL", "python_multipart", "sqlalchemy.engine"):
        logging.getLogger(name).setLevel(logging.WARNING)
