"""Small rotating local log for application failures and Python warnings."""

import logging
from logging.handlers import RotatingFileHandler
import os

from paperqa_ui.config import ROOT


class RedactingFormatter(logging.Formatter):
    def format(self, record):
        value = super().format(record)
        for name in ("OPENAI_API_KEY", "SEMANTIC_SCHOLAR_API_KEY"):
            secret = os.getenv(name)
            if secret:
                value = value.replace(secret, "[redacted]")
        return value


def configure_runtime_logging():
    path = ROOT / "data/logs/runtime.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.captureWarnings(True)
    for name in ("paperqa_ui", "py.warnings"):
        logger = logging.getLogger(name)
        if not any(getattr(handler, "baseFilename", None) == str(path) for handler in logger.handlers):
            handler = RotatingFileHandler(path, maxBytes=1024 * 1024, backupCount=2, encoding="utf-8")
            handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return path
