"""
Centralised logging setup. Every module calls get_logger(__name__) to obtain
a logger that writes simultaneously to the console AND a timestamped log file.

"""

import logging
import os
from datetime import datetime

# ── Log file path ──────────────────────────────────────────────────────────────
LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"
LOGS_DIR = os.path.join(os.getcwd(), "logs")
os.makedirs(LOGS_DIR, exist_ok=True)
LOG_FILE_PATH = os.path.join(LOGS_DIR, LOG_FILE)

# Shared formatter used by all handlers
_FORMATTER = logging.Formatter(
    "[%(asctime)s] %(levelname)-8s %(name)s:%(lineno)d — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger with a file handler and a console handler.

    Calling this multiple times with the same name is safe — handlers are
    added only once thanks to the early-return guard.
    """
    logger = logging.getLogger(name)

    # Guard: if handlers already attached, don't add duplicates
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # ── File handler (INFO and above → log file) ───────────────────────────
    file_handler = logging.FileHandler(LOG_FILE_PATH)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(_FORMATTER)

    # ── Console handler (DEBUG and above → stdout for developer visibility) ─
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(_FORMATTER)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # Prevent log records from bubbling up to the root logger (avoids duplicates)
    logger.propagate = False

    return logger
