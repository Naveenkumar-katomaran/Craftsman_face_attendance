import logging
import os
import sys

BASE_DIR = os.getenv("BASE_DIR", os.getcwd())
LOG_DIR = os.getenv("LOG_DIR", os.path.join(BASE_DIR, "logs"))

os.makedirs(LOG_DIR, exist_ok=True)

def get_logger(name: str, logfile: str):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    log_path = os.path.join(LOG_DIR, logfile)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    # File handler
    fh = logging.FileHandler(log_path)
    fh.setFormatter(formatter)

    # Console handler (docker logs)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(fh)
        logger.addHandler(ch)

    return logger
