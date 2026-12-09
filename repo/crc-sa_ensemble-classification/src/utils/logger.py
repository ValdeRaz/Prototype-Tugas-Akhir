import logging


def get_logger(file):
    logger = logging.getLogger("crc_sa")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    return logger
