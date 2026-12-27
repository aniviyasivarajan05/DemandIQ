"""Console logging for the demandiq package."""

import logging


def configure_logging(level: str = "INFO") -> None:
    """Send demandiq logs to stderr. Safe to call more than once."""
    logger = logging.getLogger("demandiq")
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        logger.addHandler(handler)
