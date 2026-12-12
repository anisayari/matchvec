"""Utilities for logging."""
from functools import wraps
import logging
import time

logger = logging.getLogger(__name__)


def timeit(method):
    """Report elapsed time without changing application-wide logging."""
    @wraps(method)
    def timed(*args, **kw):
        start = time.perf_counter()
        try:
            return method(*args, **kw)
        finally:
            logger.debug("%s %.3f sec", method.__name__, time.perf_counter() - start)

    return timed
