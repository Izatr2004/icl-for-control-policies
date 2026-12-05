"""Share the existing host-wide software turn, returning opportunistic jobs to scheduling."""
from contextlib import contextmanager
import os
import signal

from camera_collect import render_capacity


@contextmanager
def camera_turn():
    limit = int(os.environ.get("ICL_BC_CAMERA_QUEUE_SECONDS", "0"))
    if not limit:
        with render_capacity():
            yield
        return

    def retry_later(signum, frame):
        # The launcher treats a deferred attempt as a chance to try hardware again.
        raise SystemExit(0)

    previous = signal.signal(signal.SIGALRM, retry_later)
    signal.alarm(limit)
    try:
        with render_capacity():
            signal.alarm(0)
            yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
