"""Yield an auxiliary render worker between episodes when shared CPU load rises."""
import os
import time


def defer_if_busy():
    limit=.75*len(os.sched_getaffinity(0))
    if os.getloadavg()[0]<=limit:
        return False
    # Give back any GPU reservation inherited from camera_run.sh before waiting.
    for fd in (5,9):
        try:
            path=os.readlink(f'/proc/self/fd/{fd}')
            if '/.local/teacher-' in path and path.endswith('.lock'):
                os.close(fd)
        except OSError:
            pass
    print(f'Yielding between blocks: load exceeds {limit:g}',flush=True)
    while os.getloadavg()[0]>limit:
        time.sleep(30)
    return True  # Scheduler will re-acquire the appropriate renderer.
