#!/usr/bin/env python3
"""Safe object closure with timeout and exception containment.

Guarantees close() does not hang the process or leak unhandled exceptions.
"""
import sys
import threading
import time


def safe_close(obj, timeout_s=3.0) -> bool:
    """Safely closes *obj* by invoking obj.close() in a daemon thread.

    - Joins the closure thread with timeout_s.
    - Survives KeyboardInterrupt during the join without crashing.
    - Any exception raised inside obj.close() is printed, not raised.
    - If obj.close() does not finish within timeout_s, prints:
        "WARNING: close() did not finish in {timeout_s}s"
      and returns False.
    - Returns True if obj.close() finished (including when close() raised an exception).
    """
    if obj is None or not hasattr(obj, "close"):
        return True

    exc_info = []

    def _worker():
        try:
            obj.close()
        except Exception as e:
            exc_info.append(e)

    thread = threading.Thread(target=_worker, daemon=True, name="SafeCloseWorker")
    thread.start()

    start_t = time.monotonic()
    remaining = float(timeout_s)

    while remaining > 0 and thread.is_alive():
        try:
            thread.join(timeout=min(remaining, 0.1))
        except KeyboardInterrupt:
            # Survive KeyboardInterrupt and continue attempting join for remainder of timeout
            pass
        remaining = timeout_s - (time.monotonic() - start_t)

    if thread.is_alive():
        print(f"WARNING: close() did not finish in {timeout_s}s", file=sys.stderr)
        return False

    if exc_info:
        print(f"WARNING: close() raised exception: {exc_info[0]}", file=sys.stderr)

    return True
