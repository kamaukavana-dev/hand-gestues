#!/usr/bin/env python3
"""Unit tests for safe_close.py.
Tests normal close, close that raises, timeout on blocking close, and KeyboardInterrupt survival.
"""
import io
import sys
import threading
import time
import unittest

from safe_close import safe_close


class TestSafeClose(unittest.TestCase):
    def test_normal_close(self):
        """Normal close calls obj.close() and returns True."""
        closed = []

        class NormalObj:
            def close(self):
                closed.append(True)

        obj = NormalObj()
        result = safe_close(obj, timeout_s=1.0)
        self.assertTrue(result)
        self.assertEqual(closed, [True])

    def test_close_that_raises(self):
        """Exceptions from close() are caught and printed, returning True."""
        class RaisingObj:
            def close(self):
                raise RuntimeError("Hardware disconnect failure")

        obj = RaisingObj()
        stderr_capture = io.StringIO()
        old_stderr = sys.stderr
        sys.stderr = stderr_capture
        try:
            result = safe_close(obj, timeout_s=1.0)
        finally:
            sys.stderr = old_stderr

        self.assertTrue(result)
        output = stderr_capture.getvalue()
        self.assertIn("WARNING: close() raised exception", output)
        self.assertIn("Hardware disconnect failure", output)

    def test_close_that_blocks_returns_false_within_timeout(self):
        """Close that blocks on an Event longer than timeout returns False within about the timeout."""
        block_event = threading.Event()

        class BlockingObj:
            def close(self):
                block_event.wait(5.0)

        obj = BlockingObj()
        stderr_capture = io.StringIO()
        old_stderr = sys.stderr
        sys.stderr = stderr_capture
        try:
            t0 = time.monotonic()
            result = safe_close(obj, timeout_s=0.2)
            elapsed = time.monotonic() - t0
        finally:
            sys.stderr = old_stderr
            block_event.set()

        self.assertFalse(result)
        self.assertLess(elapsed, 0.6, f"Should return within ~0.2s, took {elapsed:.2f}s")
        self.assertGreaterEqual(elapsed, 0.18, f"Should wait for at least ~0.2s timeout, took {elapsed:.2f}s")
        output = stderr_capture.getvalue()
        self.assertIn("WARNING: close() did not finish in 0.2s", output)

    def test_keyboard_interrupt_path(self):
        """Survives KeyboardInterrupt during thread.join() without crashing."""
        class SlowObj:
            def __init__(self):
                self.closed = False
            def close(self):
                time.sleep(0.05)
                self.closed = True

        obj = SlowObj()
        # Mock Thread.join to raise KeyboardInterrupt on first call
        orig_join = threading.Thread.join
        interrupted = [False]

        def fake_join(self, timeout=None):
            if not interrupted[0]:
                interrupted[0] = True
                raise KeyboardInterrupt
            return orig_join(self, timeout=timeout)

        threading.Thread.join = fake_join
        try:
            result = safe_close(obj, timeout_s=1.0)
        finally:
            threading.Thread.join = orig_join

        self.assertTrue(interrupted[0], "KeyboardInterrupt must have been triggered")
        self.assertTrue(result, "safe_close should return True after surviving KeyboardInterrupt")
        self.assertTrue(obj.closed, "obj.close() should have completed")

    def test_none_or_missing_close(self):
        """None or object without close() returns True immediately."""
        self.assertTrue(safe_close(None))
        self.assertTrue(safe_close(object()))


if __name__ == "__main__":
    unittest.main()
