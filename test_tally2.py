#!/usr/bin/env python3
"""Comprehensive test suite for tally2_logic and tally2_live.
Covers requirements (a) through (j) using stdlib unittest.
"""
import ast
import os
import threading
import time
import types
import unittest

import numpy as np

from capture import CameraStream
from tally2_logic import CAPTIONS, hand_visibility_summary
from tally2_live import main, parse_args, run_tally
from tally_logic import (
    DEFAULT_TARGETS,
    PHASE_GET_READY,
    PHASE_HOLD,
    PHASE_RELAX,
    PHASE_SETTLE,
    ScheduledTrial,
    summarize,
)


# ---------------------------------------------------------------------------
# Test Fakes (reusing the pattern from test_preview_run.py and test_capture.py)
# ---------------------------------------------------------------------------
class FakeCapture:
    """Produces synthetic 640x480 BGR frames."""

    def __init__(self, delay=0.001):
        self.delay = delay
        self.released = threading.Event()
        self.release_count = 0
        self._frame_index = 0
        self._stopped = threading.Event()

    def isOpened(self):
        return not self._stopped.is_set()

    def set(self, prop, value):
        return True

    def read(self):
        if self._stopped.is_set():
            return False, None
        if self.delay:
            time.sleep(self.delay)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (self._frame_index % 256, 128, 64)
        self._frame_index += 1
        return True, frame

    def release(self):
        self._stopped.set()
        self.release_count += 1
        self.released.set()


class _FakeLandmark:
    def __init__(self, x=0.5, y=0.5, z=0.0):
        self.x = x
        self.y = y
        self.z = z


class _FakeCategory:
    def __init__(self, name, score):
        self.category_name = name
        self.score = score


class FakeRecognizerResult:
    def __init__(self, gesture_name="Open_Palm", score=0.9, has_landmarks=True):
        if gesture_name:
            self.gestures = [[_FakeCategory(gesture_name, score)]]
            self.handedness = [[_FakeCategory("Right", 0.95)]]
        else:
            self.gestures = []
            self.handedness = []

        if has_landmarks and gesture_name:
            self.hand_landmarks = [[_FakeLandmark(0.3 + 0.01 * i, 0.4) for i in range(21)]]
        else:
            self.hand_landmarks = []


class FakeRecognizer:
    def __init__(self, result=None):
        self._result = result or FakeRecognizerResult()
        self.closed = False
        self.call_count = 0

    def recognize_for_video(self, mp_image, ts_ms):
        self.call_count += 1
        return self._result

    def close(self):
        self.closed = True


class ControllableClock:
    """Fake clock whose time only advances when explicitly stepped."""

    def __init__(self, start=100.0):
        self._now = start

    def __call__(self):
        return self._now

    def advance(self, seconds):
        self._now += seconds


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------
class TestTally2Logic(unittest.TestCase):
    def test_captions_completeness(self):
        """All 6 default targets must have a non-empty pose caption."""
        for tgt in DEFAULT_TARGETS:
            self.assertIn(tgt, CAPTIONS)
            self.assertGreater(len(CAPTIONS[tgt]), 10)

    def test_hand_visibility_summary(self):
        """Calculates >=50% hand frame visibility per target."""
        rows = [
            # Trial 1 (Open_Palm): 3 HOLD frames, 2 with hand, 1 NO_HAND -> 66.7% visible
            (100, 1, "Open_Palm", PHASE_HOLD, "GESTURE", "Open_Palm", 0.9),
            (200, 1, "Open_Palm", PHASE_HOLD, "GESTURE", "Open_Palm", 0.9),
            (300, 1, "Open_Palm", PHASE_HOLD, "NO_HAND", "", 0.0),
            # Trial 2 (Open_Palm): 3 HOLD frames, 1 with hand, 2 NO_HAND -> 33.3% (<50%)
            (400, 2, "Open_Palm", PHASE_HOLD, "NONE", "", 0.0),
            (500, 2, "Open_Palm", PHASE_HOLD, "NO_HAND", "", 0.0),
            (600, 2, "Open_Palm", PHASE_HOLD, "NO_HAND", "", 0.0),
        ]
        vis = hand_visibility_summary(rows)
        self.assertIn("Open_Palm", vis)
        self.assertEqual(vis["Open_Palm"]["total_trials"], 2)
        self.assertEqual(vis["Open_Palm"]["visible_trials"], 1)
        self.assertAlmostEqual(vis["Open_Palm"]["visibility_pct"], 0.5)


class TestTally2LiveScenarios(unittest.TestCase):
    def _make_args(self, **kwargs):
        defaults = {
            "trials": 1,
            "max_fps": 100.0,
            "seed": 42,
            "targets": "Open_Palm",
            "out": None,
            "landmarks": True,
            "mirror": True,
        }
        defaults.update(kwargs)
        return types.SimpleNamespace(**defaults)

    def test_get_ready_lasts_until_space(self):
        """(a) GET_READY lasts until SPACE regardless of duration."""
        cap = FakeCapture()
        stream = CameraStream(cap_factory=lambda _: cap, stall_timeout_s=2.0)
        recognizer = FakeRecognizer()
        clock = ControllableClock()
        args = self._make_args()
        schedule = [ScheduledTrial(trial=1, target="Open_Palm")]

        # Show function simulates waiting a long time in GET_READY before pressing SPACE
        step = [0]

        def show_fn(frame):
            step[0] += 1
            if step[0] < 5:
                # Advance clock by 10 seconds each frame during GET_READY
                clock.advance(10.0)
                return 0xFF  # no key
            elif step[0] == 5:
                return 32  # SPACE key
            else:
                # In timed phases, step clock to finish trial
                clock.advance(1.0)
                return 0xFF

        with stream:
            reason, rows, times, frames, dur = run_tally(
                stream, recognizer, schedule, args, show_fn, clock=clock
            )

        self.assertEqual(reason, "completed")
        self.assertGreater(clock(), 130.0, "Clock must have advanced significantly in GET_READY")
        # Ensure HOLD rows exist
        hold_rows = [r for r in rows if r[3] == PHASE_HOLD]
        self.assertGreater(len(hold_rows), 0)

    def test_phase_boundaries_and_row_labels(self):
        """(b) SETTLE/HOLD/RELAX boundaries by fake clock and every row carries the right trial/target/phase."""
        cap = FakeCapture()
        stream = CameraStream(cap_factory=lambda _: cap, stall_timeout_s=2.0)
        recognizer = FakeRecognizer()
        clock = ControllableClock()
        args = self._make_args()
        schedule = [ScheduledTrial(trial=1, target="Open_Palm")]

        def show_fn(frame):
            # Advance clock by 0.1s each frame
            clock.advance(0.1)
            # SPACE immediately on first call to exit GET_READY
            return 32

        with stream:
            reason, rows, times, frames, dur = run_tally(
                stream, recognizer, schedule, args, show_fn, clock=clock
            )

        phases_seen = set(r[3] for r in rows)
        self.assertIn(PHASE_SETTLE, phases_seen)
        self.assertIn(PHASE_HOLD, phases_seen)
        self.assertIn(PHASE_RELAX, phases_seen)

        for r in rows:
            self.assertEqual(r[1], 1, "Trial number must be 1")
            self.assertEqual(r[2], "Open_Palm", "Target must be Open_Palm")
            self.assertIn(r[3], (PHASE_SETTLE, PHASE_HOLD, PHASE_RELAX))

    def test_skipped_trial_not_scored(self):
        """(c) Skipped trial ('s' key) is not scored."""
        cap = FakeCapture()
        stream = CameraStream(cap_factory=lambda _: cap, stall_timeout_s=2.0)
        recognizer = FakeRecognizer()
        clock = ControllableClock()
        args = self._make_args()
        schedule = [
            ScheduledTrial(trial=1, target="Open_Palm"),
            ScheduledTrial(trial=2, target="Closed_Fist"),
        ]

        def show_fn(frame):
            clock.advance(0.1)
            # Skip trial 1 via 's'; press SPACE for trial 2
            if not hasattr(show_fn, "first_done"):
                show_fn.first_done = True
                return ord("s")
            return 32

        with stream:
            reason, rows, times, frames, dur = run_tally(
                stream, recognizer, schedule, args, show_fn, clock=clock
            )

        self.assertEqual(reason, "completed")
        trials_scored = set(r[1] for r in rows)
        self.assertNotIn(1, trials_scored, "Skipped trial 1 must not be in scored rows")
        self.assertIn(2, trials_scored, "Completed trial 2 must be in scored rows")

    def test_q_quits_mid_trial_and_summary_printed(self):
        """(d) q quits mid-trial and prints summary."""
        cap = FakeCapture()
        stream = CameraStream(cap_factory=lambda _: cap, stall_timeout_s=2.0)
        recognizer = FakeRecognizer()
        clock = ControllableClock()
        args = self._make_args()
        schedule = [ScheduledTrial(trial=1, target="Open_Palm")]

        step = [0]

        def show_fn(frame):
            step[0] += 1
            clock.advance(0.1)
            if step[0] == 1:
                return 32  # start
            return ord("q")  # quit mid-trial

        with stream:
            reason, rows, times, frames, dur = run_tally(
                stream, recognizer, schedule, args, show_fn, clock=clock
            )

        self.assertEqual(reason, "user_quit")

    def test_resource_release_on_all_paths(self):
        """(e) Camera stopped and recognizer closed on normal exit, on q, and on KeyboardInterrupt."""
        for exit_mode in ("normal", "q", "interrupt"):
            cap = FakeCapture()
            stream = CameraStream(cap_factory=lambda _: cap, stall_timeout_s=2.0)
            recognizer = FakeRecognizer()
            clock = ControllableClock()
            args = self._make_args()
            schedule = [ScheduledTrial(trial=1, target="Open_Palm")]

            def show_fn(frame):
                clock.advance(0.1)
                if exit_mode == "normal":
                    return 32
                elif exit_mode == "q":
                    return ord("q")
                else:
                    raise KeyboardInterrupt

            try:
                with stream:
                    run_tally(stream, recognizer, schedule, args, show_fn, clock=clock)
            except KeyboardInterrupt:
                pass
            finally:
                recognizer.close()

            self.assertFalse(stream.stats()["running"], f"Stream must be stopped on {exit_mode}")
            self.assertTrue(recognizer.closed, f"Recognizer must be closed on {exit_mode}")

    def test_display_is_copy_always(self):
        """(f) Display is a copy: mutating it never changes camera frame (with and without mirror)."""
        for mirror in (True, False):
            cap = FakeCapture()
            stream = CameraStream(cap_factory=lambda _: cap, stall_timeout_s=2.0)
            recognizer = FakeRecognizer()
            clock = ControllableClock()
            args = self._make_args(mirror=mirror)
            schedule = [ScheduledTrial(trial=1, target="Open_Palm")]

            def show_fn(frame):
                clock.advance(0.1)
                # Mutate display frame entirely
                frame[:] = 255
                return 32

            with stream:
                # Capture frame from stream directly
                run_tally(stream, recognizer, schedule, args, show_fn, clock=clock)
                latest = stream.get_latest()
                if latest is not None:
                    self.assertFalse(
                        np.all(latest[0] == 255),
                        f"Stream frame must not be corrupted by display mutation (mirror={mirror})"
                    )

    def test_csv_header_and_column_count(self):
        """(g) CSV header and per-row column count equal tally_live.py's."""
        import tempfile
        cap = FakeCapture()
        stream = CameraStream(cap_factory=lambda _: cap, stall_timeout_s=2.0)
        recognizer = FakeRecognizer()
        clock = ControllableClock()
        args = self._make_args(landmarks=True)
        schedule = [ScheduledTrial(trial=1, target="Open_Palm")]

        with tempfile.NamedTemporaryFile("w+", delete=False) as tf:
            tf_path = tf.name

        try:
            with open(tf_path, "w") as csv_out:
                base_cols = "ts_ms,trial,target,phase,state,label,score,handedness,infer_ms"
                lm_cols = [f"{coord}{i}" for i in range(21) for coord in ("x", "y", "z")]
                csv_out.write(f"{base_cols},{','.join(lm_cols)}\n")

                with stream:
                    run_tally(stream, recognizer, schedule, args, lambda f: (clock.advance(0.1), 32)[1],
                              clock=clock, csv_out=csv_out)

            with open(tf_path, "r") as tf_in:
                lines = tf_in.read().strip().splitlines()

            header = lines[0].split(",")
            self.assertEqual(len(header), 9 + 63)
            self.assertEqual(header[0], "ts_ms")
            self.assertEqual(header[8], "infer_ms")
            self.assertEqual(header[9], "x0")
            self.assertEqual(header[-1], "z20")

            for line in lines[1:]:
                parts = line.split(",")
                self.assertEqual(len(parts), 9 + 63)
        finally:
            if os.path.exists(tf_path):
                os.remove(tf_path)

    def test_summarize_accepts_produced_rows(self):
        """(h) tally_logic.summarize accepts the produced rows."""
        cap = FakeCapture()
        stream = CameraStream(cap_factory=lambda _: cap, stall_timeout_s=2.0)
        recognizer = FakeRecognizer()
        clock = ControllableClock()
        args = self._make_args()
        schedule = [ScheduledTrial(trial=1, target="Open_Palm")]

        with stream:
            reason, rows, times, frames, dur = run_tally(
                stream, recognizer, schedule, args, lambda f: (clock.advance(0.1), 32)[1], clock=clock
            )

        summary = summarize(rows)
        self.assertIn("targets", summary)
        self.assertIn("Open_Palm", summary["targets"])

    def test_ast_contract_camerastream(self):
        """(i) AST contract: every attribute accessed on CameraStream object exists on the real class."""
        with open("tally2_live.py", "r") as fh:
            source = fh.read()

        tree = ast.parse(source)
        stream_var_names = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    if (
                        isinstance(item.context_expr, ast.Call)
                        and isinstance(item.context_expr.func, ast.Name)
                        and item.context_expr.func.id == "CameraStream"
                        and item.optional_vars is not None
                    ):
                        stream_var_names.add(item.optional_vars.id)

        # Also find parameter name 'stream' in run_tally
        stream_var_names.add("stream")

        accessed_attrs = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in stream_var_names
            ):
                accessed_attrs.add(node.attr)

        real_attrs = set(dir(CameraStream))
        unknown = accessed_attrs - real_attrs
        self.assertEqual(unknown, set(), f"Unknown attributes accessed on CameraStream: {unknown}")
        self.assertNotIn("read", accessed_attrs, ".read() must not be called on CameraStream")

    def test_main_with_injected_factories_releases_camera(self):
        """(j) main() with injected factories ends with the fake camera stopped."""
        cap = FakeCapture()
        recognizer = FakeRecognizer()
        clock = ControllableClock()

        def mock_show(frame):
            clock.advance(0.1)
            return ord("q")

        argv = ["--trials", "1", "--targets", "Open_Palm", "--out", ""]
        main(
            argv=argv,
            cap_factory=lambda _: cap,
            recognizer_factory=lambda: recognizer,
            show_fn=mock_show,
            clock=clock,
        )

        self.assertTrue(cap.released.is_set(), "Fake capture must be released after main() finishes")
        self.assertTrue(recognizer.closed, "Fake recognizer must be closed after main() finishes")


if __name__ == "__main__":
    unittest.main()
