#!/usr/bin/env python3
"""Operator-paced live ground-truth tally collection tool with on-screen HUD (tally2).
Pacing: GET_READY waits for SPACE key, then SETTLE 0.6s, HOLD 2.5s, RELAX 0.8s.
Key bindings: SPACE = start trial, 's' = skip trial, 'q'/Esc = quit.

NO camera frame writes, NO OS actions, NO input injection, NO network calls.
"""
import argparse
import collections
import os
import sys
import time

import cv2
import mediapipe as mp
import psutil

from capture import CameraStream
from gesture_logic import MonotonicMs, RateLimiter, classify
from preview_logic import HAND_CONNECTIONS, clipped, to_pixel
from safe_close import safe_close
from tally2_logic import (
    CAPTIONS,
    DEFAULT_TARGETS,
    PHASE_DURATIONS_TALLY2,
    VALID_TARGETS,
    hand_visibility_summary,
)
from tally_logic import (
    PHASE_GET_READY,
    PHASE_HOLD,
    PHASE_RELAX,
    PHASE_SETTLE,
    build_schedule,
    debounce_sim_multi,
    summarize,
)

MODEL_PATH = "models/gesture_recognizer.task"
ALLOWED_LOG_DIR = os.path.realpath(os.path.expanduser("~/hand-gestures/logs"))

# Drawing constants
_GREEN = (0, 255, 0)
_RED = (0, 0, 255)
_WHITE = (255, 255, 255)
_YELLOW = (0, 220, 220)
_CYAN = (255, 255, 0)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_GUIDE_MARGIN = 0.05


def validate_log_csv(csv_path_str):
    if not csv_path_str:
        return None
    abs_path = os.path.realpath(os.path.expanduser(csv_path_str))
    try:
        common = os.path.commonpath([abs_path, ALLOWED_LOG_DIR])
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Path must be located inside {ALLOWED_LOG_DIR}: {csv_path_str}"
        )
    if common != ALLOWED_LOG_DIR or abs_path == ALLOWED_LOG_DIR:
        raise argparse.ArgumentTypeError(
            f"Path must be located inside {ALLOWED_LOG_DIR}: {csv_path_str}"
        )
    return abs_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Operator-paced ground-truth gesture collection with live overlay."
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=6,
        help="Number of trials per target (default: 6)",
    )
    parser.add_argument(
        "--max-fps",
        type=float,
        default=15.0,
        help="Maximum recognition inferences per second (default: 15)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for deterministic trial shuffle (optional)",
    )
    parser.add_argument(
        "--targets",
        type=str,
        default=",".join(DEFAULT_TARGETS),
        help=f"Comma-separated target list (default: {','.join(DEFAULT_TARGETS)})",
    )
    parser.add_argument(
        "--out",
        type=validate_log_csv,
        default=os.path.join(ALLOWED_LOG_DIR, "tally2.csv"),
        help="Output CSV log file (default: logs/tally2.csv, must be inside ~/hand-gestures/logs/)",
    )
    parser.add_argument(
        "--landmarks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record normalized landmark coordinates (default: on)",
    )
    mirror_group = parser.add_mutually_exclusive_group()
    mirror_group.add_argument(
        "--mirror",
        dest="mirror",
        action="store_true",
        default=True,
        help="Mirror display horizontally (default: on)",
    )
    mirror_group.add_argument(
        "--no-mirror",
        dest="mirror",
        action="store_false",
        help="Disable horizontal mirror",
    )
    args = parser.parse_args(argv)

    # Fail fast if an unknown target name is specified
    parsed_targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    invalid_targets = [t for t in parsed_targets if t not in VALID_TARGETS]
    if invalid_targets:
        valid_names_str = ", ".join(DEFAULT_TARGETS)
        parser.error(
            f"Unknown target(s): {', '.join(invalid_targets)}. Valid target names are: {valid_names_str}"
        )
    args.target_list = parsed_targets
    return args


def extract_landmarks(result):
    """Extracts 21 normalized landmarks as comma-separated coordinates:
    x0,y0,z0..x20,y20,z20. Empty fields if no hand detected.
    """
    hand_landmarks = getattr(result, "hand_landmarks", None)
    if not hand_landmarks or len(hand_landmarks) == 0 or len(hand_landmarks[0]) < 21:
        return ",".join([""] * 63)

    coords = []
    for lm in hand_landmarks[0][:21]:
        coords.extend([f"{lm.x:.5f}", f"{lm.y:.5f}", f"{lm.z:.5f}"])
    return ",".join(coords)


def _draw_overlay(display, w, h, trial_num, total_trials, target, phase,
                  seconds_left, state, label, score, landmarks, mirror, is_clipped):
    """Draws top banner, pose caption, skeleton, no-hand banner, and bottom HUD."""
    # 1. 5% Guide rectangle
    margin_px = int(_GUIDE_MARGIN * min(w, h))
    cv2.rectangle(
        display,
        (margin_px, margin_px),
        (w - 1 - margin_px, h - 1 - margin_px),
        _YELLOW,
        1,
    )

    # 2. Top Banner: "[k/N] target PHASE seconds-left"
    if phase == PHASE_GET_READY:
        banner = f"[{trial_num}/{total_trials}] {target} {phase} (SPACE to start, 's' to skip)"
    else:
        banner = f"[{trial_num}/{total_trials}] {target} {phase} {seconds_left:.1f}s"

    cv2.putText(display, banner, (12, 28), _FONT, 0.65, _CYAN, 2, cv2.LINE_AA)

    # 3. Caption during GET_READY
    if phase == PHASE_GET_READY:
        cap_text = CAPTIONS.get(target, "")
        if cap_text:
            cv2.putText(display, f"Pose: {cap_text}", (12, 54), _FONT, 0.48, _WHITE, 1, cv2.LINE_AA)

    # 4. Skeleton or NO HAND banner
    if state == "NO_HAND":
        # Red "NO HAND" banner across upper-middle
        cv2.putText(display, "NO HAND DETECTED", (int(w * 0.28), int(h * 0.45)),
                    _FONT, 0.85, _RED, 2, cv2.LINE_AA)
    elif landmarks:
        color = _RED if is_clipped else _GREEN
        for a, b in HAND_CONNECTIONS:
            pa = to_pixel(landmarks[a].x, landmarks[a].y, w, h, mirror)
            pb = to_pixel(landmarks[b].x, landmarks[b].y, w, h, mirror)
            cv2.line(display, pa, pb, color, 1, cv2.LINE_AA)
        for lm in landmarks:
            pt = to_pixel(lm.x, lm.y, w, h, mirror)
            cv2.circle(display, pt, 3, color, -1, cv2.LINE_AA)

    # 5. Bottom-left label + score
    if state == "GESTURE":
        bot_text = f"Det: {label} ({score:.2f})"
        bot_color = _GREEN
    elif state == "NONE":
        bot_text = "Det: None (Hand detected, no gesture)"
        bot_color = _YELLOW
    else:
        bot_text = "Det: NO_HAND"
        bot_color = _RED

    cv2.putText(display, bot_text, (12, h - 16), _FONT, 0.55, bot_color, 1, cv2.LINE_AA)


def print_summary_tables(recorded_rows, phase_infer_times, total_duration, total_frames, proc):
    """Prints summarize(), hand visibility, debounce_sim tables, and cost telemetry."""
    print("\n" + "=" * 70)
    print("OPERATOR-PACED TALLY2 SUMMARY")
    print("=" * 70)

    if not recorded_rows:
        print("No scored frames recorded.")
        return

    summary = summarize(recorded_rows)
    targets = summary["targets"]

    print("\n--- TARGET RECALL & PASS RATES ---")
    headers = ["Target", "Trials", "Rec@0.5", "Pass@0.5", "Rec@0.7", "Pass@0.7", "Rec@0.9", "Pass@0.9"]
    row_fmt = "{:<14} | {:>6} | {:>7} | {:>8} | {:>7} | {:>8} | {:>7} | {:>8}"
    print(row_fmt.format(*headers))
    print("-" * 75)

    for tgt, data in targets.items():
        tr = data["trials"]
        thrs = data["thresholds"]
        r5 = f"{thrs[0.5]['mean_recall']*100:.1f}%" if 0.5 in thrs else "-"
        p5 = f"{thrs[0.5]['pass_rate']*100:.1f}%" if 0.5 in thrs else "-"
        r7 = f"{thrs[0.7]['mean_recall']*100:.1f}%" if 0.7 in thrs else "-"
        p7 = f"{thrs[0.7]['pass_rate']*100:.1f}%" if 0.7 in thrs else "-"
        r9 = f"{thrs[0.9]['mean_recall']*100:.1f}%" if 0.9 in thrs else "-"
        p9 = f"{thrs[0.9]['pass_rate']*100:.1f}%" if 0.9 in thrs else "-"
        print(row_fmt.format(tgt, tr, r5, p5, r7, p7, r9, p9))

    print("\n--- HOLD PHASE HAND VISIBILITY (>=50% frames) ---")
    vis = hand_visibility_summary(recorded_rows)
    vis_fmt = "{:<14} | {:>14} | {:>14}"
    print(vis_fmt.format("Target", "Visible Trials", "Visibility (%)"))
    print("-" * 46)
    for tgt, vdata in vis.items():
        tot = vdata["total_trials"]
        vis_tr = vdata["visible_trials"]
        pct = vdata["visibility_pct"] * 100.0
        print(vis_fmt.format(tgt, f"{vis_tr}/{tot}", f"{pct:.1f}%"))

    print("\n--- REST EMISSIONS ---")
    em_parts = [f"thr={thr}: {cnt} frames" for thr, cnt in sorted(summary["rest_emissions"].items())]
    print(", ".join(em_parts))

    print("\n--- CONFUSION MATRIX (HOLD PHASE) ---")
    labels = summary["all_predicted_labels"]
    cm = summary["confusion_matrix"]
    cm_header = "{:<14} | " + " | ".join(f"{lb:>10}" for lb in labels)
    print(cm_header.format("Target \\ Pred"))
    print("-" * (17 + 13 * len(labels)))
    for tgt in targets.keys():
        counts = [f"{cm[tgt].get(lb, 0):>10}" for lb in labels]
        print(f"{tgt:<14} | " + " | ".join(counts))

    print("\n--- DEBOUNCE SIMULATION (thr=0.6) ---")
    deb_results = debounce_sim_multi(recorded_rows, thr=0.6)
    deb_header = "{:<8} | {:<12} | {:<12} | {:<12}"
    print(deb_header.format("Hold (ms)", "True Pos (%)", "Confusion", "REST Fires"))
    print("-" * 52)
    for res in deb_results:
        tp_str = f"{res['target_fired']}/{res['non_rest_trials']} ({res['target_fired_pct']*100:.1f}%)"
        print(
            deb_header.format(
                f"{res['hold_ms']}ms",
                tp_str,
                str(res["wrong_gesture_fired"]),
                str(res["rest_fires"]),
            )
        )

    print("\n--- COST TELEMETRY ---")
    det_fps = total_frames / total_duration if total_duration > 0 else 0.0
    print(f"Total time            : {total_duration:.2f} s")
    print(f"Total processed frames: {total_frames}")
    print(f"Achieved detection FPS: {det_fps:.2f}")
    print("Mean infer_ms per phase:")
    for ph in [PHASE_GET_READY, PHASE_SETTLE, PHASE_HOLD, PHASE_RELAX]:
        times = phase_infer_times.get(ph, [])
        m_time = (sum(times) / len(times)) if times else 0.0
        print(f"  {ph:<10}: {m_time:.2f} ms ({len(times)} frames)")

    if proc is not None:
        cpu_pct = proc.cpu_percent(interval=None)
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        print(f"Process CPU%          : {cpu_pct:.1f}%")
        print(f"Process RSS           : {rss_mb:.2f} MB")
    print("=" * 70)


def run_tally(stream, recognizer, schedule, args, show_fn, clock=time.monotonic, csv_out=None):
    """Testable tally execution loop.

    Parameters:
      stream: CameraStream instance
      recognizer: GestureRecognizer instance
      schedule: list of ScheduledTrial
      args: argparse.Namespace
      show_fn: callable(frame_bgr) -> int key code
      clock: callable() -> float monotonic seconds
      csv_out: optional open file-like object for writing CSV rows

    Returns:
      (exit_reason, recorded_rows, phase_infer_times, total_frames, elapsed_seconds)
    """
    total_trials = len(schedule)
    limiter = RateLimiter(max_fps=args.max_fps)
    mono_ms = MonotonicMs()

    recorded_rows = []
    phase_infer_times = collections.defaultdict(list)
    total_frames = 0
    t_start = clock()
    last_frame_ts = None

    for trial_item in schedule:
        trial_num = trial_item.trial
        target = trial_item.target

        # Phase 1: GET_READY — indefinite until SPACE key (32)
        # 's' skips trial; 'q'/27 quits
        skip_trial = False

        while True:
            if stream.fatal_error:
                return ("fatal_camera", recorded_rows, phase_infer_times, total_frames, clock() - t_start)

            latest = stream.get_latest()
            if latest is None:
                time.sleep(0.005)
                continue

            frame_bgr, frame_ts = latest
            if last_frame_ts is not None and frame_ts == last_frame_ts:
                time.sleep(0.005)
                continue

            if not limiter.allow():
                last_frame_ts = frame_ts
                continue

            last_frame_ts = frame_ts

            h, w = frame_bgr.shape[:2]
            rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            ts_ms = mono_ms.next(frame_ts)

            t0 = clock()
            result = recognizer.recognize_for_video(mp_image, ts_ms)
            infer_ms = (clock() - t0) * 1000.0

            state, label, score, handedness = classify(result)
            phase_infer_times[PHASE_GET_READY].append(infer_ms)
            total_frames += 1

            # Log GET_READY row to CSV if open (not included in scored rows)
            if csv_out is not None:
                row_prefix = (
                    f"{ts_ms},{trial_num},{target},{PHASE_GET_READY},"
                    f"{state},{label},{score:.4f},{handedness},{infer_ms:.2f}"
                )
                if args.landmarks:
                    lm_str = extract_landmarks(result)
                    csv_out.write(f"{row_prefix},{lm_str}\n")
                else:
                    csv_out.write(f"{row_prefix}\n")

            landmarks = result.hand_landmarks[0] if result.hand_landmarks else None
            is_clipped = clipped(landmarks) if landmarks else False

            # Display frame is ALWAYS a copy
            display = frame_bgr.copy()
            if args.mirror:
                display = cv2.flip(display, 1)

            _draw_overlay(
                display=display,
                w=w,
                h=h,
                trial_num=trial_num,
                total_trials=total_trials,
                target=target,
                phase=PHASE_GET_READY,
                seconds_left=0.0,
                state=state,
                label=label,
                score=score,
                landmarks=landmarks,
                mirror=args.mirror,
                is_clipped=is_clipped,
            )

            key = show_fn(display)
            if key == ord("q") or key == 27:
                return ("user_quit", recorded_rows, phase_infer_times, total_frames, clock() - t_start)
            elif key == ord("s"):
                skip_trial = True
                break
            elif key == 32:  # SPACE bar
                break

        if skip_trial:
            continue

        # Timed phases: SETTLE, HOLD, RELAX
        timed_phases = [
            (PHASE_SETTLE, PHASE_DURATIONS_TALLY2[PHASE_SETTLE]),
            (PHASE_HOLD, PHASE_DURATIONS_TALLY2[PHASE_HOLD]),
            (PHASE_RELAX, PHASE_DURATIONS_TALLY2[PHASE_RELAX]),
        ]

        for phase_name, duration in timed_phases:
            phase_start = clock()

            while clock() - phase_start < duration:
                if stream.fatal_error:
                    return ("fatal_camera", recorded_rows, phase_infer_times, total_frames, clock() - t_start)

                latest = stream.get_latest()
                if latest is None:
                    time.sleep(0.005)
                    continue

                frame_bgr, frame_ts = latest
                if last_frame_ts is not None and frame_ts == last_frame_ts:
                    time.sleep(0.005)
                    continue

                if not limiter.allow():
                    last_frame_ts = frame_ts
                    continue

                last_frame_ts = frame_ts

                h, w = frame_bgr.shape[:2]
                rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                ts_ms = mono_ms.next(frame_ts)

                t0 = clock()
                result = recognizer.recognize_for_video(mp_image, ts_ms)
                infer_ms = (clock() - t0) * 1000.0

                state, label, score, handedness = classify(result)

                # Scored rows only include HOLD phase rows for summarize/score_trials
                recorded_rows.append(
                    (ts_ms, trial_num, target, phase_name, state, label, score)
                )
                phase_infer_times[phase_name].append(infer_ms)
                total_frames += 1

                if csv_out is not None:
                    row_prefix = (
                        f"{ts_ms},{trial_num},{target},{phase_name},"
                        f"{state},{label},{score:.4f},{handedness},{infer_ms:.2f}"
                    )
                    if args.landmarks:
                        lm_str = extract_landmarks(result)
                        csv_out.write(f"{row_prefix},{lm_str}\n")
                    else:
                        csv_out.write(f"{row_prefix}\n")

                landmarks = result.hand_landmarks[0] if result.hand_landmarks else None
                is_clipped = clipped(landmarks) if landmarks else False

                display = frame_bgr.copy()
                if args.mirror:
                    display = cv2.flip(display, 1)

                seconds_left = max(0.0, duration - (clock() - phase_start))
                _draw_overlay(
                    display=display,
                    w=w,
                    h=h,
                    trial_num=trial_num,
                    total_trials=total_trials,
                    target=target,
                    phase=phase_name,
                    seconds_left=seconds_left,
                    state=state,
                    label=label,
                    score=score,
                    landmarks=landmarks,
                    mirror=args.mirror,
                    is_clipped=is_clipped,
                )

                key = show_fn(display)
                if key == ord("q") or key == 27:
                    return ("user_quit", recorded_rows, phase_infer_times, total_frames, clock() - t_start)
                elif key == ord("s"):
                    # Skip rest of trial
                    skip_trial = True
                    break

            if skip_trial:
                break

    return ("completed", recorded_rows, phase_infer_times, total_frames, clock() - t_start)


def build_default_recognizer(model_path):
    BaseOptions = mp.tasks.BaseOptions
    GestureRecognizer = mp.tasks.vision.GestureRecognizer
    GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
    )
    return GestureRecognizer.create_from_options(options)


def main(argv=None, cap_factory=None, recognizer_factory=None, show_fn=None, clock=time.monotonic):
    args = parse_args(argv)

    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        MODEL_PATH,
    )
    if not os.path.isfile(model_path) and recognizer_factory is None:
        sys.stderr.write(f"Error: model file not found at {model_path}\n")
        sys.exit(1)

    targets = args.target_list
    schedule = build_schedule(targets=targets, trials=args.trials, seed=args.seed)

    csv_file = None
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        csv_file = open(args.out, "w", buffering=1)
        base_cols = "ts_ms,trial,target,phase,state,label,score,handedness,infer_ms"
        if args.landmarks:
            lm_cols = [f"{coord}{i}" for i in range(21) for coord in ("x", "y", "z")]
            csv_file.write(f"{base_cols},{','.join(lm_cols)}\n")
        else:
            csv_file.write(f"{base_cols}\n")

    proc = psutil.Process()
    proc.cpu_percent(interval=None)

    if recognizer_factory:
        recognizer = recognizer_factory()
    else:
        recognizer = build_default_recognizer(model_path)

    if show_fn is None:
        def default_show(frame):
            cv2.imshow("Tally 2 - Operator Paced", frame)
            return cv2.waitKey(1) & 0xFF
        active_show_fn = default_show
    else:
        active_show_fn = show_fn

    recorded_rows = []
    phase_infer_times = collections.defaultdict(list)
    total_frames = 0
    total_duration = 0.0

    try:
        with CameraStream(cv_threads=1, cap_factory=cap_factory) as stream:
            exit_reason, recorded_rows, phase_infer_times, total_frames, total_duration = run_tally(
                stream=stream,
                recognizer=recognizer,
                schedule=schedule,
                args=args,
                show_fn=active_show_fn,
                clock=clock,
                csv_out=csv_file,
            )
            print(f"Tally exit reason: {exit_reason}")
    except KeyboardInterrupt:
        print("\nTally interrupted by user.")
    finally:
        safe_close(recognizer)
        if show_fn is None:
            cv2.destroyAllWindows()
        if csv_file is not None:
            try:
                csv_file.close()
            except Exception:
                pass

        print_summary_tables(
            recorded_rows, phase_infer_times, total_duration, total_frames, proc
        )


if __name__ == "__main__":
    main()
