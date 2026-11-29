#!/usr/bin/env python3
"""Pure Python logic for operator-paced tally collection (tally2).
Strictly NO cv2, mediapipe, or camera dependencies.
"""
from collections import defaultdict

from tally_logic import (
    PHASE_GET_READY,
    PHASE_HOLD,
    PHASE_RELAX,
    PHASE_SETTLE,
    ScheduledTrial,
    build_schedule,
    debounce_sim,
    debounce_sim_multi,
    normalize_row,
    score_trials,
    summarize,
)

DEFAULT_TARGETS = (
    "Open_Palm",
    "Closed_Fist",
    "Thumb_Up",
    "Thumb_Down",
    "Victory",
    "Pointing_Up",
    "ILoveYou",
    "REST",
)

DEFAULT_TARGETS_TALLY2 = DEFAULT_TARGETS

CAPTIONS = {
    "Open_Palm": "all five fingers spread, palm toward camera",
    "Closed_Fist": "fist toward camera",
    "Thumb_Up": "fist, thumb straight up",
    "Thumb_Down": "fist, thumb straight down",
    "Victory": "index + middle in a V, palm toward camera",
    "Pointing_Up": "index finger up, other fingers curled",
    "ILoveYou": "thumb, index and pinky extended; middle and ring curled; palm toward camera",
    "REST": "ordinary activity: type, reach for a drink, touch your face",
}

VALID_TARGETS = tuple(CAPTIONS.keys())

PHASE_DURATIONS_TALLY2 = {
    PHASE_SETTLE: 0.6,
    PHASE_HOLD: 2.5,
    PHASE_RELAX: 0.8,
}


def hand_visibility_summary(rows):
    """Computes hand visibility per target during the HOLD phase.

    Returns dict mapping target -> dict:
      'total_trials': int,
      'visible_trials': int (trials where >=50% of HOLD frames had hand present, i.e. state != NO_HAND),
      'visibility_pct': float [0.0, 1.0],
      'trials': dict mapping trial_num -> fraction of HOLD frames with hand present.
    """
    by_trial_hold = defaultdict(list)
    trial_target = {}

    for raw in rows:
        ts_ms, trial, target, phase, state, label, score = normalize_row(raw)
        trial_target[trial] = target
        if phase == PHASE_HOLD:
            by_trial_hold[trial].append(state != "NO_HAND")

    visibility = {}
    for target in sorted(set(trial_target.values())):
        trials_for_target = [tr for tr, tgt in trial_target.items() if tgt == target]
        visible_count = 0
        per_trial = {}

        for tr in trials_for_target:
            frames = by_trial_hold.get(tr, [])
            if not frames:
                frac = 0.0
            else:
                frac = sum(frames) / len(frames)
            per_trial[tr] = frac
            if frac >= 0.50:
                visible_count += 1

        total = len(trials_for_target)
        visibility[target] = {
            "total_trials": total,
            "visible_trials": visible_count,
            "visibility_pct": (visible_count / total) if total > 0 else 0.0,
            "trials": per_trial,
        }

    return visibility
