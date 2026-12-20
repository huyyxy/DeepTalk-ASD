"""Media-clock speaker selection shared by both Python demos."""

import math

from .turn_detector.utterance import TurnState


TURN_END_SILENCE_MS = 250
RECHECK_INTERVAL_SECONDS = 0.12
RECHECK_WINDOW_SECONDS = 0.36
ENTRY_SCORE = 0.5
STRONG_SCORE = 0.75
CHALLENGER_MIN = 0.2
IMMEDIATE_SWITCH_LEAD = 0.5
SWITCH_LEAD = 0.3
EXIT_CHECKS = 3
EVIDENCE_TIMEOUT = 0.85


class SpeakerRecheck:
    """Keep speech detection active even when no visible face qualifies."""

    def __init__(self):
        self._clear()

    def _clear(self):
        self.next_check = None
        self.primary = None
        self.pending = None
        self.misses = 0
        self.stable_since = None
        self.last_check = None
        self.enrollment_window = None

    def _select(self, scores, *, first, conflicts):
        winner = max(scores, key=scores.get, default=None)
        score = scores.get(winner, 0.0)
        current = scores.get(self.primary, 0.0)
        # Allow for rounding at the lead boundary (e.g. 0.7 - 0.4).
        lead = score - current + 1e-9
        if self.primary is None:
            # Only the first check of a confirmed turn can use a weak positive.
            onset = first and winner not in conflicts
            qualifies = score > 0 if onset else score >= ENTRY_SCORE
            strong = onset or score >= STRONG_SCORE
        else:
            qualifies = score > CHALLENGER_MIN and lead >= SWITCH_LEAD
            strong = lead >= IMMEDIATE_SWITCH_LEAD
        candidate = winner if qualifies else None

        if candidate is not None and (strong or candidate == self.pending):
            self.primary = candidate
            self.pending = None
            self.misses = 0
            return

        self.pending = candidate
        self.misses = self.misses + 1 if self.primary is not None and current <= 0 else 0
        if self.misses >= EXIT_CHECKS:
            # Only carry evidence that also qualifies for reentry.
            self.primary = None
            if score < ENTRY_SCORE:
                self.pending = None
            self.misses = 0

    def update(self, asd, utterance, end):
        """Return scores on selection, {} to clear, or None to keep the display."""
        if utterance is None:
            return None
        state = utterance.turn_state
        if state == TurnState.TURN_SILENCE:
            self.pending = None
            self.misses = 0
            self.stable_since = None
            return None

        previous = self.primary
        first = state == TurnState.TURN_CONFIRMED
        if first:
            self._clear()
        elif state != TurnState.TURN_CONTINUE:
            # Only a continuously supported, single-face interval can train a profile.
            # A retrospective score must never select a face for the next turn.
            if state == TurnState.TURN_END and self.enrollment_window is not None:
                start, stop = self.enrollment_window
                if end - stop < EVIDENCE_TIMEOUT:
                    asd.update_voice_profile(previous, start, stop)
            self._clear()
            return {} if previous is not None else None
        elif self.next_check is None or end + 1e-6 < self.next_check:
            return None

        if self.last_check is not None and end - self.last_check >= EVIDENCE_TIMEOUT:
            self._clear()
        self.next_check = end + RECHECK_INTERVAL_SECONDS
        duration = utterance.duration_seconds() if first else RECHECK_WINDOW_SECONDS
        result = asd.evaluate(end - duration, end)
        scores = {tid: s for tid, s in result.items() if math.isfinite(s)}
        self._select(scores, first=first, conflicts=getattr(result, "voice_conflicts", ()))
        if self.primary != previous:
            self.stable_since = self.enrollment_window = None
        if (self.primary is None or scores.get(self.primary, 0) < ENTRY_SCORE
                or sum(s >= ENTRY_SCORE for s in scores.values()) != 1):
            self.stable_since = None
        elif self.stable_since is None:
            self.stable_since = end
        elif end - self.stable_since > 0.5:
            self.enrollment_window = (max(self.stable_since, end - 1.2), end)
        self.last_check = end
        if first or self.primary != previous:
            return scores if self.primary is not None else {}
        return None
