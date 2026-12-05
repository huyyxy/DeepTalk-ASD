"""Media-clock speaker updates for the Python ASD demos."""

from .turn_detector.utterance import TurnState


TURN_END_SILENCE_MS = 250
RECHECK_INTERVAL_SECONDS = 0.12
RECHECK_WINDOW_SECONDS = 0.36


class SpeakerRecheck:
    """Track a confirmed turn and reassess its current face using recent AV evidence."""

    def __init__(self):
        self._clear()

    def _clear(self):
        self.next_check = None
        self.primary = None
        self.pending = None

    def update(self, asd, utterance, end):
        """Return replacement scores, or None to retain the current display."""
        if utterance is None:
            return None
        state = utterance.turn_state
        if state == TurnState.TURN_CONFIRMED:
            duration = utterance.duration_seconds()
            scores = asd.evaluate(end - duration, end)
            winner = max(scores, key=scores.get, default=None)
            self.primary = winner if winner is not None and scores[winner] > 0 else None
            self.next_check = end + RECHECK_INTERVAL_SECONDS
            self.pending = None
            return scores

        if state == TurnState.TURN_SILENCE:
            self.pending = None
            return None
        if state != TurnState.TURN_CONTINUE:
            had_primary = self.primary is not None
            self._clear()
            # TURN_END has its own final assessment and display cleanup in each demo.
            return {} if had_primary and state != TurnState.TURN_END else None
        if self.next_check is None or end + 1e-6 < self.next_check:
            return None

        self.next_check = end + RECHECK_INTERVAL_SECONDS
        scores = asd.evaluate(end - RECHECK_WINDOW_SECONDS, end)
        winner = max(scores, key=scores.get, default=None)
        if winner is None or winner == self.primary or scores[winner] <= 0.2:
            self.pending = None
            return None
        lead = scores[winner] - scores.get(self.primary, 0.0)
        if lead >= 0.75 or (lead >= 0.5 and winner == self.pending):
            self.primary = winner
            self.pending = None
            return scores
        self.pending = winner if lead >= 0.5 else None
        return None
