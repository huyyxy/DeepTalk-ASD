import unittest
from unittest.mock import Mock

from deeptalk_asd import TurnState
from deeptalk_asd.speaker_recheck import SpeakerRecheck


class SpeakerRecheckTests(unittest.TestCase):
    def setUp(self):
        self.policy = SpeakerRecheck()
        self.asd = Mock()

    def update(self, state, end, scores=None):
        turn = Mock(turn_state=state)
        turn.duration_seconds.return_value = 0.3
        self.asd.evaluate.return_value = scores
        return self.policy.update(self.asd, turn, end)

    def test_margin_and_cadence(self):
        self.update(TurnState.TURN_CONFIRMED, 1, {1: 1.0})
        challenger = {1: 0.1, 2: 0.7}
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.09, challenger))
        self.asd.evaluate.assert_called_once()
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.12, challenger))
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.24, challenger), challenger)
        self.asd.evaluate.assert_called_with(1.24 - 0.36, 1.24)
        strong = {1: 1.5, 2: -0.1}
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.36, strong), strong)

    def test_silence_and_turn_end(self):
        self.update(TurnState.TURN_CONFIRMED, 1, {1: 1.0})
        weak = {1: 0.1, 2: 0.7}
        self.update(TurnState.TURN_CONTINUE, 1.12, weak)
        self.assertIsNone(self.update(TurnState.TURN_SILENCE, 1.21))
        self.assertEqual(self.policy.primary, 1)
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.40, weak))
        self.update(TurnState.TURN_END, 1.5)
        self.asd.evaluate.reset_mock()
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 2.5, weak))
        self.asd.evaluate.assert_not_called()

    def test_rejection_clears_display_and_next_turn_starts_fresh(self):
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 0.9))
        self.asd.evaluate.assert_not_called()
        self.update(TurnState.TURN_CONFIRMED, 1.0, {1: 0.8})
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.12, {2: 0.6}))
        self.assertEqual(self.update(TurnState.TURN_REJECTED, 1.2), {})
        self.assertEqual(self.update(TurnState.TURN_CONFIRMED, 2.0, {}), {})
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 2.12, {2: 0.6}))
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 2.24, {2: 0.6}), {2: 0.6})
