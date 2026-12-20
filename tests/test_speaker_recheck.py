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
        challenger = {1: 0.3, 2: 0.7}
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.09, challenger))
        self.asd.evaluate.assert_called_once()
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.12, challenger))
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.24, challenger), challenger)
        self.asd.evaluate.assert_called_with(1.24 - 0.36, 1.24)
        strong = {1: 1.5, 2: -0.1}
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.36, strong), strong)

    def test_silence_and_turn_end(self):
        self.update(TurnState.TURN_CONFIRMED, 1, {1: 1.0})
        weak = {1: 0.3, 2: 0.7}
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
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.12, {1: 0.2, 2: 0.6}))
        self.assertEqual(self.update(TurnState.TURN_REJECTED, 1.2), {})
        self.assertEqual(self.update(TurnState.TURN_CONFIRMED, 2.0, {}), {})
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 2.12, {2: 0.6}))
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 2.24, {2: 0.6}), {2: 0.6})

    def test_positive_onset_and_strict_reentry_after_three_misses(self):
        self.assertEqual(self.update(TurnState.TURN_CONFIRMED, 1, {7: 0.01}), {7: 0.01})
        self.assertEqual(self.policy.primary, 7)
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.12, {7: -1}))
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.24, {}))
        self.assertEqual(self.policy.primary, 7)
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.36, {7: 0}), {})
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.48, {7: 0.01}))
        self.assertIsNone(self.policy.primary)
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.60, {7: 0.5}))
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.72, {8: 0.5}))
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.84, {8: 0.5}), {8: 0.5})
        self.assertEqual(self.update(TurnState.TURN_END, 2.11), {})
        self.asd.update_voice_profile.assert_not_called()

    def test_nonpositive_or_invalid_first_check_consumes_onset(self):
        for score in (0, -1, float("nan"), float("inf")):
            with self.subTest(score=score):
                self.assertEqual(self.update(TurnState.TURN_CONFIRMED, 1, {7: score}), {})
                self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.12, {7: 0.1}))
                self.assertIsNone(self.policy.primary)
                self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.24, {7: 0.75}), {7: 0.75})

    def test_weak_positive_holds_display_without_enrolling(self):
        for k in range(9):
            state = TurnState.TURN_CONTINUE if k else TurnState.TURN_CONFIRMED
            self.update(state, 1 + k * 0.12, {7: 0.01})
            self.assertEqual(self.policy.primary, 7)
        self.update(TurnState.TURN_END, 2.23)
        self.asd.update_voice_profile.assert_not_called()

    def test_recovery_pause_and_timeout(self):
        self.update(TurnState.TURN_CONFIRMED, 1, {7: 1})
        for k, scores in enumerate([{}, {}, {7: 0.4}, {}, {}], 1):
            self.update(TurnState.TURN_CONTINUE, 1 + k * 0.12, scores)
        self.update(TurnState.TURN_SILENCE, 1.7)
        self.update(TurnState.TURN_CONTINUE, 1.8, {7: -1})
        self.assertEqual(self.policy.primary, 7)
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 2.7, {7: 0.6}), {})
        self.assertIsNone(self.policy.primary)

    def test_large_lead_can_switch_below_entry_but_floor_is_strict(self):
        self.update(TurnState.TURN_CONFIRMED, 1, {1: 1.0})
        for end in (1.12, 1.24):
            self.update(TurnState.TURN_CONTINUE, end, {1: -1, 2: 0.2})
            self.assertEqual(self.policy.primary, 1)
        self.update(TurnState.TURN_CONTINUE, 1.36, {1: -0.5, 2: 0.3})
        self.assertEqual(self.policy.primary, 2)
        self.update(TurnState.TURN_CONTINUE, 1.48, {1: 0.25, 2: -0.5})
        self.assertEqual(self.policy.primary, 1)

    def test_weak_challenge_on_exit_does_not_count_as_first_entry(self):
        self.update(TurnState.TURN_CONFIRMED, 1, {1: 1.0})
        for end in (1.12, 1.24):
            self.update(TurnState.TURN_CONTINUE, end, {})
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.36, {2: 0.3}), {})
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.48, {2: 0.5}))
        self.assertIsNone(self.policy.primary)
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.60, {2: 0.5}), {2: 0.5})

    def test_same_challenger_needs_two_consecutive_leads(self):
        for current, challenger in [(-0.2, 0.25), (0.45, 0.9), (0.55, 0.95), (0.4, 0.7)]:
            with self.subTest(current=current, challenger=challenger):
                self.update(TurnState.TURN_CONFIRMED, 1, {1: 1.0})
                scores = {1: current, 2: challenger}
                self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 1.12, scores))
                self.assertEqual(self.policy.primary, 1)
                self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.24, scores), scores)
                self.assertEqual(self.policy.primary, 2)

    def test_changing_challengers_and_small_leads_do_not_switch(self):
        self.update(TurnState.TURN_CONFIRMED, 1, {1: 1.0})
        for k, scores in enumerate([
            {1: 0.5, 2: 0.9}, {1: 0.5, 3: 0.9}, {3: 0.9, 1: 0.9},
            {1: 0.5, 3: 0.9}, {1: 0.5, 3: 0.79}, {1: 0.5, 3: 0.79},
        ], 1):
            self.update(TurnState.TURN_CONTINUE, 1 + k * 0.12, scores)
            self.assertEqual(self.policy.primary, 1)

    def test_hold_boundary_and_handoff_on_third_miss(self):
        self.update(TurnState.TURN_CONFIRMED, 1, {1: 1.0})
        for k, score in enumerate([float("nan"), float("inf"), 0.01, 0, -0.01], 1):
            self.update(TurnState.TURN_CONTINUE, 1 + k * 0.12, {1: score})
            self.assertEqual(self.policy.primary, 1)
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.72, {1: 0}), {})
        self.assertIsNone(self.policy.primary)

        self.update(TurnState.TURN_CONFIRMED, 2, {1: 1.0})
        self.update(TurnState.TURN_CONTINUE, 2.12, {})
        scores = {1: 0, 2: 0.3}
        self.assertIsNone(self.update(TurnState.TURN_CONTINUE, 2.24, scores))
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 2.36, scores), scores)
        self.assertEqual(self.policy.primary, 2)

    def test_half_point_lead_switches_immediately(self):
        self.update(TurnState.TURN_CONFIRMED, 1, {1: 1.0})
        self.update(TurnState.TURN_CONTINUE, 1.12, {1: -0.2, 2: 0.3})
        self.assertEqual(self.policy.primary, 2)

    def test_immediate_handoff_takes_priority_over_exit(self):
        self.update(TurnState.TURN_CONFIRMED, 1, {1: 1.0})
        self.update(TurnState.TURN_CONTINUE, 1.12, {})
        self.update(TurnState.TURN_CONTINUE, 1.24, {})
        self.assertEqual(self.update(TurnState.TURN_CONTINUE, 1.36, {2: 0.5}), {2: 0.5})
        self.assertEqual(self.policy.primary, 2)

    def test_end_only_enrolls_stable_face_and_never_relatches(self):
        for k in range(6):
            state = TurnState.TURN_CONTINUE if k else TurnState.TURN_CONFIRMED
            self.update(state, 1 + k * 0.12, {7: 1})
        self.assertEqual(self.update(TurnState.TURN_END, 1.87), {})
        self.asd.update_voice_profile.assert_called_once_with(7, 1, 1.6)
        self.assertIsNone(self.policy.primary)
        self.assertEqual(self.asd.evaluate.call_count, 6)

    def test_withdrawal_invalidates_pending_enrollment(self):
        for k in range(10):
            state = TurnState.TURN_CONTINUE if k else TurnState.TURN_CONFIRMED
            self.update(state, 1 + k * 0.12, {7: 1} if k < 6 else {7: -1})
        self.assertIsNone(self.policy.primary)
        self.assertIsNone(self.update(TurnState.TURN_END, 2.35))
        self.asd.update_voice_profile.assert_not_called()

    def test_short_weak_tail_does_not_replace_stable_interval(self):
        for k in range(6):
            state = TurnState.TURN_CONTINUE if k else TurnState.TURN_CONFIRMED
            self.update(state, 1 + k * 0.12, {7: 1})
        self.update(TurnState.TURN_CONTINUE, 1.72, {7: 0.1})
        self.update(TurnState.TURN_SILENCE, 1.75)
        self.assertEqual(self.update(TurnState.TURN_END, 2), {})
        self.asd.update_voice_profile.assert_called_once_with(7, 1, 1.6)
