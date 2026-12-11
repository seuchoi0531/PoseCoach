import queue
import unittest
from unittest.mock import patch

from prototype.announcements import FeedbackAnnouncements, NAMES
from prototype.speech import SpeechCoach


class CoachingSpeechTest(unittest.TestCase):
    def test_start_and_count_wording(self):
        for exercise, name in NAMES.items():
            coach = FeedbackAnnouncements()
            state = dict(exercise=exercise, valid=True, armed=True, issues=[])
            self.assertEqual(coach.update(state, 0), (name + ' 시작', 'start'))
            self.assertIsNone(coach.update(state, .1))
            if exercise == 'plank':
                state['report'] = dict(kind='hold', rep=0)
                self.assertIsNone(coach.update(state, 5))
                continue
            for count in (1, 2, 3, 12):
                state['report'] = dict(exercise=exercise, rep=count)
                self.assertEqual(coach.update(state, count), (f'{count}회', 'rep'))

    def test_squat_correction_has_action_and_no_phase_prefix(self):
        from mapping_engine.engine import MappingEngine
        rule = next(r for r in MappingEngine('squat').spec['rules']
                    if r['code'] == 'SQUAT_TRUNK_LEAN')
        state = dict(exercise='squat', issues=[dict(rule, phase='outgoing')])
        coach = FeedbackAnnouncements()
        self.assertEqual(coach.update(state, 1), ('가슴을 조금 들어 상체를 세워 주세요.', 'correction'))
        state['report'] = dict(exercise='squat', rep=4)
        self.assertEqual(coach.update(state, 2), ('4회. 가슴을 조금 들어 상체를 세워 주세요.', 'correction'))

    def test_queue_keeps_correction_without_old_numbers(self):
        with patch('prototype.speech.threading.Thread.start'):
            coach = SpeechCoach()
        coach.set_enabled(True)
        self.assertTrue(coach.say('8회', 'rep'))
        self.assertTrue(coach.say('9회', 'rep'))
        self.assertTrue(coach.say('가슴을 조금 들어 주세요.', 'correction'))
        self.assertFalse(coach.say('10회', 'rep'))
        _, text, kind = coach.queue.get_nowait()
        self.assertEqual((text, kind), ('가슴을 조금 들어 주세요.', 'correction'))
        with self.assertRaises(queue.Empty):
            coach.queue.get_nowait()
