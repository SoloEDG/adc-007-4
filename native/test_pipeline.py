import unittest

from training import initialize, reference_step, samples
from pipeline import train_pipeline_step


class PipelineTests(unittest.TestCase):
    def test_interleaved_stages_preserve_hand_calculated_global_update(self):
        # A per-microbatch update or missing stage-0 backward contribution breaks this.
        p = {'inputs': 1, 'hidden': 1, 'values': [0., 0., 2., 1.]}
        data = [(0, [3.], 0.), (1, [5.], 0.)]
        result = train_pipeline_step(p, data, microbatch=1, lr=.25)
        self.assertEqual(result['loss'], 1.)
        self.assertEqual(result['outputs'], [1., 1.])
        self.assertEqual(result['gradients'], [16., 4., 0., 2.])
        self.assertEqual(result['parameters'], [-4., -1., 2., .5])
        self.assertEqual(result['sample_ids'], [0, 1])
        self.assertEqual(result['microbatches'], [[0], [1]])
        events = result['events']
        self.assertLess(next(i for i, e in enumerate(events) if e['microbatch'] == 1 and e['phase'] == 'forward' and e['stage'] == 0),
                        next(i for i, e in enumerate(events) if e['microbatch'] == 0 and e['phase'] == 'backward' and e['stage'] == 0))
        self.assertEqual({e['parameter_version'] for e in events}, {0})
        self.assertEqual(result['max_inflight_microbatches'], 2)

    def test_nondivisible_microbatches_match_independent_whole_batch_reference(self):
        # Wrong tail normalization or stale weights causes a numerical mismatch.
        p = initialize(3, 5, 7)
        data = samples(11, 3, 9)
        expected = reference_step(p, data, .03)
        for size in (1, 3, 7, 11):
            actual = train_pipeline_step(p, data, size, .03)
            self.assertEqual(actual['sample_ids'], list(range(11)))
            self.assertEqual(sum(map(len, actual['microbatches'])), 11)
            self.assertAlmostEqual(actual['loss'], expected['loss'], places=13)
            for key in ('outputs', 'gradients', 'parameters'):
                for got, want in zip(actual[key], expected[key]):
                    self.assertAlmostEqual(got, want, places=12)

    def test_twenty_updates_remain_aligned(self):
        p = initialize(3, 5, 7)
        data = samples(17, 3, 9)
        reference = p
        pipeline = p
        for _ in range(20):
            actual = train_pipeline_step(pipeline, data, 4, .03)
            expected = reference_step(reference, data, .03)
            for got, want in zip(actual['parameters'], expected['parameters']):
                self.assertAlmostEqual(got, want, places=12)
            reference = {**reference, 'values': expected['parameters']}
            pipeline = {**pipeline, 'values': actual['parameters']}

    def test_invalid_microbatch_does_not_start_training(self):
        p = initialize(2, 3, 1)
        data = samples(2, 2, 1)
        for size in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                train_pipeline_step(p, data, size)


if __name__ == '__main__':
    unittest.main()
