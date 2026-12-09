import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PipelineBenchmarkTests(unittest.TestCase):
    def test_report_binds_reference_trace_and_actual_measurements(self):
        # Missing numerical comparison or a decorative event-only timer breaks this.
        script = Path(__file__).with_name('pipeline_benchmark.py')
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'pipeline.json'
            run = subprocess.run([
                sys.executable, str(script), '--samples', '11', '--microbatch', '3',
                '--repeat', '3', '--output', str(output),
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(output.read_text())
        self.assertEqual(report['workload']['samples'], 11)
        self.assertEqual(report['workload']['microbatch'], 3)
        self.assertEqual(len(report['measurement']['wall_ms']), 3)
        self.assertGreater(report['measurement']['python_traced_peak_bytes'], 0)
        self.assertLessEqual(max(report['reference_max_abs_error'].values()), 1e-12)
        self.assertEqual(len(report['result']['events']), 16)
        self.assertEqual({event['parameter_version'] for event in report['result']['events']}, {0})
        self.assertIn('pipeline.py', report['source_sha256'])
        self.assertIn('training.py', report['source_sha256'])


if __name__ == '__main__':
    unittest.main()
