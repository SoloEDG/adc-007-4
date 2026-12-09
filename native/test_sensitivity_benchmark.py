import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class SensitivityBenchmarkTests(unittest.TestCase):
    def test_report_binds_reference_sweep_and_trajectory(self):
        # A report missing the independent reference check, epsilon sweep or
        # multi-step drift would hide numerical bias and must fail here.
        script = Path(__file__).with_name('sensitivity_benchmark.py')
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'sensitivity.json'
            run = subprocess.run([
                sys.executable, '-I', str(script), '--samples', '13',
                '--microbatch', '4', '--repeat', '3', '--steps', '6',
                '--output', str(output),
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(output.read_text())
        self.assertEqual(report['workload']['samples'], 13)
        self.assertEqual(report['workload']['microbatch'], 4)
        self.assertEqual(report['workload']['trajectory_steps'], 6)
        self.assertEqual(len(report['measurement']['wall_ms']), 3)
        self.assertGreater(report['measurement']['python_traced_peak_bytes'], 0)
        self.assertGreater(report['mse_only_measurement']['median_wall_ms'], 0.0)
        for key in ('outputs', 'sensitivities', 'mse_gradients',
                    'sensitivity_gradients', 'gradients', 'parameters'):
            self.assertLessEqual(report['reference_max_abs_error'][key], 1e-12)
        sweep = report['jacobian_epsilon_sweep']
        self.assertEqual(len(sweep), 10)
        # Roundoff floor: the tiniest epsilon is visibly worse than the optimum.
        errors = [row['jacobian_fd_max_abs_error'] for row in sweep]
        self.assertGreater(errors[-1], 1e3 * min(errors))
        self.assertEqual(len(report['trajectory_parameter_drift']), 6)
        self.assertLessEqual(report['trajectory_max_drift'], 1e-11)
        for name in ('training.py', 'sensitivity.py', 'sensitivity_benchmark.py'):
            self.assertIn(name, report['source_sha256'])
        result = report['result']
        self.assertEqual(len(result['mse_gradients']), len(result['sensitivity_gradients']))
        self.assertEqual(result['lam'], report['workload']['sensitivity_weight_lam'])


if __name__ == '__main__':
    unittest.main()
