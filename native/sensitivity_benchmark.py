"""Benchmark the joint MSE + sensitivity step and bind independent evidence.

Writes a browser-readable JSON report containing:
  * repeated wall-clock and separate tracemalloc measurements of one step;
  * the resource cost of the original MSE-only kernel on the same workload;
  * max-abs error of every returned array against the independent whole-batch
    reference (loss, both component gradients, combined gradient, parameters);
  * an epsilon sweep showing central-difference truncation vs roundoff, so
    tiny-perturbation behavior is observable instead of assumed;
  * a multi-step drift measurement between kernel and reference trajectories.
"""
import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sensitivity import (
    sensitivity_step, reference_sensitivity_step, fd_prediction_jacobian,
    _forward, _jacobian,
)
from training import initialize, samples, train_step


def measure(run, repeat):
    run()  # warmup
    times = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        result = run()
        times.append((time.perf_counter_ns() - start) / 1e6)
    peaks = []
    for _ in range(repeat):
        tracemalloc.start()
        run()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
    return result, {
        'wall_ms': times,
        'median_wall_ms': statistics.median(times),
        'python_traced_peak_samples_bytes': peaks,
        'python_traced_peak_bytes': max(peaks),
    }


def epsilon_sweep(p, data):
    """Central-difference Jacobian error across tiny perturbations."""
    d, h = p['inputs'], p['hidden']
    _, x, _ = data[0]
    _, a, _ = _forward(p['values'], d, h, x)
    analytic = _jacobian(p['values'], d, h, x, a)
    rows = []
    for exponent in range(-2, -12, -1):
        epsilon = 10.0 ** exponent
        estimate = fd_prediction_jacobian(p, x, epsilon)
        error = max(abs(u - v) for u, v in zip(estimate, analytic))
        rows.append({'epsilon': epsilon, 'jacobian_fd_max_abs_error': error})
    return rows


def trajectory_drift(p, data, microbatch, lr, lam, steps):
    run = {'inputs': p['inputs'], 'hidden': p['hidden'], 'values': p['values'].copy()}
    oracle = {'inputs': p['inputs'], 'hidden': p['hidden'], 'values': p['values'].copy()}
    drifts = []
    for _ in range(steps):
        actual = sensitivity_step(run, data, microbatch, lr, lam)
        expected = reference_sensitivity_step(oracle, data, lr, lam)
        drifts.append(max(abs(a - b) for a, b in zip(actual['parameters'],
                                                      expected['parameters'])))
        run = {**run, 'values': actual['parameters']}
        oracle = {**oracle, 'values': expected['parameters']}
    return drifts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=129)
    parser.add_argument('--microbatch', type=int, default=16)
    parser.add_argument('--repeat', type=int, default=7)
    parser.add_argument('--lam', type=float, default=.1)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--output', default='public/sensitivity-benchmark.json')
    args = parser.parse_args()
    if args.samples <= 0 or args.microbatch <= 0 or args.repeat < 3 or args.steps <= 0:
        parser.error('positive samples, microbatch and steps; at least three repetitions required')
    if not math.isfinite(args.lam) or args.lam < 0:
        parser.error('nonnegative finite sensitivity weight required')

    p = initialize()
    data = samples(args.samples)
    result, measurement = measure(
        lambda: sensitivity_step(p, data, args.microbatch, .03, args.lam), args.repeat)
    mse_only, mse_measurement = measure(
        lambda: train_step(p, data, args.microbatch), args.repeat)
    reference = reference_sensitivity_step(p, data, .03, args.lam)

    array_keys = ('outputs', 'sensitivities', 'mse_gradients',
                  'sensitivity_gradients', 'gradients', 'parameters')
    errors = {key: max(abs(a - b) for a, b in zip(result[key], reference[key]))
              for key in array_keys}
    scalar_errors = {key: abs(result[key] - reference[key])
                     for key in ('loss', 'mse_loss', 'sensitivity_loss')}
    if not all(math.isfinite(v) for v in [*errors.values(), *scalar_errors.values()]):
        raise RuntimeError('non-finite reference error')
    if max(errors.values()) > 1e-12 or max(scalar_errors.values()) > 1e-12:
        raise RuntimeError('sensitivity reference mismatch beyond float64 tolerance')

    sweep = epsilon_sweep(p, data)
    if not all(math.isfinite(row['jacobian_fd_max_abs_error']) for row in sweep):
        raise RuntimeError('non-finite finite-difference result')
    drifts = trajectory_drift(p, data, args.microbatch, .03, args.lam, args.steps)
    if not all(math.isfinite(v) for v in drifts) or max(drifts) > 1e-11:
        raise RuntimeError('multi-step trajectory drift exceeds tolerance')

    source = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ('training.py', 'sensitivity.py', 'sensitivity_benchmark.py')}
    report = {
        'schema': 1,
        'engine': 'Python standard library CPU float64, joint MSE + input-sensitivity (gradient penalty) double backward; synchronous SGD',
        'environment': {'python': platform.python_version(),
                        'platform': platform.platform(), 'machine': platform.machine()},
        'workload': {'samples': args.samples, 'microbatch': args.microbatch,
                     'inputs': 8, 'hidden': 12, 'seed_parameters': 7,
                     'seed_samples': 19, 'learning_rate': .03,
                     'sensitivity_weight_lam': args.lam, 'trajectory_steps': args.steps},
        'measurement': {
            **measurement,
            'memory_scope': 'Python allocations of one sensitivity_step including returned arrays; excludes interpreter, input and initial parameters; measured separately from wall clock',
        },
        'mse_only_measurement': mse_measurement,
        'reference_max_abs_error': errors,
        'reference_scalar_abs_error': scalar_errors,
        'jacobian_epsilon_sweep': sweep,
        'trajectory_parameter_drift': drifts,
        'trajectory_max_drift': max(drifts),
        'source_sha256': source,
        'result': result,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    printable = {k: v for k, v in report.items() if k != 'result'}
    print(json.dumps(printable, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
