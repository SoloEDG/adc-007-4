"""Measure executed two-stage training and compare its numerical result."""
import argparse
import hashlib
import json
import math
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

from pipeline import train_pipeline_step
from training import initialize, reference_step, samples, train_step


def measure(run, repeat):
    run()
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
        'wall_ms': times, 'median_wall_ms': statistics.median(times),
        'python_traced_peak_samples_bytes': peaks,
        'python_traced_peak_bytes': max(peaks),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=129)
    parser.add_argument('--microbatch', type=int, default=16)
    parser.add_argument('--repeat', type=int, default=7)
    parser.add_argument('--output', default='public/pipeline-benchmark.json')
    args = parser.parse_args()
    if args.samples <= 0 or args.microbatch <= 0 or args.repeat < 3:
        parser.error('positive samples and microbatch, at least three repetitions required')
    p = initialize()
    data = samples(args.samples)
    result, pipeline_measurement = measure(lambda: train_pipeline_step(p, data, args.microbatch), args.repeat)
    baseline, baseline_measurement = measure(lambda: train_step(p, data, args.microbatch), args.repeat)
    reference = reference_step(p, data)
    keys = ('outputs', 'gradients', 'parameters')
    errors = {key: max(abs(a-b) for a,b in zip(result[key], reference[key])) for key in keys}
    baseline_errors = {key: max(abs(a-b) for a,b in zip(result[key], baseline[key])) for key in keys}
    loss_error = abs(result['loss'] - reference['loss'])
    if not all(math.isfinite(v) for v in [*errors.values(), *baseline_errors.values(), loss_error]) or max(errors.values()) > 1e-12 or loss_error > 1e-12:
        raise RuntimeError('pipeline reference mismatch')
    source = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ('training.py', 'pipeline.py', 'pipeline_benchmark.py')}
    report = {
        'schema': 1,
        'engine': 'Python standard library CPU float64, interleaved two-stage numeric training; single process, synchronous SGD',
        'environment': {'python': platform.python_version(), 'platform': platform.platform(), 'machine': platform.machine()},
        'workload': {'samples': args.samples, 'microbatch': args.microbatch, 'inputs': 8,
                     'hidden': 12, 'seed_parameters': 7, 'seed_samples': 19, 'learning_rate': .03},
        'measurement': {**pipeline_measurement,
                        'memory_scope': 'Python allocations of one train_pipeline_step including returned trace; excludes interpreter, input and initial parameters; separately measured from wall clock'},
        'baseline_measurement': baseline_measurement,
        'reference_max_abs_error': errors, 'reference_loss_abs_error': loss_error,
        'baseline_max_abs_error': baseline_errors,
        'source_sha256': source, 'result': result,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'result'}, indent=2))


if __name__ == '__main__':
    main()
