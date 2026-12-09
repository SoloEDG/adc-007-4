"""Interleaved two-stage CPU training with one synchronous parameter update."""
import math

from training import checked_result, validate


def train_pipeline_step(p, data, microbatch=16, lr=.03):
    if type(microbatch) is not int or microbatch <= 0:
        raise ValueError('positive integer microbatch required')
    validate(p, data, lr)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    chunks = [data[i:i + microbatch] for i in range(0, n, microbatch)]
    grad = [0.] * len(w)
    outputs = []
    loss = 0.
    events = []
    pending = None
    max_inflight = 0

    def finish(index, chunk, activations):
        nonlocal loss
        stage1 = []
        for (_, _, target), a in zip(chunk, activations):
            pred = sum(w[d*h+h+j] * a[j] for j in range(h)) + w[-1]
            outputs.append(pred)
            residual = pred - target
            loss += residual * residual / n
            stage1.append((a, 2 * residual / n))
        events.append({'microbatch': index, 'stage': 1, 'phase': 'forward', 'parameter_version': 0})
        for a, dy in stage1:
            grad[-1] += dy
            for j in range(h):
                grad[d*h+h+j] += dy * a[j]
        events.append({'microbatch': index, 'stage': 1, 'phase': 'backward', 'parameter_version': 0})
        for (_, x, _), (a, dy) in zip(chunk, stage1):
            for j in range(h):
                dz = dy * w[d*h+h+j] * (1 - a[j] * a[j])
                grad[d*h+j] += dz
                for k in range(d):
                    grad[j*d+k] += dz * x[k]
        events.append({'microbatch': index, 'stage': 0, 'phase': 'backward', 'parameter_version': 0})

    for index, chunk in enumerate(chunks):
        activations = [
            [math.tanh(sum(w[j*d+k] * x[k] for k in range(d)) + w[d*h+j]) for j in range(h)]
            for _, x, _ in chunk
        ]
        events.append({'microbatch': index, 'stage': 0, 'phase': 'forward', 'parameter_version': 0})
        max_inflight = max(max_inflight, 2 if pending is not None else 1)
        if pending is not None:
            finish(*pending)
        pending = (index, chunk, activations)
    finish(*pending)
    return checked_result({
        'loss': loss, 'outputs': outputs, 'gradients': grad,
        'parameters': [v - lr * g for v, g in zip(w, grad)],
        'sample_ids': [row[0] for row in data],
        'microbatches': [[row[0] for row in chunk] for chunk in chunks],
        'events': events, 'max_inflight_microbatches': max_inflight,
    })
