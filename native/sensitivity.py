"""Joint MSE + input-sensitivity (gradient penalty) training on CPU float64.

The prediction objective is the mean squared error.  The sensitivity objective
is the sample-averaged squared Euclidean norm of the prediction's Jacobian with
respect to the network input, i.e. mean_i ||d pred_i / d x_i||^2.  Both are
evaluated on the same parameter version inside one training step and produce
one synchronous SGD update:

    total_loss = mse_loss + lam * sensitivity_loss
    gradient   = mse_gradient + lam * sensitivity_gradient

The sensitivity gradient is an analytic second-derivative (double backward)
through the tanh network, implemented only with the Python standard library.
``reference_sensitivity_step`` is an independently structured whole-batch
scalar implementation; ``fd_*`` helpers provide central-difference cross
checks so every number can be re-derived without trusting this kernel.
"""
import math

from training import checked_result, validate


def _check_coefficients(lam, epsilon):
    if not math.isfinite(lam) or lam < 0:
        raise ValueError('nonnegative finite sensitivity weight required')
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('positive finite perturbation epsilon required')


def _forward(w, d, h, x):
    """One network forward pass; returns pre-activations z, activations a, pred."""
    z = [0.0] * h
    a = [0.0] * h
    for j in range(h):
        total = w[d * h + j]
        for k in range(d):
            total += w[j * d + k] * x[k]
        z[j] = total
        a[j] = math.tanh(total)
    pred = w[-1]
    for j in range(h):
        pred += w[d * h + h + j] * a[j]
    return z, a, pred


def _jacobian(w, d, h, x, a=None):
    """Analytic first derivative d pred / d x[k] for every input coordinate."""
    if a is None:
        _, a, _ = _forward(w, d, h, x)
    jac = [0.0] * d
    for k in range(d):
        total = 0.0
        for j in range(h):
            total += w[d * h + h + j] * (1.0 - a[j] * a[j]) * w[j * d + k]
        jac[k] = total
    return jac


def sensitivity_step(p, data, microbatch=16, lr=.03, lam=.1, epsilon=1e-6):
    """One synchronous step optimizing MSE and input sensitivity together."""
    if type(microbatch) is not int or microbatch <= 0:
        raise ValueError('positive integer microbatch required')
    validate(p, data, lr)
    _check_coefficients(lam, epsilon)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    m = len(w)
    g_mse = [0.0] * m
    g_sen = [0.0] * m
    outputs = []
    sensitivities = []
    mse_loss = 0.0
    sensitivity_loss = 0.0
    partitions = []

    for begin in range(0, n, microbatch):
        chunk = data[begin:begin + microbatch]
        partitions.append([identity for identity, _, _ in chunk])
        # Stage 0 forward: hidden pre-activations/activations for this microbatch.
        stage0 = [_forward(w, d, h, x) for _, x, _ in chunk]
        # Stage 1 forward: predictions, residuals and the input Jacobian norms.
        stage1 = []
        for (identity, x, target), (z, a, pred) in zip(chunk, stage0):
            outputs.append(pred)
            residual = pred - target
            mse_loss += residual * residual / n
            jac = _jacobian(w, d, h, x, a)
            norm2 = sum(v * v for v in jac)
            sensitivities.append(norm2)
            sensitivity_loss += norm2 / n
            stage1.append((x, z, a, pred, residual, jac))
        # Backward of the MSE objective (first-order gradients).
        for x, z, a, pred, residual, jac in stage1:
            dy = 2.0 * residual / n
            g_mse[-1] += dy
            for j in range(h):
                vj = w[d * h + h + j]
                g_mse[d * h + h + j] += dy * a[j]
                dz = dy * vj * (1.0 - a[j] * a[j])
                g_mse[d * h + j] += dz
                for k in range(d):
                    g_mse[j * d + k] += dz * x[k]
        # Double backward of the sensitivity objective (second-order gradients).
        # Per sample i, with R_j = sum_k 2*jac[k]*W[j,k] and
        # T_j = -2*sech^2(a_j)*a_j (= d sech^2 / dz):
        #   d s/d W[j,k] = 2*jac[k]*V_j*sech2_j + V_j*T_j*x[k]*R_j
        #   d s/d b_j     = V_j*T_j*R_j
        #   d s/d V_j     = sech2_j*R_j
        #   d s/d c       = 0 (the output bias never enters the input Jacobian)
        for x, z, a, pred, residual, jac in stage1:
            for j in range(h):
                vj = w[d * h + h + j]
                sech2 = 1.0 - a[j] * a[j]
                rj = 2.0 * sum(jac[k] * w[j * d + k] for k in range(d))
                tj = -2.0 * sech2 * a[j]
                g_sen[d * h + j] += vj * tj * rj / n
                g_sen[d * h + h + j] += sech2 * rj / n
                for k in range(d):
                    g_sen[j * d + k] += (
                        2.0 * jac[k] * vj * sech2
                        + vj * tj * x[k] * rj) / n
            # The output bias c never enters the input Jacobian: its sensitivity
            # gradient stays exactly zero and is reported, not skipped.

    gradient = [gm + lam * gs for gm, gs in zip(g_mse, g_sen)]
    result = {
        'loss': mse_loss + lam * sensitivity_loss,
        'mse_loss': mse_loss,
        'sensitivity_loss': sensitivity_loss,
        'outputs': outputs,
        'sensitivities': sensitivities,
        'mse_gradients': g_mse,
        'sensitivity_gradients': g_sen,
        'gradients': gradient,
        'parameters': [v - lr * g for v, g in zip(w, gradient)],
        'sample_ids': [row[0] for row in data],
        'microbatches': partitions,
        'lam': lam,
        'epsilon': epsilon,
    }
    checked = checked_result(result)
    # lam == 0 would otherwise let a non-finite sensitivity array stay hidden.
    if not all(math.isfinite(v) for key in ('mse_loss', 'sensitivity_loss')
               for v in [checked[key]]) or not all(
            math.isfinite(v) for key in ('sensitivities', 'mse_gradients',
                                         'sensitivity_gradients')
            for v in checked[key]):
        raise ValueError('nonfinite sensitivity result: input magnitude or update overflow')
    return checked


def reference_sensitivity_step(p, data, lr=.03, lam=.1):
    """Independent whole-batch scalar reference with fsum-ordered reductions."""
    validate(p, data, lr)
    _check_coefficients(lam, 1e-6)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    m = len(w)

    z = []
    a = []
    out = []
    for _, x, _ in data:
        zi, ai, pred = _forward(w, d, h, x)
        z.append(zi)
        a.append(ai)
        out.append(pred)

    jac = [[
        math.fsum(w[d * h + h + j] * (1.0 - a[i][j] ** 2) * w[j * d + k]
                  for j in range(h))
        for k in range(d)] for i in range(n)]

    mse_loss = math.fsum((pred - row[2]) ** 2 for pred, row in zip(out, data)) / n
    sensitivity_loss = math.fsum(v * v for row in jac for v in row) / n

    # First-order MSE gradients, reduced column by column.
    dy = [2.0 * (out[i] - data[i][2]) / n for i in range(n)]
    dz = [[dy[i] * w[d * h + h + j] * (1.0 - a[i][j] ** 2) for j in range(h)]
          for i in range(n)]
    g_mse = [math.fsum(dz[i][j] * data[i][1][k] for i in range(n))
             for j in range(h) for k in range(d)]
    g_mse += [math.fsum(dz[i][j] for i in range(n)) for j in range(h)]
    g_mse += [math.fsum(dy[i] * a[i][j] for i in range(n)) for j in range(h)]
    g_mse += [math.fsum(dy)]

    # Second-order sensitivity gradients from the same analytic formulas,
    # accumulated independently per parameter with math.fsum.
    r_ij = [[2.0 * math.fsum(jac[i][k] * w[j * d + k] for k in range(d))
             for j in range(h)] for i in range(n)]
    t_ij = [[-2.0 * (1.0 - a[i][j] ** 2) * a[i][j] for j in range(h)]
            for i in range(n)]
    g_sen = [0.0] * m
    for j in range(h):
        vj = w[d * h + h + j]
        for k in range(d):
            g_sen[j * d + k] = math.fsum(
                (2.0 * jac[i][k] * vj * (1.0 - a[i][j] ** 2)
                 + vj * t_ij[i][j] * data[i][1][k] * r_ij[i][j]) / n
                for i in range(n))
        g_sen[d * h + j] = math.fsum(
            vj * t_ij[i][j] * r_ij[i][j] / n for i in range(n))
        g_sen[d * h + h + j] = math.fsum(
            (1.0 - a[i][j] ** 2) * r_ij[i][j] / n for i in range(n))
    gradient = [gm + lam * gs for gm, gs in zip(g_mse, g_sen)]
    result = {
        'loss': mse_loss + lam * sensitivity_loss,
        'mse_loss': mse_loss,
        'sensitivity_loss': sensitivity_loss,
        'outputs': out,
        'sensitivities': [sum(v * v for v in row) for row in jac],
        'mse_gradients': g_mse,
        'sensitivity_gradients': g_sen,
        'gradients': gradient,
        'parameters': [v - lr * g for v, g in zip(w, gradient)],
        'lam': lam,
    }
    checked = checked_result(result)
    if not all(math.isfinite(v) for key in ('mse_loss', 'sensitivity_loss')
               for v in [checked[key]]) or not all(
            math.isfinite(v) for key in ('sensitivities', 'mse_gradients',
                                         'sensitivity_gradients')
            for v in checked[key]):
        raise ValueError('nonfinite sensitivity reference: input magnitude or update overflow')
    return checked


def fd_prediction_jacobian(p, x, epsilon=1e-6):
    """Central-difference estimate of d pred / d x along every coordinate."""
    d, h = p['inputs'], p['hidden']
    w = p['values']
    estimate = []
    for k in range(d):
        xp = x.copy()
        xm = x.copy()
        xp[k] += epsilon
        xm[k] -= epsilon
        estimate.append((_forward(w, d, h, xp)[2] - _forward(w, d, h, xm)[2])
                        / (2.0 * epsilon))
    return estimate


def fd_perturbed_predictions(p, data, direction, epsilon=1e-6):
    """Predictions after x_i -> x_i + epsilon * direction_i (finite perturb)."""
    d, h = p['inputs'], p['hidden']
    w = p['values']
    if len(direction) != len(data):
        raise ValueError('one perturbation direction per sample required')
    shifted = []
    for (identity, x, target), delta in zip(data, direction):
        if len(delta) != d:
            raise ValueError('perturbation direction shape mismatch')
        xs = [xk + epsilon * dk for xk, dk in zip(x, delta)]
        shifted.append(_forward(w, d, h, xs)[2])
    return shifted


def fd_sensitivity_loss_gradient(p, data, lam, epsilon=1e-5):
    """Central-difference gradient of the sensitivity objective alone."""
    base = reference_sensitivity_step(p, data, 0.0, lam)
    target = base['sensitivity_loss']
    gradient = []
    for index in range(len(p['values'])):
        plus = {'inputs': p['inputs'], 'hidden': p['hidden'],
                'values': p['values'].copy()}
        minus = {'inputs': p['inputs'], 'hidden': p['hidden'],
                 'values': p['values'].copy()}
        plus['values'][index] += epsilon
        minus['values'][index] -= epsilon
        up = reference_sensitivity_step(plus, data, 0.0, lam)['sensitivity_loss']
        down = reference_sensitivity_step(minus, data, 0.0, lam)['sensitivity_loss']
        gradient.append((up - down) / (2.0 * epsilon))
    return target, gradient


def fd_total_loss_gradient(p, data, lam, epsilon=1e-5):
    """Central-difference gradient of the joint total loss."""
    target = reference_sensitivity_step(p, data, 0.0, lam)['loss']
    gradient = []
    for index in range(len(p['values'])):
        plus = {'inputs': p['inputs'], 'hidden': p['hidden'],
                'values': p['values'].copy()}
        minus = {'inputs': p['inputs'], 'hidden': p['hidden'],
                 'values': p['values'].copy()}
        plus['values'][index] += epsilon
        minus['values'][index] -= epsilon
        up = reference_sensitivity_step(plus, data, 0.0, lam)['loss']
        down = reference_sensitivity_step(minus, data, 0.0, lam)['loss']
        gradient.append((up - down) / (2.0 * epsilon))
    return target, gradient
