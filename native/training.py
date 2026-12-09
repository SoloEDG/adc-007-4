"""CPU float64 two-stage dense tanh regressor; one synchronous SGD update."""
import math
import random

def initialize(inputs=8, hidden=12, seed=7):
    if any(type(n) is not int or n <= 0 for n in (inputs, hidden)):
        raise ValueError('positive integer dimensions required')
    rng = random.Random(seed)
    return {'inputs': inputs, 'hidden': hidden,
            'values': [rng.uniform(-.2,.2) for _ in range(inputs*hidden+2*hidden+1)]}

def samples(count=129, inputs=8, seed=19):
    rng = random.Random(seed)
    rows=[]
    for i in range(count):
        x=[rng.uniform(-1,1) for _ in range(inputs)]
        rows.append((i,x,math.sin(sum(x)/inputs)))
    return rows

def validate(p, data, lr):
    d,h=p['inputs'],p['hidden']
    if any(type(n) is not int or n <= 0 for n in (d,h)):
        raise ValueError('positive integer dimensions required')
    if len(p['values']) != d*h+2*h+1 or not all(map(math.isfinite,p['values'])):
        raise ValueError('invalid parameters')
    if not data or not math.isfinite(lr) or lr < 0: raise ValueError('invalid batch or learning rate')
    ids=set()
    for identity,x,y in data:
        if identity in ids or len(x)!=d or not all(math.isfinite(v) for v in [*x,y]):
            raise ValueError('duplicate sample ID, shape mismatch or nonfinite sample')
        ids.add(identity)

def checked_result(result):
    if not math.isfinite(result['loss']) or any(
        not math.isfinite(v) for key in ('outputs','gradients','parameters') for v in result[key]
    ):
        raise ValueError('nonfinite training result: input magnitude or update overflow')
    return result

def train_step(p, data, microbatch=16, lr=.03):
    if type(microbatch) is not int or microbatch<=0: raise ValueError('positive integer microbatch required')
    validate(p,data,lr)
    d,h=p['inputs'],p['hidden']; w=p['values']; n=len(data)
    grad=[0.]*len(w); outputs=[]; loss=0.; partitions=[]
    for begin in range(0,n,microbatch):
        chunk=data[begin:begin+microbatch]
        # Stage 0: materialize hidden activations only for this microbatch.
        activations=[[math.tanh(sum(w[j*d+k]*x[k] for k in range(d))+w[d*h+j]) for j in range(h)] for _,x,_ in chunk]
        partitions.append([identity for identity,_,_ in chunk])
        # Stage 1 and backward: all chunks use the same parameter version.
        for (identity,x,target),a in zip(chunk,activations):
            pred=sum(w[d*h+h+j]*a[j] for j in range(h))+w[-1]
            outputs.append(pred); residual=pred-target; loss+=residual*residual/n
            dy=2*residual/n; grad[-1]+=dy
            for j in range(h):
                grad[d*h+h+j]+=dy*a[j]
                dz=dy*w[d*h+h+j]*(1-a[j]*a[j]); grad[d*h+j]+=dz
                for k in range(d): grad[j*d+k]+=dz*x[k]
    return checked_result({'loss':loss,'outputs':outputs,'gradients':grad,
            'parameters':[v-lr*g for v,g in zip(w,grad)],
            'sample_ids':[row[0] for row in data], 'microbatches':partitions})

def reference_step(p, data, lr=.03):
    """Independent whole-batch scalar reference, columnwise gradient reduction."""
    validate(p,data,lr)
    d,h=p['inputs'],p['hidden']; w=p['values']; n=len(data)
    a=[]; out=[]
    for _,x,_ in data:
        row=[]
        for j in range(h):
            z=w[d*h+j]
            for k in range(d): z+=x[k]*w[j*d+k]
            row.append(math.tanh(z))
        a.append(row)
        out.append(math.fsum(row[j]*w[d*h+h+j] for j in range(h))+w[-1])
    dy=[2*(y-row[2])/n for y,row in zip(out,data)]
    dz=[[dy[i]*w[d*h+h+j]*(1-a[i][j]**2) for j in range(h)] for i in range(n)]
    grad=[math.fsum(dz[i][j]*data[i][1][k] for i in range(n)) for j in range(h) for k in range(d)]
    grad += [math.fsum(dz[i][j] for i in range(n)) for j in range(h)]
    grad += [math.fsum(dy[i]*a[i][j] for i in range(n)) for j in range(h)]
    grad += [math.fsum(dy)]
    return checked_result({'loss':math.fsum((pred-row[2])**2 for pred,row in zip(out,data))/n,
            'outputs':out,'gradients':grad,'parameters':[v-lr*g for v,g in zip(w,grad)]})
