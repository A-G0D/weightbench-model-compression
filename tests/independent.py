"""Reference check. Standard-library Python, no calls to the JavaScript implementation."""
import base64
import csv
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

report_path = Path(sys.argv[1] if len(sys.argv) > 1 else 'evidence/test.json')
report = json.loads(report_path.read_text())
assert report['config']['split'] == 'test'
source = Path('data/optdigits.tes')
assert hashlib.sha256(source.read_bytes()).hexdigest() == report['dataSHA256']
weights = Path('model/weights.f32').read_bytes()
assert hashlib.sha256(weights).hexdigest() == report['checkpointSHA256']
fp = struct.unpack('<3610f', weights)
with source.open() as f:
    data = [([int(a)/16 for a in row[:-1]], int(row[-1])) for row in csv.reader(f)]
n = len(data)
assert report['n'] == n == 1797


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-11), (actual, expected)


def decode(entry, code):
    buf = base64.b64decode(entry['base64'], validate=True)
    assert hashlib.sha256(buf).hexdigest() == entry['sha256']
    assert len(buf) == entry['bytes']
    if len(sys.argv) > 1:
        assert (report_path.parent / (entry['kind']+'.wbt')).read_bytes() == buf
    assert buf[:8] == b'WBT1' + bytes([code, 64, 48, 10])
    offset = 8

    def take(fmt):
        nonlocal offset
        values = struct.unpack_from('<'+fmt, buf, offset)
        offset += struct.calcsize('<'+fmt)
        return values

    layers = []
    for cols, rows, start, bias_start in [(64, 48, 0, 3552), (48, 10, 3072, 3600)]:
        bias = take(f'{rows}f')
        assert bias == fp[bias_start:bias_start+rows]
        size = cols * rows
        dense = list(fp[start:start+size])
        if code == 0:
            w = list(take(f'{size}f'))
            assert w == dense
        elif code == 1:
            ptr = take(f'{rows+1}H')
            indices = take(f'{ptr[-1]}B')
            values = take(f'{ptr[-1]}f')
            w = [0.0]*size
            for r in range(rows):
                for k in range(ptr[r], ptr[r+1]):
                    w[r*cols+indices[k]] = values[k]
            count = math.floor(size*report['config']['prune']/100 + 0.5)
            dropped = set(sorted(range(size), key=lambda i: abs(dense[i]))[:count])
            assert w == [0 if i in dropped else v for i,v in enumerate(dense)]
        else:
            scales = take(f'{rows}f')
            if code == 2:
                codes = take(f'{size}b')
                limit = 127
            else:
                packed = take(f'{size//2}B')
                codes = [c if c < 8 else c-16 for byte in packed for c in (byte%16, byte//16)]
                limit = 7
            w = []
            for r, scale in enumerate(scales):
                peak = max(map(abs, dense[r*cols:(r+1)*cols]))
                assert scale == struct.unpack('<f', struct.pack('<f', peak/limit or 1))[0]
                for i in range(r*cols, (r+1)*cols):
                    assert codes[i] == max(-limit, min(limit, math.floor(dense[i]/scale + 0.5)))
                    w.append(scale * codes[i])
        layers.append(([w[i:i+cols] for i in range(0,size,cols)], bias))
    assert offset == len(buf)
    return layers


def predict(layers, x):
    for i, (matrix, bias) in enumerate(layers):
        x = [math.sumprod(row, x) + b for row,b in zip(matrix,bias)]
        if i == 0:
            x = [max(z, 0.0) for z in x]
    p = [math.exp(z-max(x)) for z in x]
    total = sum(p)
    return x, [z/total for z in p], x.index(max(x))


assert [m['kind'] for m in report['models']] == ['dense', 'sparse', 'int8', 'int4']
for code, entry in enumerate(report['models']):
    layers = decode(entry,code)
    out = [predict(layers,x) for x,y in data]
    if code == 0:
        reference = out
    stats = entry['metrics']
    errors = [abs(a-b) for (z,_,_), (base,_,_) in zip(out,reference) for a,b in zip(z,base)]
    flat = [val for matrix,_ in layers for row in matrix for val in row]
    error_w = [abs(a-b) for a,b in zip(flat,fp)]
    for name, diffs in [('weight',error_w),('logit',errors)]:
        close(max(diffs),stats[name+'Max'])
        close(math.sqrt(sum(v*v for v in diffs)/len(diffs)),stats[name+'RMSE'])
    assert flat.count(0) == stats['zeros']
    confusion = [[0]*10 for _ in range(10)]
    bins = [[] for _ in range(10)]
    correct = fixes = lost = changed = 0
    loss = brier = 0.0
    for (_,p,label), (_,_,old), (_,y) in zip(out,reference,data):
        correct += label == y
        fixes += label == y != old
        lost += old == y != label
        changed += label != old
        confusion[y][label] += 1
        bins[min(9, int(10*max(p)))].append((label == y, max(p)))
        loss -= math.log(p[y])
        brier += sum((v-(j == y))**2 for j,v in enumerate(p))
    assert confusion == stats['confusion']
    assert (correct, fixes, lost, changed) == tuple(stats[k] for k in ['correct','fixed','lost','changed'])
    close(correct/n, stats['accuracy'])
    close(loss/n, stats['logLoss'])
    close(brier/n, stats['brier'])
    ece = 0
    for group, saved in zip(bins,stats['bins']):
        assert len(group) == saved['count']
        if group:
            acc, conf = (sum(col)/len(group) for col in zip(*group))
            close(acc,saved['accuracy'])
            close(conf,saved['confidence'])
            ece += len(group)*abs(acc-conf)
    close(ece/n,stats['ece'])
    times = sorted(entry['latency']['us'])
    assert len(times) == report['config']['rounds'] and min(times) > 0
    for q in [50,95]:
        close(times[math.ceil(len(times)*q/100)-1],entry['latency']['p'+str(q)])
    print(f"Independent PASS {entry['kind']}, {correct}/{n} correct, ECE {ece/n:.6f}")
