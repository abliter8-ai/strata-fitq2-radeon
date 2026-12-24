"""Generate synthetic FITQ2 tensors with the 1.9 tier's shapes and code IDs."""
from pathlib import Path
from random import Random
from struct import pack
import sys

rng = Random(606)
codes = {20150: (4, 6), 20175: (5, 7), 2020: (6, 8), 10345: (11, 18)}

def matrix(n, k, code):
    bits = codes[code][1]
    trellis = rng.getrandbits(n * k * bits // 4).to_bytes(n * k * bits // 32, 'little')
    signs = b''.join(pack('<e', rng.choice((-1., 1.))) for _ in range(k + n))
    return trellis + signs + b''.join(pack('<f', rng.uniform(.002, .008)) for _ in range(n))

def bf16(n):
    return b''.join(pack('<f', rng.uniform(-.01, .01))[2:] for _ in range(n))

with Path(sys.argv[1]).open('wb') as f:
    f.write(pack('<6I', 3, 1, 10345, 0, 256, 3072))
    for expert, code in ((0, 2020), (1, 20175), (10, 20150)):
        tag = 64 + codes[code][0]
        w1, w2 = matrix(4096, 768, code), matrix(768, 4096, code)
        f.write(pack('<7I', expert, tag, tag, code, code, len(w1), len(w1) + len(w2)))
        f.write(w1 + w2)
    f.write(pack('<3I', 3072, 4096, 3) + bf16(4096 * 3) + bf16(3072 * 3))
    dense = matrix(256, 3072, 10345)
    f.write(pack('<I', len(dense)) + dense)
