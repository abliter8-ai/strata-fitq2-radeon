#!/usr/bin/env python3
"""Replay the measured expert histogram against actual FITQ2 slab sizes."""
import argparse
import csv
import json
from pathlib import Path
import struct

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('hot_gib', type=float, help='hot region only, excluding scratch, KV and fixed weights')
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--tier', choices=['1.90', '3.15'], default='1.90')
mode.add_argument('--model', type=Path, help='read expert lengths directly from a local .strata file')
args = parser.parse_args()
if not 0 < args.hot_gib <= 128:
    parser.error('expected a positive hot region of at most 128 GiB')
if args.model:
    with args.model.open('rb') as f:
        header = f.read(4096)
        if header[:8] != b'STRATA\0\1':
            parser.error('invalid .strata header')
        offset, length = struct.unpack_from('<QQ', header, 32 + 3 * 64)
        if length != 28 * 512 * 32:
            parser.error('expected 28 layers and 512 experts per layer')
        f.seek(offset)
        slabs = f.read(length)
        sizes = {(l, e): q & 0xFFFFFFFF for e, a, b, _, _, q, l, _ in struct.iter_unpack('<HBBIQQII', slabs)
                 if 64 <= a < 80 and 64 <= b < 80}
else:
    # Plain integer lengths only. No weights or activation data.
    file = 'slab_sizes_315.txt' if args.tier == '3.15' else 'slab_sizes.txt'
    sizes = {divmod(i, 512): int(n) for i, n in enumerate((here / file).read_text().split())}
with (here / 'public_expert_counts.tsv').open() as f:
    rows = csv.DictReader(f, delimiter='\t')
    counts = {(int(r['layer']), int(r['expert'])): int(r['count']) for r in rows}
if len(sizes) != 14336 or set(sizes) != set(counts) or min(sizes.values()) < 1:
    parser.error('expert map mismatch')
sums = [sum(counts[l, e] for e in range(512)) for l in range(28)]
def estimate(weighted):
    def rank(idx):
        if not weighted:
            return 1 / sizes[idx]
        return (counts[idx] + .001) / (sums[idx[0]] + .512) / sizes[idx]
    used = hits = n = 0
    for idx in sorted(sizes, key=rank, reverse=True):
        if used + sizes[idx] > int(args.hot_gib * 2**30):
            break
        used += sizes[idx]
        hits += counts[idx]
        n += 1
    cold = sorted(sizes, key=rank, reverse=True)[n:]
    cold_bytes = sum(counts[i] * sizes[i] for i in cold)
    return dict(experts=n, bytes=used, selection_pct=round(100 * hits / sum(sums), 3),
                cold_gib=round((sum(sizes.values()) - used) / 2**30, 3),
                cold_mib_per_token=round(cold_bytes * 280 / sum(sums) / 2**20, 2))
print(json.dumps(dict(hot_gib=args.hot_gib, selections=sum(counts.values()), uniform=estimate(False),
                      frequency_per_byte=estimate(True)), indent=2))
