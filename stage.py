#!/usr/bin/env python3
"""Stage public model files locally. Reuse verified downloads and resume partial files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / 'weights.json').read_text())
TIERS = {'1.90': '1.9bpw', '3.15': '3.15bpw'}

def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec['size']:
        return False
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(8 << 20), b''):
            sha.update(buf)
    return sha.hexdigest() == spec['sha256']

def subset(tiers, bread, mtp=True):
    return {k:v for k,v in SOURCES.items()
            if k == 'tokenizer.json' or (bread and k == 'adapter_model.safetensors')
            or (k.split('/')[0] in tiers and (mtp or not k.endswith('/s125.strata')))}

def stage(root, files, offline=False):
    root.mkdir(exist_ok=True, parents=True)
    total = sum(v['size'] for k,v in files.items() if not (root/k).exists())
    for name in files:
        p = root/(name+'.partial')
        if not (root/name).exists() and p.exists():
            total -= min(p.stat().st_size, files[name]['size'])
    if not offline and total > shutil.disk_usage(root).free:
        raise SystemExit('Insufficient disk space. Remaining downloads need %.2f GiB.' % (total / 2**30))
    for name, spec in files.items():
        path = root/name
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            if not valid(path, spec):
                raise SystemExit('Existing file failed verification. Move it aside before retrying: '+str(path))
        else:
            if offline:
                raise SystemExit('Missing '+name+'. Run stage.py first.')
            tmp = path.with_suffix(path.suffix+'.partial')
            url = 'https://huggingface.co/{repo}/resolve/{revision}/{file}'.format(**spec)
            if not tmp.exists() or tmp.stat().st_size < spec['size']:
                print('Downloading', name, flush=True)
                subprocess.run(['curl','-fL','--proto','=https','--retry','5','--connect-timeout','20',
                                '--speed-limit','1024','--speed-time','90','-C','-','-o',str(tmp),url], check=True)
            if not valid(tmp,spec):
                raise SystemExit('SHA-256 mismatch. Move the partial file aside and retry: '+str(tmp))
            tmp.rename(path)
        print('SHA-256 OK', name, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,default=HERE/'models')
    p.add_argument('--tier',choices=list(TIERS))
    p.add_argument('--breadchonk',action='store_true',help='also stage the 73 MB optional adapter')
    p.add_argument('--verify-only',action='store_true')
    a = p.parse_args()
    stage(a.models,subset([TIERS[a.tier]] if a.tier else list(TIERS.values()),a.breadchonk),a.verify_only)
