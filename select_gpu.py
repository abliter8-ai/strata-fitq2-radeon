"""Resolve a HIP target and recheck the visible PCI device before dispatch."""
from pathlib import Path
import os
import subprocess
import sys
import time

SUPPORTED = {'gfx1030', 'gfx1100', 'gfx1151', 'gfx1200'}

def devices(probe, env):
    raw = subprocess.check_output([probe, '--devices'], env=env, text=True, timeout=30)
    return [(int(i), arch.split(':')[0], bus.lower(), int(vram))
            for i,arch,bus,vram in (s.split() for s in raw.splitlines())]

def select(rows, targets):
    options = [d for d in rows if d[1] in targets]
    if len(options) != 1:
        raise SystemExit('Select one supported GPU with GPU_ARCH or ROCR_VISIBLE_DEVICES. '
                         'Visible targets: ' + ', '.join(d[1] for d in rows))
    return options[0]

def isolate(probe, env):
    if env.get('HSA_OVERRIDE_GFX_VERSION'):
        raise SystemExit('Unset HSA_OVERRIDE_GFX_VERSION to test the actual device.')
    requested = set(env.get('GPU_ARCH', '').split()) or SUPPORTED
    if not requested.issubset(SUPPORTED):
        raise SystemExit('Unexpected GPU_ARCH')
    rows = devices(probe, env)
    idx, arch, bus, vram = select(rows, requested)
    if len(rows) > 1:
        if any(env.get(k) for k in ('HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')):
            raise SystemExit('Select a single device with the existing visibility mask.')
        mask = env.get('ROCR_VISIBLE_DEVICES', '')
        env['ROCR_VISIBLE_DEVICES'] = mask.split(',')[idx] if mask else str(idx)
    if devices(probe, env) != [(0, arch, bus, vram)]:
        raise SystemExit('HIP device selection changed. Verify ROCR_VISIBLE_DEVICES.')
    return arch, bus, vram

def power_status(bus):
    root = Path('/sys/bus/pci/devices') / bus
    if not root.is_dir():
        return 'PCI entry unavailable'
    try:
        return (root / 'power/runtime_status').read_text().strip()
    except OSError:
        return 'runtime status unavailable'

def run():
    probe, fixture, result = sys.argv[1:]
    idle = int(os.environ.get('TEST_IDLE_SECONDS') or '0')
    if not 0 <= idle <= 86400:
        raise SystemExit('TEST_IDLE_SECONDS must be between 0 and 86400.')
    env = os.environ.copy()
    arch, bus, vram = isolate(probe, env)
    print('Selected', arch, 'after PCI device check', flush=True)
    subprocess.run([probe, fixture, result], env=env, check=True, timeout=120)
    if not idle:
        return
    print('GPU test process closed. Waiting', idle, 'seconds.', flush=True)
    time.sleep(idle)
    print('Runtime state before reopening:', power_status(bus), flush=True)
    start = time.monotonic()
    if devices(probe, env) != [(0, arch, bus, vram)]:
        raise SystemExit('The same GPU did not return after idle. No fallback attempted.')
    print('Same GPU visible after %.3f seconds.' % (time.monotonic()-start), flush=True)
    wake = Path(result).with_name('wake.json')
    subprocess.run([probe, fixture, str(wake)], env=env, check=True, timeout=120)
    if not wake.exists():
        raise SystemExit('Missing post-idle result')
    print('Post-idle checks passed. Include wake.json with the initial result.')

if __name__ == '__main__':
    try:
        run()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print('HIP probe or computation failed:', e, file=sys.stderr)
        sys.exit(2)
