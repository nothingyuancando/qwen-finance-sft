"""Run MLX-LM SFT in-process and record actual wall time and MLX peak allocation."""
import argparse
import hashlib
import json
import runpy
import sys
import time
from pathlib import Path

import yaml


def main():
    import mlx.core as mx
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    if Path(cfg['adapter_path']).exists() or a.report.exists():
        raise ValueError('New checkpoint and report paths required')
    started, status = time.monotonic(), 'failed'
    try:
        sys.argv = ['mlx_lm.lora', '--config', str(a.config)]
        runpy.run_module('mlx_lm.lora', run_name='__main__')
        status = 'complete'
    finally:
        report = {'status': status, 'wall_seconds_including_validation': time.monotonic() - started,
                  'mlx_peak_memory_bytes': mx.get_peak_memory(), 'config': cfg,
                  'config_sha256': hashlib.sha256(a.config.read_bytes()).hexdigest()}
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
