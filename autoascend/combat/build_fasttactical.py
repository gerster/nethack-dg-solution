#!/usr/bin/env python3
"""Build autoascend.combat._fasttactical with native Apple M4 (-O3 -mcpu=apple-m4 -flto)."""
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np


def main() -> None:
    here = Path(__file__).resolve().parent
    src = here / '_fasttactical.cpp'
    ext = sysconfig.get_config_var('EXT_SUFFIX') or '.so'
    out = here / f'_fasttactical{ext}'
    py_inc = sysconfig.get_path('include')
    np_inc = np.get_include()

    cmd = ['clang++', '-std=c++17', '-O3', '-flto', '-shared', '-fPIC']
    if sys.platform == 'darwin' and platform.machine() == 'arm64':
        cmd += ['-mcpu=apple-m4', '-undefined', 'dynamic_lookup']
    cmd += [f'-I{py_inc}', f'-I{np_inc}', str(src), '-o', str(out)]
    print('Building:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f'Built {out} ({out.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
