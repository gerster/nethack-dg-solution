#!/usr/bin/env python3
"""Build autoascend.combat._fasttactical C++17 extension."""
import os
import platform
import shutil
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

    cxx = os.environ.get('CXX') or shutil.which('clang++') or shutil.which('g++') or shutil.which('c++')
    if not cxx:
        raise RuntimeError('No C++17 compiler found (set CXX or install clang++/g++)')

    cmd = [cxx, '-std=c++17', '-O3', '-flto', '-shared', '-fPIC']
    if sys.platform == 'darwin':
        if platform.machine() == 'arm64':
            cmd.append('-mcpu=native')
        cmd += ['-undefined', 'dynamic_lookup']
    cmd += [f'-I{py_inc}', f'-I{np_inc}', str(src), '-o', str(out)]
    print('Building:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f'Built {out} ({out.stat().st_size} bytes)')


if __name__ == '__main__':
    main()
