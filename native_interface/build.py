"""Build isolated NLE with correctly pinned FetchContent dependencies."""
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
WORK = BASE / '_work'
cmake = ROOT / '.venv/lib/python3.12/site-packages/cmake/data/bin/cmake'
source = WORK / 'source'
# Upstream uses unsupported GIT_HASH; FetchContent otherwise checks out HEAD.
# Correct only our disposable copy, retaining the reference tree unchanged.
config = source / 'CMakeLists.txt'
text = config.read_text().replace('GIT_HASH ', 'GIT_TAG ')
config.write_text(text)
subprocess.run([str(cmake), '-S', str(source), '-B', str(WORK / 'build'),
    '-DCMAKE_BUILD_TYPE=Release', '-DNLE_VERSION=1.3.0',
    '-DFETCHCONTENT_UPDATES_DISCONNECTED=ON',
    '-DHACKDIR=' + str(WORK / 'hackdir')], check=True)
subprocess.run([str(cmake), '--build', str(WORK / 'build'), '--target', 'nethack', '-j', '8'], check=True)
