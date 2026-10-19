"""Load only the isolated native library; emit public smoke/provenance receipt."""
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
from nle.nethack import nethack

BASE = Path(__file__).resolve().parent
WORK = BASE / '_work'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    library = WORK / 'build/libnethack.so'
    installed = Path(nethack.DLPATH)
    before = digest(installed)
    with patch.object(nethack, 'DLPATH', str(library)):
        game = nethack.Nethack(observation_keys=('message', 'blstats', 'misc'),
            playername='Agent-val-dwa-law-fem', ttyrec=None,
            hackdir=str(WORK / 'build/dat'), copy=True)
        try:
            game.set_initial_seeds(7, 7, False)
            obs = game.reset()
            frames = []
            for key in [32] * 8 + [46] * 5:
                obs, done = game.step(key)
                frames.append({'turn': int(obs[1][20]), 'misc': obs[2].tolist()})
                if done:
                    break
        finally:
            game.close()
    assert digest(installed) == before
    dependencies = {}
    for name in ('pybind11', 'deboost_context', 'bzip2'):
        path = WORK / 'build/_deps' / (name + '-src')
        dependencies[name] = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    receipt = {'schema': 1, 'kind': 'unmodified isolated native load smoke',
        'source_digest': json.loads((WORK / 'source_manifest.json').read_text())['source_digest'],
        'library_sha256': digest(library), 'installed_library_sha256': before,
        'installed_unchanged': True, 'dependencies': dependencies, 'frames': frames,
        'prompt_instrumentation': False, 'gameplay_efficacy': 'NOT_TESTED'}
    (WORK / 'load_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))

if __name__ == '__main__':
    main()
