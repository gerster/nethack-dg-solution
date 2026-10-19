"""Prepare an isolated NLE source copy, without altering installed/reference code."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'references/nle-1.3.0'
WORK = Path(__file__).resolve().parent / '_work'

def prepare():
    destination = WORK / 'source'
    if destination.exists():
        raise SystemExit('Refusing to overwrite an existing isolated source tree')
    files = sorted(p for p in SOURCE.rglob('*') if p.is_file() and '.git' not in p.parts)
    hashes = {str(p.relative_to(SOURCE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    WORK.mkdir(exist_ok=True)
    shutil.copytree(SOURCE, destination, ignore=shutil.ignore_patterns('.git', '__pycache__'))
    manifest = {'schema': 1, 'source': str(SOURCE), 'files': hashes,
                'source_digest': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                'purpose': 'public prompt shadow instrumentation; no runtime consumer',
                'installed_runtime_modified': False}
    (WORK / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'source_files': len(hashes), 'source_digest': manifest['source_digest'],
                      'isolated_source': str(destination)}))

if __name__ == '__main__':
    prepare()
