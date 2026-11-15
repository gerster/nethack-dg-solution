"""Check the imported bot configuration before reset; no game-state reads."""
import hashlib
import json
import os
from pathlib import Path
import sys


def _public(name):
    return name.isupper() and not name.startswith('_') and not (
        name.endswith(('_KEY', '_TOKEN')) or any(w in name for w in
        ('API_KEY', 'API_TOKEN', 'PASSWORD', 'SECRET')))


def _normalize(value):
    if isinstance(value, (set, frozenset)):
        return sorted(_normalize(x) for x in value)
    if isinstance(value, (list, tuple)):
        return [_normalize(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError('unsupported configuration value type')


def verify_runtime_config(root):
    directory = os.environ.get('JF_LOG_DIR')
    if not directory:
        return
    from autoascend import jf_config
    root, directory = Path(root).resolve(), Path(directory)
    flags = {k: _normalize(v) for k, v in vars(jf_config).items() if _public(k)}
    types = {k: type(v).__name__ for k, v in vars(jf_config).items() if _public(k)}
    sources = {name: str(Path(module.__file__).resolve())
               for name, module in tuple(sys.modules.items())
               if (name in ('bot', 'legacy_bot', 'arena_adapter', 'autoascend', 'decision1_bot', 'decision1_agent')
                   or name.startswith(('autoascend.', 'decision1_agent.')))
               and getattr(module, '__file__', None)}
    failures = ['module:' + name for name, path in sources.items()
                if not Path(path).is_relative_to(root)]
    launch = directory / 'launch.json'
    if launch.exists():
        expected = json.loads(launch.read_text())
        want = {k: v for k, v in expected['flags'].items() if _public(k)}
        missing = object()
        failures += ['flag:' + k for k in sorted(flags.keys() | want.keys())
                     if flags.get(k, missing) != want.get(k, missing)]
        if 'flag_types' in expected:
            failures += ['type:' + k for k in sorted(types.keys() | expected['flag_types'].keys())
                         if types.get(k) != expected['flag_types'].get(k)]
    receipt = dict(schema=1, pid=os.getpid(), status='mismatch' if failures else
                   'verified' if launch.exists() else 'unverified_no_launch',
                   flags=flags, flag_types=types, module_paths=sources,
                   config_source_sha256=hashlib.sha256(Path(jf_config.__file__).read_bytes()).hexdigest(),
                   failures=failures,
                   scope='Imported public configuration before game reset; no observations or engine truth.')
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'runtime-config-{os.getpid()}.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(receipt, indent=2) + '\n')
    temp.replace(target)
    if failures:
        raise RuntimeError('Runtime configuration preflight failed: ' + ', '.join(failures))
