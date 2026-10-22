"""Explicit pinned native-interface process activation; composed by prize hook."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import sys

config_path = os.environ.get('JF_NATIVE_INTERFACE_CONFIG')
if config_path and importlib.util.find_spec('nle') is not None:
    try:
        path = Path(config_path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != os.environ['JF_NATIVE_INTERFACE_CONFIG_SHA']:
            raise RuntimeError('Native interface configuration hash mismatch')
        config = json.loads(path.read_text())
        for filename, digest in config['files'].items():
            if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Frozen native interface file changed: ' + filename)
        deterministic_birthday = config.get('deterministic_birthday',False)
        if type(deterministic_birthday) is not bool:
            raise RuntimeError('Invalid birthday normalization setting')
        if deterministic_birthday:
            os.environ['NLE_DETERMINISTIC_BIRTHDAY'] = '1'
        else:
            os.environ.pop('NLE_DETERMINISTIC_BIRTHDAY',None)
        prefix_audit = config.get('prefix_audit', False)
        if type(prefix_audit) is not bool:
            raise RuntimeError('Invalid prefix audit setting')
        sys.path.insert(0, config['python'])
        from native_interface.arena_hook import install
        from nethackers.arena.environment import NLEEnvironment
        install(NLEEnvironment, config['library'], config['hackdir'], config['engine_sha256'],
            inventory_shadow=config.get('inventory_shadow',False),
            inventory_audit=config.get('inventory_audit',False), prefix_audit=prefix_audit)
        if os.environ.get('JF_PRIZE_ABI_MANIFEST') != config['prize_manifest']:
            raise RuntimeError('Native interface prize validation manifest mismatch')
        directory = os.environ.get('JF_LOG_DIR')
        if directory:
            output = Path(directory) / f'native-interface-runtime-{os.getpid()}.json'
            output.write_text(json.dumps({'status':'installed','pid':os.getpid(),
                'config_sha256':os.environ['JF_NATIVE_INTERFACE_CONFIG_SHA'],
                'engine_sha256':config['engine_sha256'],'inventory_shadow':config.get('inventory_shadow',False),'prefix_audit':prefix_audit,'deterministic_birthday':deterministic_birthday,'prize_manifest':config['prize_manifest']})+'\n')
    except BaseException as error:
        # Python normally swallows sitecustomize exceptions: fail closed instead.
        print('Native interface activation failed: ' + str(error), file=sys.stderr)
        os._exit(78)
