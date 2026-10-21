"""Opt-in public-observation/action parity audit; never reads native memory."""
import hashlib
import json
import os
import itertools

_GAME_SERIAL = itertools.count(1)
from pathlib import Path
from native_interface.transport import decode
from native_interface.inventory import from_observation

class Audit:
    def __init__(self, prefix=False, session=None):
        self.history=hashlib.sha256();self.actions=hashlib.sha256()
        self.prefix = bool(prefix); self.session = session; self.game_serial = next(_GAME_SERIAL)
        self.prefix_path = None
        self.frames=0;self.row_checks=0;self.unavailable=0
        self.live_history=hashlib.sha256();self.fields={}
    def observe(self, observation, action=None, terminal=False):
        if action is not None:self.actions.update(int(action).to_bytes(4,'little',signed=True))
        for key,value in sorted(observation.items()):
            if key.startswith('public_native_'):continue
            metadata=json.dumps([key,str(value.dtype),list(value.shape)],separators=(',',':')).encode()
            chunk=len(metadata).to_bytes(4,'little')+metadata+value.tobytes()
            self.history.update(chunk)
            self.fields.setdefault(key,hashlib.sha256()).update(chunk)
            if not terminal:self.live_history.update(chunk)
        inventory=from_observation(observation,decode(observation))
        if inventory is not None:
            if inventory['available']:
                public={int(k):bytes(v).decode().strip('\0') for k,v in zip(observation['inv_letters'],observation['inv_strs']) if k}
                if {x['letter']:x['display'] for x in inventory['items']}!=public:
                    raise ValueError('Native inventory differs from public NLE inventory')
                self.row_checks+=1
            else:self.unavailable+=1
        self.frames+=1
        directory=os.environ.get('JF_LOG_DIR')
        if self.prefix and directory:
            if self.prefix_path is None:
                self.prefix_path = Path(directory)/f'public-prefix-{os.getpid()}-{self.game_serial}.jsonl'
                with self.prefix_path.open('x') as stream:
                    stream.write(json.dumps({'schema':1,'session':self.session,'game_serial':self.game_serial,
                        'scope':'All ordinary public observation bytes and input actions; excludes synthetic public_native fields'})+'\n')
            with self.prefix_path.open('a') as stream:
                stream.write(json.dumps({'frame':self.frames,'action':None if action is None else int(action),
                    'public_sha256':self.history.hexdigest(),'actions_sha256':self.actions.hexdigest(),
                    'terminal':bool(terminal)},separators=(',',':'))+'\n')
        if directory and (terminal or self.frames%1000==0):
            path=Path(directory)/f'native-inventory-audit-{os.getpid()}.json'
            packet={'frames':self.frames,'row_checks':self.row_checks,'unavailable':self.unavailable,'terminal':bool(terminal),'public_history_sha256':self.history.hexdigest(),'actions_sha256':self.actions.hexdigest(),'live_public_history_sha256':self.live_history.hexdigest(),'field_history_sha256':{key:value.hexdigest() for key,value in self.fields.items()}}
            if terminal:
                import numpy as np
                np.savez_compressed(path.with_suffix('.npz'),**{k:v for k,v in observation.items() if not k.startswith('public_native_')})
            temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(packet)+'\n');temporary.replace(path)
