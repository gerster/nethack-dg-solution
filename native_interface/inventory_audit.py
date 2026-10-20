"""Opt-in public-observation/action parity audit; never reads native memory."""
import hashlib
import json
import os
from pathlib import Path
from native_interface.transport import decode
from native_interface.inventory import from_observation

class Audit:
    def __init__(self):
        self.history=hashlib.sha256();self.actions=hashlib.sha256()
        self.frames=0;self.row_checks=0;self.unavailable=0
    def observe(self, observation, action=None, terminal=False):
        if action is not None:self.actions.update(int(action).to_bytes(4,'little',signed=True))
        for key,value in sorted(observation.items()):
            if key.startswith('public_native_'):continue
            metadata=json.dumps([key,str(value.dtype),list(value.shape)],separators=(',',':')).encode()
            self.history.update(len(metadata).to_bytes(4,'little'));self.history.update(metadata);self.history.update(value.tobytes())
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
        if directory and (terminal or self.frames%1000==0):
            path=Path(directory)/f'native-inventory-audit-{os.getpid()}.json'
            packet={'frames':self.frames,'row_checks':self.row_checks,'unavailable':self.unavailable,'terminal':bool(terminal),'public_history_sha256':self.history.hexdigest(),'actions_sha256':self.actions.hexdigest()}
            temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(packet)+'\n');temporary.replace(path)
