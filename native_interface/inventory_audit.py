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
                # NLE win/rl/winrl.cc:382-395 copies at most the array's
                # row width (nletypes.h:15: 80 bytes), without a trailing NUL
                # when full. Compare that exact public projection, retaining
                # full structured descriptions for their existing consumers.
                width = observation['inv_strs'].shape[1]
                public={int(k):bytes(v).rstrip(b'\0') for k,v in zip(observation['inv_letters'],observation['inv_strs']) if k}
                projected={x['letter']:x['display'].encode()[:width] for x in inventory['items']}
                if projected!=public:
                    self._save_mismatch(observation, action, terminal, inventory, public, projected)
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
        if directory and (terminal or self.frames == 1 or self.frames%1000==0):
            path=Path(directory)/f'native-inventory-audit-{os.getpid()}-{self.game_serial}.json'
            latest=Path(directory)/f'native-inventory-audit-{os.getpid()}.json'
            packet={'schema':2,'session':self.session,'game_serial':self.game_serial,
                    'audit_path':str(path),'terminal_observation_path':str(path.with_suffix('.npz')) if terminal else None,
                    'prefix_path':str(self.prefix_path) if self.prefix_path is not None else None,'frames':self.frames,'row_checks':self.row_checks,'unavailable':self.unavailable,'terminal':bool(terminal),'public_history_sha256':self.history.hexdigest(),'actions_sha256':self.actions.hexdigest(),'live_public_history_sha256':self.live_history.hexdigest(),'field_history_sha256':{key:value.hexdigest() for key,value in self.fields.items()}}
            if terminal:
                import numpy as np
                np.savez_compressed(path.with_suffix('.npz'),**{k:v for k,v in observation.items() if not k.startswith('public_native_')})
                # Keep the old latest-worker name for existing single-game readers.
                # Copy bytes: a hard link would let a later reset truncate the archive.
                import shutil
                shutil.copyfile(path.with_suffix('.npz'), latest.with_suffix('.npz'))
            payload=json.dumps(packet)+'\n'
            for destination in (path, latest):
                temporary=destination.with_suffix('.tmp')
                temporary.write_text(payload);temporary.replace(destination)

    def _save_mismatch(self, observation, action, terminal, inventory, public, projected):
        """Save the divergent public frame before refusing it; no engine reads."""
        directory = os.environ.get('JF_LOG_DIR')
        if not directory:
            return
        import numpy as np
        path = Path(directory)/f'native-inventory-mismatch-{os.getpid()}-{self.game_serial}-{self.frames+1}'
        np.savez_compressed(path.with_suffix('.npz'), **observation)
        packet = dict(schema=1, session=self.session, game_serial=self.game_serial,
                      frame=self.frames+1, action=None if action is None else int(action),
                      terminal=bool(terminal), inventory=inventory,
                      public_rows={str(k):v.hex() for k,v in public.items()},
                      projected_native_rows={str(k):v.hex() for k,v in projected.items()},
                      observation_path=str(path.with_suffix('.npz')),
                      scope='Public observation bytes and structured player-public inventory only; diagnostic refusal, not successful parity or terminal receipt.')
        path.with_suffix('.json').write_text(json.dumps(packet, sort_keys=True)+'\n')
