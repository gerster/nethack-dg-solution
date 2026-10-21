"""Explicit process-local arena hook. Never installed by import."""
import ctypes
import hashlib
from pathlib import Path
from native_interface.transport import Producer


def reader(path, symbol="nle_public_request_json"):
    # Resolve against already-loaded NLE. Do not retain a second dlopen reference:
    # NLE must be able to unload/reset the engine between games.
    import _ctypes
    dll = ctypes.CDLL(path)
    address = ctypes.cast(getattr(dll,symbol), ctypes.c_void_p).value
    getter = ctypes.CFUNCTYPE(ctypes.c_char_p)(address)
    _ctypes.dlclose(dll._handle)
    return getter


def install(environment_class, library, hackdir, expected_sha256, inventory_shadow=False, inventory_audit=False, prefix_audit=False):
    from nle import nethack as public_nethack
    from nle.nethack import nethack as runtime
    library, hackdir = Path(library).resolve(), Path(hackdir).resolve()
    if hashlib.sha256(library.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('Native interface library hash mismatch')
    if not (hackdir/'nhdat').is_file():
        raise ValueError('Native interface nhdat missing')
    if getattr(environment_class,'_public_native_installed',False):
        raise ValueError('Native interface hook already installed')
    original_nethack = public_nethack.Nethack
    original_reset, original_step = environment_class.reset, environment_class.step
    import os
    os.environ['NLE_PUBLIC_SHADOW'] = '1'
    runtime.DLPATH = str(library)
    def construct(*args,**kwargs):
        kwargs['hackdir'] = str(hackdir)
        return original_nethack(*args,**kwargs)
    public_nethack.Nethack = construct
    def reset(self,*args,**kwargs):
        self._public_native_producer = None
        observation = original_reset(self,*args,**kwargs)
        native = self._env.nethack
        self._public_native_producer = Producer(reader(native.dlpath),
            reader(native.dlpath,"nle_public_inventory_json") if inventory_shadow else None)
        output = self._public_native_producer.attach(observation)
        if inventory_audit:
            from native_interface.inventory_audit import Audit
            self._inventory_audit = Audit(prefix=prefix_audit, session=self._public_native_producer._session)
            self._inventory_audit.observe(output)
        return output
    def step(self,action):
        result = original_step(self,action)
        observation = self._public_native_producer.attach(result[0])
        if inventory_audit:
            self._inventory_audit.observe(observation,action,terminal=result[2])
        return (observation,*result[1:])
    environment_class.reset, environment_class.step = reset, step
    environment_class._public_native_installed = True
