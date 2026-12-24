"""Actual arena environment hook, two resets, unchanged installed library."""
import hashlib
import json
import os
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT.parent
_paths = [str(ROOT), str(REPO_ROOT)]
if os.environ.get('NETHACKERS_SRC'):
    _paths.append(os.environ['NETHACKERS_SRC'])
sys.path[:0] = _paths
from native_interface.arena_hook import install
from native_interface.transport import decode
from shadow_check import WORK
from nethackers.arena.environment import NLEEnvironment
from nethackers.contracts.models import TrajectorySpec
from nle import nethack
from nle.nethack import nethack as runtime


def main():
    installed=Path(runtime.DLPATH);before=hashlib.sha256(installed.read_bytes()).hexdigest()
    library=WORK/'build/libnethack.so';digest=hashlib.sha256(library.read_bytes()).hexdigest()
    install(NLEEnvironment,library,WORK/'build/dat',digest)
    env=NLEEnvironment(100,50,'val-dwa-law-fem')
    sessions=[]
    try:
        for _ in range(2):
            obs=env.reset(TrajectorySpec(7,7,7,7,0));request=decode(obs);sessions.append(request['session'])
            action=tuple(nethack.ACTIONS).index(nethack.actions.Command.SEARCH)
            previous_turn=int(obs['blstats'][20])
            result=env.step(action)
            assert decode(result[0])['session']==sessions[-1]
            assert result[0]['blstats'][20]>previous_turn
        assert sessions[0]!=sessions[1]
        from probe_prize.oracle import PrizeOracle
        try:
            PrizeOracle(env)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Baseline manifest accepted different engine')
        oracle=PrizeOracle(env, validation_manifest=ROOT/'evals/public_native_interface_prize_abi_v1/validated_abi.json')
        assert not oracle.flag()

    finally:
        env.close()
    assert hashlib.sha256(installed.read_bytes()).hexdigest()==before
    receipt={'schema':1,'real_arena_environment_hook':True,'two_resets':True,
        'distinct_sessions':True,'ordinary_search':True,'installed_unchanged':True,
        'library_sha256':digest,'separate_prize_abi_manifest_accepted':True,
        'baseline_manifest_rejects_different_engine':True,'limitations':['No complete bot game or efficacy evidence']}
    (WORK/'arena_hook_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))

if __name__=='__main__':main()
