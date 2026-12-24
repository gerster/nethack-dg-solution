"""Reuse fixed native meal/handoff controls with opt-in public native wielding."""
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
from nle.nethack import nethack
from agent_bridge import AgentBridge
from shadow_check import WORK

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT.parent
sys.path[:0] = [str(ROOT), str(REPO_ROOT)]
import native_weapon_loss_check as fixture


def main():
    flags = ('HAIKU_ITEMS','HAIKU_HUNGER_PLANNING','DEEPSEEK_STRATEGIC','DEEPSEEK_INTENSIVE','GEMINI_CACHED_CORE')
    for flag in flags:
        setattr(fixture.jf_config, flag, False)
    real_nethack, real_env, real_agent = nethack.Nethack, fixture.NLE, fixture.Agent
    current = {}
    def isolated(*args, **kwargs):
        kwargs['hackdir'] = str(WORK / 'build/dat')
        return real_nethack(*args, **kwargs)
    def environment(*args, **kwargs):
        env = real_env(*args, **kwargs)
        current['env'] = env
        return env
    def agent(env, *args, **kwargs):
        dll = ctypes.CDLL(current['env'].nethack.dlpath)
        getter = dll.nle_public_request_json; getter.restype = ctypes.c_char_p
        bridge = AgentBridge(env.step, getter)
        current['bridge'], current['dll'] = bridge, dll
        return real_agent(bridge, *args, **kwargs)
    cases = [('fried_handoff', {'recover':True,'handoff':True}),
             ('boiled_control', {'variety':'boiled','recover':True,'handoff':True}),
             ('welded_control', {'welded':True,'recover':True,'handoff':True}),
             ('passive_eye_competing_throw', {'recover':True,'handoff':True,'passive_eye':True,'competing_throw':True})]
    rows = []
    with patch.dict(os.environ, {'NLE_PUBLIC_SHADOW':'1'}), patch.object(nethack, 'DLPATH', str(WORK / 'build/libnethack.so')), patch('nle.env.base.nethack.Nethack', isolated), patch.object(fixture, 'NLE', environment), patch.object(fixture, 'Agent', agent):
        for name, kwargs in cases:
            result = fixture.run(**kwargs)
            result['case'] = name
            result['native_bound_wield_inputs'] = current['bridge'].bound_inputs
            rows.append(result)
            print(json.dumps({'case':name, 'outcome':result['recovery_outcome'],
                'native_bound_wield_inputs':result['native_bound_wield_inputs']}), flush=True)
    assert rows[0]['recovery_outcome'] == 'verified_wielded'
    assert rows[0]['native_bound_wield_inputs'] >= 2
    assert rows[-1]['recovery_outcome'] == 'verified_wielded'
    assert all(r['advisor_calls'] == 0 for r in rows)
    assert all(r['recovery_outcome'] != 'verified_wielded' for r in rows[1:3])
    receipt = {'schema':1, 'rows':rows,
        'source_fixture_sha256':hashlib.sha256((ROOT/'native_weapon_loss_check.py').read_bytes()).hexdigest(),
        'native_library_sha256':hashlib.sha256((WORK/'build/libnethack.so').read_bytes()).hexdigest(),
        'advisor_flags':{f:getattr(fixture.jf_config,f) for f in flags},
        'limitations':['Fixed wizard meal setup; not exact historical trajectory',
            'No active-threat control in this run', 'No production arena transport or fullgame efficacy evidence']}
    (WORK/'fried_recovery_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__ == '__main__':
    main()
