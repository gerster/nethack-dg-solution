"""Actual AutoAscend inventory drop/pickup/wield through isolated native bridge."""
import ctypes
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
from nle.env.base import NLE
from nle.nethack import nethack
from agent_bridge import AgentBridge
from shadow_check import WORK

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT.parent
sys.path[:0] = [str(ROOT), str(REPO_ROOT)]
from public_buc_agent_control import KEYS
from autoascend.agent import Agent
from autoascend import jf_config
from autoascend.meal_equipment import identity


def main():
    flags = ('HAIKU_ITEMS','HAIKU_HUNGER_PLANNING','DEEPSEEK_STRATEGIC','DEEPSEEK_INTENSIVE','GEMINI_CACHED_CORE')
    for flag in flags:
        setattr(jf_config, flag, False)
    real = nethack.Nethack
    def isolated(*args, **kwargs):
        kwargs['hackdir'] = str(WORK / 'build/dat')
        return real(*args, **kwargs)
    with patch.dict(os.environ, {'NLE_PUBLIC_SHADOW': '1'}), patch.object(nethack, 'DLPATH', str(WORK / 'build/libnethack.so')), patch('nle.env.base.nethack.Nethack', isolated):
        env = NLE(character='val-dwa-law-fem', actions=list(range(256)), observation_keys=KEYS,
            options=('pettype:none', 'implicit_uncursed'), allow_all_modes=True,
            allow_all_yn_questions=True, spawn_monsters=False)
        try:
            env.seed(7,7)
            obs = env.reset(); obs = obs[0] if isinstance(obs, tuple) else obs
            dll = ctypes.CDLL(env.nethack.dlpath)
            getter = dll.nle_public_request_json; getter.restype = ctypes.c_char_p
            bridge = AgentBridge(env.step, getter)
            agent = Agent(bridge, seed=0)
            agent.update({k:v.copy() for k,v in obs.items()})
            agent.character.parse(); agent.inventory.items.update(force=True)
            logs = []; agent.log = logs.append
            sword = agent.inventory.items.main_hand
            expected = identity(sword)
            agent.inventory.drop([sword])
            agent.inventory.items.update(force=True)
            assert agent.inventory.items.main_hand is None
            agent.inventory.items_below_me = None
            agent.inventory.letters_below_me = None
            agent.inventory.engraving_below_me = None
            agent.inventory.get_items_below_me()
            matches = [item for item in agent.inventory.items_below_me if identity(item) == expected]
            assert len(matches) == 1
            agent.inventory.pickup(matches[0])
            agent.inventory.items.update(force=True)
            matches = [item for item in agent.inventory.items if identity(item) == expected]
            assert len(matches) == 1
            assert agent.inventory.wield(matches[0], smart=False)
            assert identity(agent.inventory.items.main_hand) == expected
            assert bridge.bound_inputs == 2
            stale_request = bridge.native_request()
            before = agent.step_count
            agent.search(1)
            assert agent.step_count > before and bridge.native_request()['kind'] == 'command'
            before_request = getter()
            try:
                bridge.bind_native_input(stale_request, ord('s'))
            except ValueError:
                pass
            else:
                raise AssertionError('Stale bot request accepted')
            bridge.bind_native_input(bridge.native_request(), ord('s'))
            try:
                bridge.step(ord('.'))
            except ValueError:
                pass
            else:
                raise AssertionError('Wrong bound action accepted')
            assert getter() == before_request and bridge.bound_inputs == 2
            receipt = {'schema': 1, 'actual_bot_inventory_drop_pickup_wield': True,
                'same_public_weapon_identity': expected, 'bound_wield_inputs': bridge.bound_inputs,
                'agent_step_count': agent.step_count, 'normal_bot_search_handoff': True, 'stale_and_wrong_action_zero_native_inputs': True,
                'native_logs': [s for s in logs if 'NATIVE wield' in s],
                'advisor_flags': {f:getattr(jf_config,f) for f in flags},
                'limitations': ['Voluntary native drop; no fried tin in this fixture',
                    'No production arena bridge installed', 'No efficacy evidence']}
            (WORK / 'agent_bridge_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
            print(json.dumps(receipt))
        finally:
            env.close()

if __name__ == '__main__':
    main()
