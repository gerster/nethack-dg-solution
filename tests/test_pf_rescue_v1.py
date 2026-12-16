import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nle import nethack as nh

from autoascend import jf_config
from autoascend.agent import Agent
from autoascend.character import Character
from autoascend.glyph import MON, Hunger


class TestPfRescueAndTaintShieldV1(unittest.TestCase):
    def _dummy_agent(self):
        agent = object.__new__(Agent)
        agent.character = SimpleNamespace(
            race=Character.DWARF,
            role=Character.VALKYRIE,
            were_family=lambda: (),
            prop=SimpleNamespace(hallu=False, polymorph=False, observed_passive_intrinsics={}),
        )
        agent.blstats = SimpleNamespace(
            time=1000,
            hitpoints=60,
            max_hitpoints=60,
            hunger_state=Hunger.NOT_HUNGRY,
            experience_level=7,
        )
        agent._intrinsics_logged = set()
        agent.get_visible_monsters = lambda: []
        return agent

    def test_default_flags_are_false(self):
        self.assertFalse(jf_config.PF_RESCUE_AND_TAINT_SHIELD_V1)
        self.assertTrue(jf_config.ZERO_RISK_INTRINSICS_V1)  # Promoted in Wave 3 (COMBAT_SURVIVAL_V1)

    def test_zero_risk_intrinsic_corpse_ids_exclude_poisonous_and_undead(self):
        agent = self._dummy_agent()
        with patch.object(jf_config, 'ZERO_RISK_INTRINSICS_V1', True):
            ids = agent.zero_risk_intrinsic_corpse_ids()
            self.assertTrue(len(ids) > 0)
            for mid in ids:
                pm = MON.permonst(mid + nh.GLYPH_MON_OFF)
                self.assertEqual(pm.mflags1 & (MON.M1_ACID | MON.M1_POIS), 0)
                self.assertEqual(pm.mflags2 & (MON.M2_UNDEAD | MON.M2_DWARF | MON.M2_WERE), 0)

            agent.blstats.hunger_state = Hunger.SATIATED
            self.assertEqual(agent.zero_risk_intrinsic_corpse_ids(), frozenset())


if __name__ == '__main__':
    unittest.main()
