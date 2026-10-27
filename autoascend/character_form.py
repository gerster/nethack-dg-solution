"""Displayed body form, independent of a missing/masked hero map glyph.

NLE3.6.7 src/botl.c:684,896-897 exposes monster HD and shows HD rather than
Xp while polymorphed. HD can be zero for a level-zero monster, so its visible
label matters too. Port of BotHack player.clj:37-39's HD/Exp status distinction.
No diagnostic engine state or inferred hidden monster identity.
"""
import re
from nle import nethack as nh

_HD = re.compile(r'\bHD:\s*\d+')
_XP = re.compile(r'\b(?:Xp|Exp):\s*\d+')


def public_polymorph(observation):
    """True/False from supplied public status, None when not supplied/legible."""
    if observation is None:
        return None
    stats = observation.get('blstats')
    if stats is not None and int(stats[nh.NLE_BL_HD]) > 0:
        return True
    tty = observation.get('tty_chars')
    if tty is None:
        return None
    # NLE's last two rows are the player status. Do not parse message/menu text
    # elsewhere as a form assertion. The title alone is not a reliable rank map.
    status = tty[-2:].tobytes().decode('latin1')
    if _HD.search(status):
        return True
    if _XP.search(status):
        return False
    return None
