"""Opt-in reproducible game birthday for observation-matched local experiments.

NetHack3.6.7 src/u_init.c:648-652 initializes wall time; src/shk.c:2078-2100
uses it for glass-gem quotes. NLE fix_moon_phase does not cover ubirthday.
"""
from pathlib import Path
path=Path(__file__).resolve().parent/'_work/source/src/u_init.c'
text=path.read_text()
assert 'NLE_DETERMINISTIC_BIRTHDAY' not in text, 'Refuse duplicate patch'
needle='#include "hack.h"'
assert text.count(needle)==1
text=text.replace(needle,needle+'\n#include "nletypes.h"\nextern nle_settings settings;')
needle='    (void) time(&ubirthday);\n#endif'
assert text.count(needle)==1
text=text.replace(needle,needle+'''
    /* Experimental clock normalization; no core/display RNG calls. */
    if (getenv("NLE_DETERMINISTIC_BIRTHDAY")
        && !strcmp(getenv("NLE_DETERMINISTIC_BIRTHDAY"), "1")
        && settings.fix_moon_phase && settings.time_seed_is_set)
        ubirthday = (time_t) (946684800UL + settings.time_seed % 31536000UL);
''')
path.write_text(text)
print('Applied opt-in birthday normalization; default wall clock unchanged')
