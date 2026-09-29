"""Exact prayer-timeout odds from the source (B6).

rnd.c rnz(i): tmp = (1000 + rn2(1000)) * rne(4); x = i * tmp / 1000 or i * 1000 / tmp (a coin flip, integer division).
rne(4) = k with P (1/4)^(k-1) * 3/4 for k < utmp, the rest at utmp = 5 (XL < 15) else XL / 3.
pray.c: a successful prayer sets u.ublesscnt = rnz(350); allmain.c lowers it by 1 per turn; can_pray fixes major trouble
while ublesscnt <= 200, minor while <= 100 (Luck >= 0, god not angry)."""
from functools import lru_cache


@lru_cache(maxsize=None)
def rnz_distribution(i=350, xl=1):
    """{value: probability} of rnz(i) for a hero of experience level xl."""
    utmp = 5 if xl < 15 else xl // 3
    rne = {k: (0.25 ** (k - 1)) * 0.75 for k in range(1, utmp)}
    rne[utmp] = 0.25 ** (utmp - 1)
    dist = {}
    for r in range(1000):
        for k, pk in rne.items():
            tmp = (1000 + r) * k
            for x in (i * tmp // 1000, i * 1000 // tmp):
                dist[x] = dist.get(x, 0.0) + pk / 2000.0
    return dist


def p_prayer_fails(gap, xl=1, major=True):
    """P(a prayer `gap` turns after the last successful one is too soon), Luck 0 and no anger assumed."""
    limit = gap + (200 if major else 100)
    return sum(p for x, p in rnz_distribution(350, xl).items() if x > limit)
