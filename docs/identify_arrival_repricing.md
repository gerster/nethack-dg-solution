# Identify-stock arrival price changes

Recorded Cycle005 PID83561 offered a cached 36-gold identify purchase at turn
7239. Arrival at turn7240 publicly quoted27. The original equality check safely
refused purchase, but left the stale offer and retry delay in place. A later
fresh27 quote successfully purchased and identified a different target.

NetHack3.6.7 `src/shk.c:2050-2059,2078-2126` makes an unknown-object surcharge
depend on formal type knowledge. The same charisma/equipment context does not
guarantee an unchanged quote. Copies of the same unknown appearance can also
have different surcharges, so a quote remains bound to its observed square.

On arrival, exactly one publicly observed for-sale identify stack with the
bound glyph and a positive integral changed unit price refreshes the local
quote. No pickup, payment, or read follows that old bound action. A fresh
decision must approve the changed price, passing the existing cash reserve,
ownership, target, calm, and stock guards. Only this information-producing
refusal clears the purchase retry delay. Missing, ambiguous, owned, or
nonmatching stock does not acquire new purchase authority.

The advisor/handoff retains price-only knowledge even at the same square and
turn. Backend acquisition remains false; transaction status is
`unverified_effect`, with a fresh decision pending. Receipt time alone does not
count as knowledge.

Root evidence: `evals/inventory_identity_price_v1/`. Exact7441-frame public
replay reproduces arrival27. Native reconstructed7439-frame tests verify old
price refusal, refreshed27, separately bound purchase97→70, targetp becomes
an uncursed scroll of taming, normal input, and an already-identified-target
refusal with zero input. A synthetic same-square stale cache additionally
tests the complete advisor transaction without movement or clock changes.
Two invalid forced-reply harness attempts are retained. No API calls or hidden
memory were used. These are correctness gates, not decision-quality or gameplay
benefit evidence. Cycle005 was retired with its incomplete assignments retained.
