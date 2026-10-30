"""Public-observation obligations for deliberately dropped owned inventory.

Like MealEquipment, state survives strategy-generator unwinding. No native
object IDs or hidden game memory enter decisions. Public equivalents remain
an explicitly weaker postcondition than diagnostic instance identity.
"""
from collections import Counter
from nle import nethack as nh
from .item import Item
from ..strategy import Strategy
from ..exceptions import AgentPanic


def attributes(item):
    return (int(item.category), None if item.modifier is None else int(item.modifier),
            None if item.uses is None else str(item.uses),
            None if item.naming is None else str(item.naming), item.monster_id)


class FloorRecovery:
    def __init__(self, agent):
        self.agent = agent
        self.jobs = []
        self.serial = 0
        self.active = False

    def _rows(self):
        a = self.agent
        rows = []
        for ref, raw, glyph, category in zip(a.last_observation['inv_letters'],
                                            a.last_observation['inv_strs'],
                                            a.last_observation['inv_glyphs'],
                                            a.last_observation['inv_oclasses']):
            if not int(ref) or int(ref) == ord('$'):
                continue
            text = bytes(raw).split(b'\0')[0].decode('latin1')
            # Port InventoryItems.update's public parser boundary: corpse and
            # statue display glyphs encode species, not normal object types
            # (NetHack3.6.7 display.h:318-335). Keep the raw display glyph for
            # recovery matching, but parse text with its observed category.
            parser_glyph = (None if nh.glyph_is_body(glyph) or nh.glyph_is_statue(glyph)
                            else int(glyph))
            item = a.inventory.item_manager.get_item_from_text(
                text, category=int(category), glyph=parser_glyph, position=None)
            rows.append((int(glyph), item))
        return rows

    @staticmethod
    def _matches(profile, glyph, item):
        if profile['glyph'] != glyph or profile['attributes'][0] != int(item.category):
            return False
        current = attributes(item)
        return all(want is None or want == got
                   for want, got in zip(profile['attributes'][1:], current[1:]))

    def _counts(self, job):
        # Assign every publicly observed unit once. Known profiles precede
        # wildcards; baseline limits leave overflow for an originally unknown
        # stack that became known and merged during the operation.
        counts = Counter()
        order = sorted(range(len(job['profiles'])),
                       key=lambda i: -sum(v is not None for v in job['profiles'][i]['attributes']))
        baseline = job.get('before')
        for glyph, item in self._rows():
            left = item.count
            for i in order:
                if left and self._matches(job['profiles'][i], glyph, item):
                    n = left if baseline is None else min(left, max(0, baseline[i] - counts[i]))
                    counts[i] += n
                    left -= n
        return counts

    def prepare(self, kind, items, counts):
        """Called after bag extraction, immediately before the DROP command."""
        a = self.agent
        profiles = []
        planned = Counter()
        glyph_by_ref = {chr(int(r)): int(g) for r, g in
                        zip(a.last_observation['inv_letters'], a.last_observation['inv_glyphs']) if int(r)}
        for item, count in zip(items, counts):
            if not count:
                continue
            p = dict(glyph=glyph_by_ref[a.inventory.items.get_letter(item)],
                     attributes=attributes(item), text=item.text)
            index = next((n for n, old in enumerate(profiles)
                          if (old['glyph'], old['attributes']) == (p['glyph'], p['attributes'])), None)
            if index is None:
                index = len(profiles)
                profiles.append(p)
            planned[index] += int(count)
        self.serial += 1
        job = dict(id=self.serial, kind=kind, level=a.current_level().key(),
                   position=(int(a.blstats.y), int(a.blstats.x)), profiles=profiles,
                   planned=planned, remaining=Counter(), phase='prepared',
                   capacity=float(a.character.carrying_capacity),
                   weight=float(a.inventory.items.total_weight), last_attempt=None)
        job['before'] = self._counts(job)
        self.jobs.append(job)
        return job

    def observe_drop(self, job):
        """Runs inside the command's finally, before emergency callbacks unwind."""
        try:
            now = self._counts(job)
            job['remaining'] = Counter({i: min(n, max(0, job['before'][i] - now[i]))
                                        for i, n in job['planned'].items()})
            job['phase'] = 'pending' if any(job['remaining'].values()) else 'nothing_dropped'
        except Exception as error:
            job['remaining'] = job['planned'].copy()
            job['phase'] = 'uncertain_drop'
            job['reason'] = type(error).__name__
        self.agent.log(f'INVENTORY recovery checkpoint id={job["id"]} phase={job["phase"]} '
                       f'units={sum(job["remaining"].values())}')

    def pending(self, job):
        return job['phase'] not in ('complete', 'public_equivalent', 'nothing_dropped')

    def public_pending(self):
        return [dict(id=j['id'], operation=j['kind'], phase=j['phase'],
                     level=[int(v) for v in j['level']], position=[int(v) for v in j['position']],
                     items=[dict(text=j['profiles'][i]['text'], units=n)
                            for i, n in j['remaining'].items() if n],
                     reason=j.get('reason')) for j in self.jobs if self.pending(j)]

    def _signature(self):
        a = self.agent
        inv = a.inventory
        return (a.current_level().key(), int(a.blstats.y), int(a.blstats.x),
                float(a.character.carrying_capacity),
                int(a.last_observation['blstats'][nh.NLE_BL_CONDITION]),
                inv.unreachable_items_until.get(inv._here(), -1) > a.blstats.time,
                tuple((g, i.text, i.count) for g, i in self._rows()),
                None if inv.items_below_me is None else
                tuple((i.text, i.count) for i in inv.items_below_me),
                int(a.glyphs[a.blstats.y, a.blstats.x]),
                tuple((j['id'], int(a.glyphs[j['position']])) for j in self.jobs
                      if self.pending(j) and j['level'] == a.current_level().key()))

    def _missing_pile_evidence(self, job):
        """A failed search needs target evidence, not movement by the hero.

        Keep the obligation even when a stack is covered or currently absent.
        NetHack3.6.7 display.h:318-335,427-429: public object/body glyphs
        represent appearances; they permit a retry, never prove ownership.
        """
        wanted = {job['profiles'][i]['glyph']
                  for i, count in job['remaining'].items() if count}
        a = self.agent
        here = (int(a.blstats.y), int(a.blstats.x)) == job['position']
        if here and a.inventory.items_below_me is not None:
            # A current inspected pile is stronger than its top display glyph.
            return any(item.shop_status == Item.NOT_SHOP
                       and any(count and p['glyph'] in item.display_glyphs()
                               and self._matches(p, p['glyph'], item)
                               for i, count in job['remaining'].items()
                               for p in [job['profiles'][i]])
                       for item in a.inventory.items_below_me)
        return int(a.glyphs[job['position']]) in wanted

    def eligible(self, job):
        a, b = self.agent, self.agent.blstats
        from ..command_protocol import at_command_boundary
        if (not self.pending(job) or job['phase'] == 'prepared' or self.active
                or getattr(a, '_haiku_item_transaction', False) or a.in_atom_operation
                or a.current_level().key() != job['level'] or not at_command_boundary(a)
                or any(a.last_observation['misc']) or not a.inventory.items._inventory_valid
                or a.character.prop.polymorph or a.character.prop.blind or a.character.prop.hallu
                or int(a.last_observation['blstats'][nh.NLE_BL_CONDITION]) & nh.BL_MASK_LEV
                or a.inventory.unreachable_items_until.get(a.inventory._here(), -1) > b.time):
            return False
        if job['phase'] == 'missing' and not self._missing_pile_evidence(job):
            return False
        here = (int(b.y), int(b.x)) == job['position']
        for m in a.get_visible_monsters():
            if (max(abs(m[1]-b.y), abs(m[2]-b.x)) <= 6
                    and not a.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                    and not (here and m[3].mname == 'floating eye')):
                return False
        try:
            return job['last_attempt'] != self._signature()
        except Exception:
            return False

    def recover_here(self, job):
        a, inv = self.agent, self.agent.inventory
        if (a.current_level().key() != job['level']
                or (int(a.blstats.y), int(a.blstats.x)) != job['position']):
            return False
        self.active = True
        initial_remaining = sum(job['remaining'].values())
        try:
            with a.inventory_transaction():
                inv.items.update(force=True)
                inv.get_items_below_me()
                now = self._counts(job)
                for i in job['remaining']:
                    job['remaining'][i] = min(job['remaining'][i], max(0, job['before'][i] - now[i]))
                if not any(job['remaining'].values()):
                    job['phase'] = 'public_equivalent'
                    job['reason'] = 'Public inventory counts restored; physical identity unverified.'
                    return True
                remaining = job['remaining'].copy()
                selected, quantities, requested = [], [], Counter()
                # Bind known attributes before wildcard profiles; never allocate
                # the same floor unit twice when public descriptors overlap.
                order = sorted(remaining, key=lambda i: -sum(v is not None for v in job['profiles'][i]['attributes']))
                for item in inv.items_below_me:
                    if item.shop_status != Item.NOT_SHOP:
                        continue
                    left = int(item.count)
                    for i in order:
                        p = job['profiles'][i]
                        if (left and remaining[i] and p['glyph'] in item.display_glyphs()
                                and self._matches(p, p['glyph'], item)):
                            n = min(left, remaining[i])
                            if item in selected:
                                quantities[selected.index(item)] += n
                            else:
                                selected.append(item); quantities.append(n)
                            requested[i] += n; remaining[i] -= n; left -= n
                if not selected:
                    now = self._counts(job)
                    if all(now[i] >= job['before'][i] for i in job['planned']):
                        job['phase'] = 'public_equivalent'
                        job['reason'] = 'Inventory counts restored through another path; physical identity unverified.'
                    else:
                        job['phase'] = 'missing'
                        job['reason'] = 'Expected owned floor items not publicly located.'
                    return False
                weight = sum(item.unit_weight() * n for item, n in zip(selected, quantities))
                if (float(a.character.carrying_capacity) < job['capacity']
                        or float(inv.items.total_weight) + weight > job['weight']):
                    job['phase'] = 'deferred_capacity'
                    job['reason'] = 'Inventory/capacity changed; defer until a safe restoration fits.'
                    return False
                before = self._counts(job)
                job['phase'] = 'recovering'
                try:
                    inv.pickup(selected, quantities)
                finally:
                    # Even if a later callback interrupts, preserve actual
                    # public inventory progress instead of rerunning the plan.
                    after = self._counts(job)
                    for i, n in requested.items():
                        job['remaining'][i] = max(0, job['remaining'][i] - min(n, max(0, after[i]-before[i])))
                    job['phase'] = 'pending' if any(job['remaining'].values()) else 'complete'
                a.log(f'ALTAR picked back recovery={job["id"]} phase={job["phase"]} '
                      f'remaining={sum(job["remaining"].values())}')
                return job['phase'] == 'complete'
        finally:
            self.active = False
            if self.pending(job) and sum(job['remaining'].values()) < initial_remaining:
                job['last_attempt'] = None
            elif self.pending(job):
                try:job['last_attempt'] = self._signature()
                except Exception:job['last_attempt'] = None

    def proposal(self, job_id=None):
        """Read-only admission, shared by assessment and bound execution."""
        return next((j for j in self.jobs if (job_id is None or j['id'] == job_id)
                     and self.eligible(j)), None)

    @Strategy.wrap
    def strategy(self, job_id=None):
        job = self.proposal(job_id)
        if job is None:
            yield False
        yield True
        if not self.eligible(job):
            return
        a = self.agent
        if (int(a.blstats.y), int(a.blstats.x)) != job['position']:
            dis = a.bfs()
            if dis[job['position']] < 0:
                job['reason'] = 'Known owned pile currently unreachable.'
                job['last_attempt'] = self._signature()
                return
            try:
                a.go_to(*job['position'], max_steps=1)
            except AgentPanic as error:
                job['reason'] = str(error)
                job['last_attempt'] = self._signature()
            return
        self.recover_here(job)
