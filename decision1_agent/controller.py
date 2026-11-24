"""Separate purpose-driven orchestration; no legacy tour/global policy call.

Native survival, combat, recovery and puzzle skills are composed explicitly.
The bot.py/make_agent shim activates this controller only when the explicit
DECISION1_PURPOSE_AGENT mode flag is true.
"""
import os

from nle import nethack as nh

from autoascend import jf_config, utils
from autoascend.combat.monster_utils import has_active_attack, is_monster_faster
from autoascend.combat.disengage import nearby_stair_escape
from autoascend.command_protocol import at_command_boundary
from autoascend.door_reach import fed_zoo_ready, zoo_entry_state
from autoascend.dive_logic import ELBERETH_REST_BELOW, RETREAT_MAX_DISTANCE
from autoascend.exceptions import AgentPanic, RouteUnavailable
from autoascend.floor_access import floor_access_blocker
from autoascend.global_logic import Milestone
from autoascend.glyph import G, MON, SS, Hunger
from autoascend.item.item import Item
from autoascend.level import Level
from autoascend.prize_approach import PrizeApproach
from autoascend.soko_stealth_route import StealthPrizeRoute
from autoascend.strategy import Strategy
from escalation import has_ranged_attack
from .decisions import DecisionOwner
from .door_refuge import DoorRefuge
from .loot import boundary, digest, here, public_binding
from .projectile_cover import ProjectileCover
from .purpose import Phase, Purpose
from .sokoban_retreat import BlockedPushRefuge, NORMAL_SPEED, SokobanRetreat, melee_reach
from .theft import NYMPHS, StolenShieldRecovery, avoid_nymph_contact, distance
from .world import PurposeWorld


class PurposeController:
    def __init__(self, agent, journal, *, transport=None, book=None):
        self.agent, self.journal = agent, journal
        agent.allow_blind_engraving = False
        self.owner = DecisionOwner(agent, journal, transport=transport, book=book)
        self.world = PurposeWorld(agent, journal)
        self.blocked_binding = None
        self.blocked_actions = set()
        self.route_review = None
        self.solver_started = False
        self._last_puzzle_threat_yield = None
        self._last_puzzle_hold = None
        self._empty_puzzle_step = None
        self._post_fill_ward_levels = set()
        self._puzzle_contact = (None, 0)
        self._zoo_nymph_contact = None
        self._zoo_corridor_aligned = False
        self._fed_zoo_contact_steps = set()
        self._last_zoo_gate_hold = None
        self._held_were_doorways = set()
        self._blind_hunger_retreat_attempt = None
        self._blind_doorway_retreat_attempt = None
        self._were_stair_attempts = set()
        self._zoo_prize_refuge_target = None
        self._zoo_prize_refuge_looked = None
        self._prize_quit_attempted = False
        self._sokoban_retreat = SokobanRetreat(agent, journal)
        self._blocked_push_refuge = BlockedPushRefuge(agent, journal)
        self._door_refuge = DoorRefuge(agent, journal)
        self._stealth_prize_route = StealthPrizeRoute(agent, journal)
        if jf_config.DECISION1_PROJECTILE_COVER or jf_config.DECISION1_PROJECTILE_LAUNCH_COVER:
            agent._projectile_cover = ProjectileCover(agent, journal)
        if (jf_config.SOKO_RECOVER_STOLEN_SHIELD or jf_config.DECISION1_EARLY_SHIELD_RECOVERY
                or jf_config.DECISION1_EARLY_NYMPH_SHIELD_RECOVERY):
            agent._stolen_shield_recovery = StolenShieldRecovery(agent, journal)

    def _active(self):
        value = self.owner.book.public()['purpose']
        return None if value is None else Purpose(**value)

    def assess(self):
        purpose = self._active()
        if purpose is None or self.owner.book.phase == Phase.COMPLETED:
            return
        evidence = self.world.completion(purpose)
        if evidence is not None:
            self.owner.book.complete_from_observation(purpose_id=purpose.id,
                criterion=purpose.completion, public_evidence=evidence)
            self.journal(dict(event='purpose_completed_publicly', book=self.owner.book.public()))

    def tick(self):
        a = self.agent
        if (jf_config.DECISION1_SOKO_ABANDONED_EXIT
                and self.world.navigation.leave_abandoned_sokoban(continuing=True)):
            self.route_review = None
            return
        self.assess()
        if not self.world.loot.command_ready():
            raise AgentPanic('Decision1 requires a native command boundary')
        self.owner.book.resume_at_safe_boundary()
        with a.disallow_step_calling():
            state = self.world.observe(self.owner.book)
            choices = self.world.choices(state)
        packet = state['packet']
        if self.blocked_binding != packet['binding']:
            self.blocked_binding = packet['binding']
            self.blocked_actions.clear()
        choices = {key:value for key,value in choices.items() if key not in self.blocked_actions}
        previous, self.route_review = self.route_review, None
        if not choices:
            if self._wait_for_hearing(packet):
                return
            if (jf_config.DECISION1_SOKO_ABANDONED_EXIT
                    and self.world.navigation.leave_abandoned_sokoban()):
                return
            raise AgentPanic('No admitted Decision1 action at current public boundary')
        context = self._route_context(packet, choices)
        plan = packet['routes']['sokoban_plan']
        branch_action = ('route', plan['operation']) if plan and plan['verified_stair'] else None
        branch_context = self._branch_context(packet, plan) if branch_action else None
        resources = {(key, purpose.id) for key, (purpose, _) in choices.items() if key[0] != 'route'}
        retained = previous and choices.get(previous['action'])
        # NetHack do.c:940–945,1095–1141 applies the stair command from the
        # stair tile itself. Distance zero is the last step of the route.
        minimum_stair_distance = 0 if jf_config.DECISION1_FINISH_SELECTED_STAIR else 1
        recovery_action = ('route', packet['routes']['search_recovery'])
        recovery_still_safe = (previous and previous.get('search_recovery')
                               and previous['here'] == packet['here'] and packet['routes']['safe_to_explore']
                               and packet['hero']['hp'] >= previous['hp'])
        deferred_approaches = ()
        if recovery_still_safe:
            added = resources - previous['resources']
            if added and self._defer_mines_exit_approaches(packet, retained, choices, added):
                deferred_approaches = tuple(sorted(key[1] for key, _ in added))
            recovery_still_safe = not added or bool(deferred_approaches)
        recovery_continued = (recovery_still_safe and retained and retained[1]['value'].kind == 'stair'
                              and retained[1]['value'].distance < previous['distance'])
        if recovery_still_safe and not retained and recovery_action not in choices:
            # A newly seen blocker can close the path to the selected stair.
            # Keep the recovery moving through another admitted frontier.
            recovery_action = next((('route', option) for option in ('explore_floor', 'search_frontier')
                                    if ('route', option) in choices), None)
        board_return = self._mines_board_exit_action(packet, choices)
        recovering = board_return is None and (recovery_action in choices or recovery_continued)
        if board_return is not None:
            action = self.owner.next_action({board_return: choices[board_return]}, packet,
                                            lambda: public_binding(a))
            if action is None:
                return
            self.journal(dict(event='mines_board_return_selected', action_id=action[1],
                              here=packet['here'], turn=packet['turn']))
        elif recovering:
            if recovery_action in choices:
                action = self.owner.next_action({recovery_action: choices[recovery_action]}, packet,
                                                lambda: public_binding(a))
                if action is None:
                    return
            else:
                action = previous['action']
                if deferred_approaches:
                    self.journal(dict(event='mines_exit_retained', turn=packet['turn'], here=packet['here'],
                                      action_id=action[1], deferred_approaches=deferred_approaches))
            self.journal(dict(event='stationary_search_recovery', action_id=action[1], here=packet['here']))
        elif (previous and branch_action in choices and previous.get('branch') == branch_context
                and previous['here'] == packet['here'] and packet['hero']['hp'] >= previous['hp']
                and resources <= previous['resources']):
            action = branch_action
            self.journal(dict(event='sokoban_route_continued', action_id=action[1], here=packet['here']))
        elif (continuation := self._selected_stair_continuation(packet, previous, retained, choices, resources)):
            action = previous['action']
            self.journal(dict(event=continuation, action_id=action[1], here=packet['here'],
                              turn=packet['turn'], distance=retained[1]['value'].distance))
        elif (retained and minimum_stair_distance <= retained[1]['value'].distance < previous['distance']
                and previous['here'] == packet['here'] and previous['context'] == context
                and packet['hero']['hp'] >= previous['hp']):
            action = previous['action']
            self.journal(dict(event='model_route_continued', action_id=action[1], here=packet['here'],
                              distance=retained[1]['value'].distance))
        else:
            menu = self.world.decision_menu(choices, self.owner.MAX_CHOICES)
            packet['omitted_action_count'] = len(choices) - len(menu)
            action = self.owner.next_action(menu, packet, lambda:public_binding(a))
            if action is None:
                raise AgentPanic('Decision1 did not select a current offered action')
        purpose, task = choices[action]
        if task['kind'] != 'route':
            self.world.navigation.pending_stair = None
        receipt = self.world.execute(purpose, task)
        if receipt.get('status') == 'stale':
            self.blocked_actions.add(action)
            return
        if task['kind'] == 'route':
            operation = task['value']
            verified_crossing = (action == branch_action and receipt.get('traversed')
                                 and tuple(receipt['after']['here'][:2]) == operation.destination)
            if receipt.get('advanced') or verified_crossing:
                self.route_review = dict(action=action, here=receipt['after']['here'], distance=operation.distance,
                    hp=packet['hero']['hp'], context=context, resources=resources,
                    branch=branch_context if action == branch_action else None, search_recovery=bool(recovering))
        self.owner.book.operation_receipt(purpose_id=purpose.id, operation_id=action[1],
            before=receipt['before'], after=receipt['after'],
            public_effects={k:receipt[k] for k in ('status', 'public_message', 'acquired', 'equipped',
                'advanced', 'traversed', 'observed_hunger', 'response_available') if k in receipt})
        if receipt['native_inputs'] == 0 and not receipt.get('response_available'):
            self.blocked_actions.add(action)
        self.assess()
        self.journal(dict(event='controller_boundary', purpose=self.owner.book.public()))

    def _mines_board_exit_action(self, packet, choices):
        pending = getattr(self.agent, '_mines_board_return', None)
        if pending is None:
            return None
        origin, (y, x), destination, deadline = pending
        if tuple(packet['here'][:2]) != origin or packet['turn'] > deadline:
            self.agent._mines_board_return = None
            return None
        hero = packet['hero']
        if hero['hunger'] >= Hunger.WEAK or hero['hp'] < 0.6 * hero['hpmax']:
            return None
        action = 'route', f'stair:{y}:{x}:<'
        offered = choices.get(action)
        if offered is not None and offered[1]['value'].destination == destination:
            return action
        return None

    def _selected_stair_continuation(self, packet, previous, retained, choices, resources):
        dungeon, depth = packet['here'][:2]
        mines = jf_config.DECISION1_FINISH_SELECTED_MINES_EXIT and dungeon == Level.GNOMISH_MINES
        main = jf_config.DECISION1_FINISH_SELECTED_MAIN_UPSTAIRS and dungeon == Level.DUNGEONS_OF_DOOM and depth >= 5
        if (not (mines or main) or not retained or previous['here'] != packet['here']
                or not packet['routes']['safe_to_explore']
                or packet['hero']['hp'] < previous['hp']):
            return None
        purpose, task = retained
        if purpose.kind != 'seek_sokoban' or task['kind'] != 'route':
            return None
        stair = task['value']
        if (stair.kind != 'stair' or stair.direction != '<' or not 0 <= stair.distance < previous['distance']
                or any(key[0] != 'loot' or choices[key][1]['value'].kind not in ('approach', 'inspect')
                       for key, _ in resources - previous['resources'])):
            return None
        # do.c:1095-1141. The current offered operation must still lead closer
        # to the stair, including distance zero where the native climb is due.
        hunger = packet['hero']['hunger']
        if (mines and hunger <= Hunger.NOT_HUNGRY and stair.destination is not None
                and stair.destination[0] == Level.DUNGEONS_OF_DOOM):
            return 'selected_mines_exit_continued'
        if (main and hunger < Hunger.WEAK and stair.destination is None
                and previous['distance'] <= RETREAT_MAX_DISTANCE and not self.world.navigation.active_threats()):
            return 'selected_main_upstairs_continued'
        return None

    def _defer_mines_exit_approaches(self, packet, retained, choices, added):
        if (not jf_config.DECISION1_RETAIN_MINES_EXIT or not retained
                or packet['here'][0] != Level.GNOMISH_MINES or packet['hero']['hunger'] > Hunger.NOT_HUNGRY):
            return False
        purpose, task = retained
        stair = task['value']
        # do.c:1095-1141. Retain the admitted route to a known upstairs.
        # The walking graph and the native climb still decide the outcome.
        return (purpose.kind == 'seek_sokoban' and stair.kind == 'stair' and stair.direction == '<'
                and stair.destination is not None and stair.destination[0] == Level.DUNGEONS_OF_DOOM
                and all(key[0] == 'loot' and choices[key][1]['value'].kind == 'approach' for key, _ in added))

    def _wait_for_hearing(self, packet):
        if packet['hero']['condition'] != nh.BL_MASK_DEAF:
            return False
        # eat.c:1533-1541,2987-2995 and timeout.c:617-623 leave a
        # temporary deaf counter after waking. Give it one native turn.
        self.journal(dict(event='no_route_wait_for_hearing', here=packet['here'], turn=packet['turn']))
        self.agent.step(nh.Command.SEARCH)
        return True

    def _route_context(self, packet, choices):
        # Normal movement changes coordinates, view and route distances. Review
        # on a change in danger, resources or concrete alternatives.
        alternatives = []
        for key, (_, task) in sorted(choices.items()):
            if task['kind'] == 'route':
                if task['value'].kind == 'stair':
                    alternatives.append((key, task['value'].destination))
            elif task['kind'] != 'expert':
                alternatives.append((key, {k:v for k,v in task['facts'].items() if k != 'binding'}))
        piles = [(pile['location'], pile['items']) for pile in packet['floor_loot']['piles']
                 if pile['operations']]
        return digest(dict(hero={k:v for k,v in packet['hero'].items() if k != 'hp'},
            threats=self.world.navigation.active_threats(), inventory=packet['inventory'],
            oracle=packet['known_oracle_level'], alternatives=alternatives, piles=piles))

    def _branch_context(self, packet, plan):
        return digest(dict(entrance=plan['entrance_level'], inventory=packet['inventory'],
            nutrition=packet['carried_nutrition_estimate'],
            hero={k: v for k, v in packet['hero'].items() if k != 'hp'}))

    @Strategy.wrap
    def _turn(self):
        yield True
        self.tick()

    @Strategy.wrap
    def _native(self, skill, name):
        if not skill.check_condition():
            yield False
        yield True
        self.route_review = None
        self.owner.book.suspend_for_native_emergency(name)
        self.journal(dict(event='native_preemption', skill=name, purpose=self.owner.book.public()))
        skill.run()

    @Strategy.wrap
    def _blind_doorway_retreat(self):
        a = self.agent
        b = a.blstats
        message = a.message or ''
        # muse.c:1556 reports the throw. potion.c:1313-1341,1742-1749
        # applies the impact and can blind the hero for several turns.
        if (not jf_config.DECISION1_BLIND_DOORWAY_RETREAT
                or b.dungeon_number != Level.DUNGEONS_OF_DOOM
                or b.prop_mask != nh.BL_MASK_BLIND or not self.world.loot.command_ready()
                or ' hurls ' not in message or 'potion' not in message
                or 'It suddenly gets dark.' not in message or floor_access_blocker(a)):
            yield False
            return
        level = a.current_level()
        position = int(b.y), int(b.x)
        attempt = level.key(), int(b.time), position
        if level.objects[position] not in G.DOOR_OPENED or attempt == self._blind_doorway_retreat_attempt:
            yield False
            return
        walking = a.walking_bfs()
        # hack.c:820-884 restricts movement at intact doorways. Only a
        # single known, previously walked exit identifies the way back.
        exits = [p for p in a.neighbors(*position, shuffle=False, diagonal=False)
                 if walking[p] == 1 and level.was_on[p] and level.objects[p] not in G.TRAPS]
        if len(exits) != 1:
            yield False
            return
        yield True
        self._blind_doorway_retreat_attempt = attempt
        before = boundary(a)
        target, = exits
        # An unseen obstruction can stop the step. Reassess the actual
        # location before issuing another command.
        try:
            a.direction(*target)
        finally:
            self.journal(dict(event='blind_doorway_retreat', before=before, after=boundary(a),
                              target=target, hp_before=int(b.hitpoints), hp_after=int(a.blstats.hitpoints)))

    @Strategy.wrap
    def _blind_hunger_retreat(self):
        a = self.agent
        b = a.blstats
        level = a.current_level()
        # hack.c:1688-1712 reports a forced attack on an empty square.
        # A hero on the verge of fainting (eat.c:2977-2993) can use a
        # remembered escape before waiting for the attacker to return.
        if (not jf_config.DECISION1_BLIND_HUNGER_RETREAT or level.dungeon_number != Level.DUNGEONS_OF_DOOM
                or b.prop_mask != nh.BL_MASK_BLIND or b.hunger_state != Hunger.WEAK
                or 'You attack thin air.' not in (a.message or '') or not a._hurt_recently(3)
                or a.edible_carried_food() or a.is_safe_to_pray(a._hunger_prayer_gap())
                or a.in_atom_operation or not at_command_boundary(a) or a.in_pit() or floor_access_blocker(a)):
            yield False
            return
        start = boundary(a)
        attempt = level.key(), b.time, (b.y, b.x)
        if self._blind_hunger_retreat_attempt == attempt:
            yield False
            return
        stairs = sorted(self.world.navigation.physical.proposals(walk_only=True), key=lambda s: s['distance'])
        target = next((tuple(stair['target']) for stair in stairs
                       if stair['direction'] == '<' and stair['known_destination'] == [Level.DUNGEONS_OF_DOOM, level.level_number - 1]
                       and stair['distance'] <= RETREAT_MAX_DISTANCE
                       and all(level.seen[p] for p in a.path(b.y, b.x, *stair['target'], walk_only=True))), None)
        if target is None:
            yield False
            return
        yield True
        self._blind_hunger_retreat_attempt = attempt

        def interrupted():
            current = a.blstats
            return (a.current_level().key() != level.key() or current.hitpoints < b.hitpoints
                    or current.prop_mask != nh.BL_MASK_BLIND or current.hunger_state != Hunger.WEAK)

        try:
            a.go_to(*target, max_steps=RETREAT_MAX_DISTANCE, replan_on_blocker=True, callback=interrupted)
            # do.c:1095-1142. Verify the stair and use the ordinary native climb.
            if (not interrupted() and (a.blstats.y, a.blstats.x) == target
                    and level.objects[target] in G.STAIR_UP):
                a.move('<', allow_stair_refusal=True)
        except RouteUnavailable:
            pass
        finally:
            self.journal(dict(event='blind_hunger_retreat', before=start, after=boundary(a),
                              target=target, arrival_hp=int(a.blstats.hitpoints)))

    @Strategy.wrap
    def _collect_food_reserve(self):
        a = self.agent
        if (not jf_config.DECISION1_FOOD_RESERVE or a.current_level().dungeon_number == Level.SOKOBAN
                or a.global_logic.milestone > Milestone.SOLVE_SOKOBAN):
            yield False
        inventory = a.inventory
        if inventory._calm_underfoot_food(
                owned_reserve=True, route_probe=self.world.navigation.owns_route_transaction) is None:
            yield False
        # The preemption unwinds the route. The collector then rechecks its
        # normal transaction and item guards before issuing native PICKUP.
        yield True
        inventory.collect_calm_underfoot_food(owned_reserve=True).run()

    @Strategy.wrap
    def _hungry_floor_meal(self):
        a = self.agent
        level = a.current_level()
        pre_prize_dungeon = (level.dungeon_number in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)
                             and a.global_logic.milestone <= Milestone.SOLVE_SOKOBAN
                             and not a.blstats.prop_mask and not floor_access_blocker(a))
        adjacent = (jf_config.DECISION1_HUNGRY_ADJACENT_MEAL
                    and pre_prize_dungeon)
        perishable = (jf_config.DECISION1_PERISHABLE_FLOOR_MEAL and pre_prize_dungeon
                      and a.blstats.hunger_state == Hunger.NOT_HUNGRY)
        carried = 0
        if perishable:
            carried = a.inventory.carried_nutrition()
            if not carried or not a.inventory.items_below_me:
                yield False
            # Let the meal preempt its own route transaction. _native checks
            # this strategy again after that transaction has released.
            if not self.world.loot.ready() and not (
                    self.world.navigation.owns_route_transaction and self.world.loot.physical_ready()):
                yield False
        elif ((not adjacent and not jf_config.DECISION1_HUNGRY_FLOOR_MEAL)
                or a.blstats.hunger_state != Hunger.HUNGRY
                or not self.world.loot.ready(allow_stationary_passive=adjacent)):
            yield False
        if self.world.navigation.active_threats() or (not perishable and a.edible_carried_food()):
            yield False

        dnum, dlevel, y, x = here(a)
        ages = level.corpses_to_eat.get((y, x), {})
        for item in a.inventory.items_below_me or []:
            if (not item.is_corpse() or item.count != 1 or item.shop_status != Item.NOT_SHOP
                    or item.status == Item.CURSED or 'partly eaten' in item.text):
                continue
            born = ages.get(item.monster_id)
            if not self._worth_fresh_meal(item.monster_id, born, carried=carried):
                continue
            target = ((dnum, dlevel), y, x, item.monster_id, born)
            meal = a.eat_corpses_from_ground(_target=target, walk_only=True)
            if meal.check_condition():
                yield True
                if perishable:
                    self.journal(dict(event='perishable_floor_meal', before=boundary(a),
                                      item=item.text, born=int(born), carried=carried))
                meal.run()
                return
        if perishable or not adjacent:
            yield False

        distances = a.walking_bfs()
        for pos in a.neighbors(y, x, shuffle=False):
            if (distances[pos] != 1 or level.shop[pos] or level.shop_interior[pos]
                    or level.objects[pos] in G.TRAPS):
                continue
            glyph = int(a.glyphs[pos])
            if not nh.glyph_is_body(glyph):
                continue
            species = glyph - nh.GLYPH_BODY_OFF
            born = level.corpses_to_eat.get(pos, {}).get(species)
            if self._worth_fresh_meal(species, born) and a._is_corpse_editable(species, born):
                yield True
                self.journal(dict(event='hungry_floor_meal_approach', target=pos, species=species, born=born))
                # Return to arbitration after the step. The underfoot branch
                # checks the actual item and current threats before eating.
                a.go_to(*pos, max_steps=1, replan_on_blocker=True)
                return
        yield False

    def _worth_fresh_meal(self, species, born, *, carried=0):
        a = self.agent
        # NetHack 3.6.7 eat.c:1606-1613,1659-1668. Below age 20,
        # age-based rot stays below the illness threshold, even with a curse.
        if species in a.RESERVE_CORPSE_IDS or born is None or not 0 <= a.blstats.time - born < 20:
            return False
        mon = MON.permonst(species + nh.GLYPH_MON_OFF)
        return mon.cnutrit > carried + a._nutrition_rate() * (3 + (mon.cwt >> 6))

    @staticmethod
    def _fight_handoff_reason(before, after):
        position, blind, ward, hunger_review, stoning, engulfed = before
        current, now_blind, now_ward, now_hunger_review, now_stoning, now_engulfed = after
        if now_stoning and not stoning:
            return 'new_stoning'
        if now_engulfed and not engulfed:
            return 'new_engulfment'
        if now_blind and not blind:
            return 'new_blindness'
        if position == current and ward and not now_ward:
            return 'ward_lost'
        if now_hunger_review and not hunger_review:
            return 'weak_hunger'
        return None

    def _ward_hunger_handoff_ready(self):
        if not jf_config.DECISION1_WARD_HUNGER_HANDOFF:
            return False
        a = self.agent
        b, dive = a.blstats, a.global_logic.dive
        if (b.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES) or b.depth > 7
                or b.hunger_state != Hunger.WEAK or b.prop_mask or a.character.prop.polymorph
                or a.last_prayer_turn is not None or a.inventory.carried_nutrition() > 0
                or a.in_atom_operation or not at_command_boundary(a) or dive.shot_recently()
                or a._hurt_recently(1) or (a.inventory.engraving_below_me or '').lower() != 'elbereth'
                or not a.is_safe_to_pray(a._hunger_prayer_gap())):
            return False
        # Prayer needs several turns (pray.c:1843-1871). The ward only protects
        # its occupied square and still has native exceptions (monmove.c:164-181).
        return not any(max(abs(y - b.y), abs(x - b.x)) <= 6
                       and not a.monster_tracker.peaceful_monster_mask[y, x]
                       and has_active_attack(mon)
                       and (dive._ignores_elbereth(mon) or has_ranged_attack(mon.mname))
                       for _, y, x, mon, _ in a.get_visible_monsters())

    def _fast_fight_ward_recovery_ready(self):
        if not jf_config.DECISION1_FAST_WARD_REST:
            return False
        a = self.agent
        b, dive = a.blstats, a.global_logic.dive
        if (b.dungeon_number not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)
                or not self.world.loot.command_ready() or not self.world.loot.oriented()
                or b.hunger_state >= Hunger.WEAK or dive.shot_recently() or not dive._fast_hp_loss()):
            return False
        threats = dive._near_hostiles()
        if len(threats) != 1:
            return False
        threat = threats[0]
        _, y, x, mon, _ = threat
        if (distance((b.y, b.x), (y, x)) != 1 or not has_active_attack(mon)
                or not is_monster_faster(a, threat) or has_ranged_attack(mon.mname)):
            return False
        # mon.c:639–672 lets a fast monster act twice. Use the named hits
        # from the missed melee exchange and the existing rest threshold
        # to decide whether the fight can afford another such exchange.
        message = a.message or ''
        if f'You miss the {mon.mname}.' not in message:
            return False
        attacker = f'The {mon.mname}'
        if sum(name == attacker for name, _ in dive._MELEE_HIT.findall(message)) < 2:
            return False
        previous_hp = next((hp for turn, hp in reversed(dive._hp_history) if turn == b.time - 1), None)
        if previous_hp is None:
            return False
        projected_hp = b.hitpoints - (previous_hp - b.hitpoints)
        return projected_hp < ELBERETH_REST_BELOW * b.max_hitpoints

    def _defer_repeated_distant_nymph_fight(self):
        if not (jf_config.DECISION1_DISTANT_NYMPH_EXPLORE and self.world.navigation.exploring):
            return False
        a = self.agent
        b = a.blstats
        moves = a._fight_moves
        if (len(moves) < 2 or moves[-2][1:] != moves[-1][1:]
                or b.time - moves[-2][0] > 12):
            return False
        _, level, retreat = moves[-1]
        if (a.current_level().key() != level or level[0] != Level.DUNGEONS_OF_DOOM
                or distance((b.y, b.x), retreat) != 1 or b.prop_mask
                or not self.world.loot.command_ready() or not self.world.loot.oriented()
                or b.hitpoints < 0.75 * b.max_hitpoints or a._hurt_recently(3)
                or a._last_turn - a._allow_attack_all_turn < 3):
            return False
        # Nymph theft requires melee contact (monst.c:594-608, mhitu.c:673-689).
        # Preserve combat for visible potential item-use lines (muse.c:1090-1105).
        threats = [(abs(y - b.y), abs(x - b.x), mon.mname)
                   for _, y, x, mon, _ in a.get_visible_monsters() if has_active_attack(mon)]
        return bool(threats) and all(name in NYMPHS and max(dy, dx) > 6 and dy and dx and dy != dx
                                     for dy, dx, name in threats)

    @Strategy.wrap
    def _fight_with_handoffs(self, fight):
        a = self.agent
        if self._defer_repeated_distant_nymph_fight() or not fight.check_condition():
            yield False
        yield True
        fight_started = a.blstats.time

        def observation():
            # An ongoing fight can keep arbitration busy past Weak. Reuse
            # the combat stall timer so a brief exchange can finish first.
            # NetHack 3.6.7 eat.c:2977-2993 can faint on the next transition.
            stall = a._fight_stall
            hunger_review = (a.blstats.hunger_state >= Hunger.WEAK and stall is not None
                             and a.blstats.time - max(fight_started, stall[0]) >= jf_config.FIGHT_STALL_MOVES
                             and not a._hurt_recently(3))
            # mhitu.c:1252-1265 and timeout.c:101-128. The first public
            # stoning boundary may leave only a few turns to use a cure.
            stoning = bool(int(a.blstats.prop_mask) & nh.BL_MASK_STONE)
            # display.c:1116-1171 replaces the normal view with the
            # interior. Ordinary fight's empty-monster wait no longer applies.
            engulfed = jf_config.DECISION1_FIGHT_ENGULF_HANDOFF and utils.any_in(a.glyphs, G.SWALLOW)
            return (here(a), bool(a.character.prop.blind),
                    (a.inventory.engraving_below_me or '').lower() == 'elbereth', hunger_review, stoning, engulfed)

        previous = observation()
        reason = None

        def needs_survival_review():
            nonlocal previous, reason
            current = observation()
            reason = reason or self._fight_handoff_reason(previous, current)
            previous = current
            return reason is not None

        fight.until(a, needs_survival_review).run()
        if reason is not None:
            self.journal(dict(event='fight_yielded_to_survival', reason=reason, here=here(a),
                              turn=int(a.blstats.time), hp=int(a.blstats.hitpoints)))

    def _nearby_puzzle_threats(self):
        a = self.agent
        bl = a.blstats
        threats = []
        for _, y, x, monster, _ in a.get_visible_monsters():
            distance = max(abs(int(y) - bl.y), abs(int(x) - bl.x))
            # Base speed can buy more than one move between hero actions.
            if distance <= melee_reach(monster) and has_active_attack(monster):
                threats.append(dict(name=monster.mname, position=[int(y), int(x)], distance=int(distance)))
        return threats

    def _puzzle_approach_via(self, target):
        a = self.agent
        y, x = int(a.blstats.y), int(a.blstats.x)
        ty, tx = map(int, target)
        dy, dx = ty - y, tx - x
        if not (abs(dy) == abs(dx) == 1):
            return None
        level = a.current_level()
        height, width = level.walkable.shape
        # A wall can conceal a monster on the far side of a one-tile gap
        # (NetHack 3.6.7 vision.c:703-728). Approach in line with the gap
        # before crossing it, so the safety check sees each command boundary.
        for via, across, walls in (
                ((y, tx), (ty + dy, tx), ((ty, x), (ty, tx + dx))),
                ((ty, x), (ty, tx + dx), ((y, tx), (ty + dy, tx)))):
            if not all(0 <= row < height and 0 <= col < width for row, col in (across, *walls)):
                continue
            if (all(level.objects[pos] in G.WALL for pos in walls) and level.seen[across]
                    and level.walkable[across] and level.objects[via] not in G.TRAPS
                    and a.walking_bfs()[via] == 1):
                self.journal(dict(event='native_solver_aligned_approach', here=here(a),
                                  turn=int(a.blstats.time), via=list(via), target=[ty, tx]))
                return via
        return None

    @Strategy.wrap
    def _hold_fast_puzzle_contact(self):
        a = self.agent
        bl = a.blstats
        if (self._last_puzzle_threat_yield != bl.time or bl.carrying_capacity
                or a.character.prop.blind or a.character.prop.hallu):
            yield False
        threats = [m for m in a.get_visible_monsters() if has_active_attack(m[3])]
        if len(threats) != 1:
            yield False
        _, y, x, monster, _ = threats[0]
        if (not NORMAL_SPEED < monster.mmove <= 2 * NORMAL_SPEED or has_ranged_attack(monster.mname)
                or max(abs(y - bl.y), abs(x - bl.x)) != 3):
            yield False
        contact = (tuple(here(a)), int(y), int(x), monster.mname)
        if contact == self._last_puzzle_hold:
            yield False
        yield True
        self._last_puzzle_hold = contact
        # Moving closer gives a fast melee monster room to move and attack
        # in one hero turn. Hold once, then reassess (monmove.c:603-649).
        a.search()

    @Strategy.wrap
    def _ward_solved_lower_board(self):
        a = self.agent
        b = a.blstats
        level = a.current_level()
        key = level.key()
        holes = getattr(level, 'soko_holes', None)
        if (not jf_config.SOKO_POST_FILL_WARD or not self.solver_started or key[0] != Level.SOKOBAN
                or key[1] == 1 or holes is None or holes or key in self._post_fill_ward_levels
                or b.prop_mask or b.hunger_state >= Hunger.HUNGRY or b.hitpoints * 4 < b.max_hitpoints * 3
                or a.in_atom_operation or not at_command_boundary(a) or not a.can_engrave()
                or a.global_logic.dive.shot_recently() or (a.inventory.engraving_below_me or '').lower() == 'elbereth'):
            yield False
        contacts = [(distance((b.y, b.x), (y, x)), mon) for _, y, x, mon, _ in a.get_visible_monsters()
                    if has_active_attack(mon)]
        near = [(dist, mon) for dist, mon in contacts if dist <= 4]
        if (len(near) < 2 or min(dist for dist, _ in near) != 2
                or any(a.global_logic.dive._ignores_elbereth(mon) or has_ranged_attack(mon.mname)
                       for dist, mon in contacts if dist <= 6)):
            yield False
        yield True
        self._post_fill_ward_levels.add(key)
        position = here(a)
        self.journal(dict(event='post_fill_ward_started', here=position, turn=int(b.time),
                          threats=[mon.mname for _, mon in near]))
        a.engrave('Elbereth', retry=False)
        # engrave.c:1050-1059: even an oriented dust attempt can garble.
        # A single retry is available until movement, impairment or damage.
        if ((a.inventory.engraving_below_me or '').lower() != 'elbereth' and here(a) == position
                and a.blstats.hitpoints >= b.hitpoints and not a.blstats.prop_mask
                and at_command_boundary(a) and a.can_engrave()):
            a.engrave('Elbereth', retry=False)

    @Strategy.wrap
    def _align_zoo_corridor(self):
        a = self.agent
        bl = a.blstats
        level = a.current_level()
        _, repeats = self._puzzle_contact
        if (not jf_config.SOKO_ZOO_CORRIDOR_ALIGN or level.key() != (Level.SOKOBAN, 1) or repeats < 3
                or self._last_puzzle_threat_yield != bl.time or self._zoo_corridor_aligned
                or bl.prop_mask or bl.carrying_capacity or bl.hunger_state >= Hunger.WEAK
                or a._hurt_recently(3)):
            yield False
        tag = getattr(a.global_logic, '_bh_tags', {}).get(level.key())
        door = PrizeApproach.ENTRIES.get(tag)
        if door is None or a.glyphs[door] not in G.DOOR_OPENED:
            yield False
        target = (door[0], door[1] + 1)
        if (bl.x != target[1] or abs(bl.y - target[0]) != 1 or a.walking_bfs()[target] != 1
                or level.objects[target] in G.TRAPS):
            yield False
        ready = zoo_entry_state(a, door)
        if not ready or not ready['ready'] or ready['hp'] < 0.95 * ready['hpmax']:
            yield False
        if any(max(abs(y - target[0]), abs(x - target[1])) <= 1 or has_ranged_attack(mon.mname)
               for _, y, x, mon, _ in a.get_visible_monsters()):
            yield False
        yield True
        # Stay outside the doorway. An intact door requires cardinal entry
        # for heroes and monsters (hack.c:818-833, mon.c:1402-1413).
        self._zoo_corridor_aligned = True
        self.journal(dict(event='zoo_corridor_aligned', here=here(a), turn=int(bl.time), target=list(target)))
        a.move(*target)

    @Strategy.wrap
    def _close_fed_zoo_contact(self):
        a = self.agent
        b = a.blstats
        lv = a.current_level()
        tag = getattr(a.global_logic, '_bh_tags', {}).get(lv.key())
        entry = PrizeApproach.ENTRIES.get(tag)
        if (not jf_config.SOKO_FED_ZOO_CONTACT or lv.key() != (Level.SOKOBAN, 1)
                or entry is None or b.x != entry[1] + 1 or b.y + 2 > entry[0]
                or (self._last_puzzle_threat_yield != b.time and not self._fed_zoo_contact_steps)
                or not at_command_boundary(a) or not fed_zoo_ready(a)
                or bool(getattr(lv, 'soko_holes', ())) or a.glyphs[entry] not in G.DOOR_CLOSED):
            yield False
        step = (int(b.y + 1), int(b.x))
        blocker = (step[0] + 1, step[1])
        if (step in self._fed_zoo_contact_steps
                or lv.objects[step] in G.TRAPS or a.walking_bfs()[step] != 1
                or lv.objects[step[0], step[1] - 1] not in G.WALL
                or lv.objects[step[0], step[1] + 1] not in G.WALL):
            yield False
        contacts = [m for _, y, x, m, _ in a.get_visible_monsters()
                    if max(abs(y - b.y), abs(x - b.x)) <= 2 and has_active_attack(m)]
        glyph = int(a.glyphs[blocker])
        if (len(contacts) != 1 or not MON.is_monster(glyph) or nh.glyph_is_pet(glyph)
                or a.monster_tracker.peaceful_monster_mask[blocker]):
            yield False
        name = MON.permonst(glyph).mname
        # monst.c:632-649 gives these slow orcs one weapon attack.
        # Take one step in the narrow hall, then return to native combat.
        if name not in ('hill orc', 'Mordor orc', 'Uruk-hai') or contacts[0].mname != name:
            yield False
        yield True
        self._fed_zoo_contact_steps.add(step)
        self.journal(dict(event='fed_zoo_corridor_contact', here=here(a), turn=int(b.time),
                          step=step, blocker=blocker, species=name))
        a.move(*step)

    @Strategy.wrap
    def _clear_zoo_nymph(self):
        a = self.agent
        b = a.blstats
        level = a.current_level()
        tag = getattr(a.global_logic, '_bh_tags', {}).get(level.key())
        gate = PrizeApproach.ENTRIES.get(tag)
        if (not jf_config.SOKO_CLEAR_ZOO_NYMPH or level.key() != (Level.SOKOBAN, 1)
                or gate is None or b.y >= gate[0] - 1 or a.glyphs[gate] not in G.DOOR_CLOSED
                or getattr(level, 'soko_holes', ()) or not at_command_boundary(a)
                or b.prop_mask or b.carrying_capacity or b.hunger_state >= Hunger.WEAK
                or b.hitpoints * 4 < 3 * b.max_hitpoints or a._hurt_recently(3)
                or a.inventory.items.main_hand is None):
            yield False
        hall_x = gate[1] + 1
        monsters = [m for m in a.get_visible_monsters() if has_active_attack(m[3])]
        thieves = [m for m in monsters if m[3].mname in NYMPHS]
        if len(thieves) != 1:
            yield False
        thief, = thieves
        _, y, x, mon, _ = thief
        target = (int(y), int(x))
        position = (int(b.y), int(b.x))
        align, stance = (target[0] - 2, hall_x), (target[0] - 1, hall_x)
        if (target[1] != hall_x or not 2 <= target[0] < gate[0]
                or any(level.objects[stance[0], hall_x + dx] not in G.WALL for dx in (-1, 1))
                or any(mx != hall_x or my <= y or other.mmove > NORMAL_SPEED or has_ranged_attack(other.mname)
                       for _, my, mx, other, _ in monsters if other.mname not in NYMPHS)
                or self._last_puzzle_threat_yield is None or b.time - self._last_puzzle_threat_yield > 8):
            yield False

        binding = (tag, target)
        previous, repeats = self._puzzle_contact
        settled = (repeats >= 3 and previous == (tuple(here(a)), ((mon.mname, *target),))
                   and (self._zoo_nymph_contact is None or self._zoo_nymph_contact[0] != binding))
        if position == stance and self._zoo_nymph_contact == (binding, 'approach'):
            phase, step = 'melee', None
        elif position == align and (settled or self._zoo_nymph_contact == (binding, 'align')):
            phase, step = 'approach', stance
        elif position == (align[0], hall_x - 1) and settled:
            phase, step = 'align', align
        else:
            yield False
        if step is not None and (a.walking_bfs()[step] != 1 or level.objects[step] in G.TRAPS):
            yield False
        yield True
        # Nymphs often stay asleep (monmove.c:209-234). No sleep status is
        # assumed here: bind to repeated public contact and one armed attack.
        # Ordinary thief avoidance resumes after that attack or any changed target.
        self._zoo_nymph_contact = (binding, phase)
        self.journal(dict(event='native_zoo_nymph_contact', here=here(a), turn=int(b.time),
                          phase=phase, target=target, step=step))
        if step is None:
            a.melee_attack(*target)
        else:
            a.move(*step)

    def _zoo_gate_danger(self):
        a = self.agent
        b = a.blstats
        level = a.current_level()
        gate = PrizeApproach.ENTRIES.get(getattr(a.global_logic, '_bh_tags', {}).get(level.key()))
        if (not jf_config.SOKO_ZOO_GATE_HOLD or level.key() != (Level.SOKOBAN, 1)
                or gate is None or b.x != gate[1] + 1 or abs(b.y - gate[0]) > 1
                or not at_command_boundary(a) or b.prop_mask
                or b.hitpoints * 4 < b.max_hitpoints * 3 or b.hunger_state >= Hunger.WEAK
                or getattr(level, 'soko_holes', ())
                or level.objects[gate] not in G.DOOR_OPENED | {SS.S_ndoor}):
            return None
        threats = []
        for y in range(gate[0] - 2, gate[0] + 3):
            for x in range(gate[1] - 2, gate[1] + 1):
                glyph = int(a.glyphs[y, x])
                if (not MON.is_monster(glyph) or nh.glyph_is_pet(glyph)
                        or a.monster_tracker.peaceful_monster_mask[y, x]):
                    continue
                monster = MON.permonst(glyph)
                # mon.c:642-672 and monst.c:120-125,701-706. A fast
                # monster can close another square on the entry turn.
                reach = 2 if monster.mmove > NORMAL_SPEED else 1
                if has_active_attack(monster) and max(abs(y - gate[0]), abs(x - gate[1])) <= reach:
                    threats.append((y, x, monster.mname))
        # monst.c:522-528. The attack-and-engulf combination makes allowing
        # two contacts at the door different from an ordinary orc queue.
        if len(threats) >= 2 and any(name == 'ochre jelly' for _, _, name in threats):
            if any(threat['position'][1] > gate[1] for threat in self._nearby_puzzle_threats()):
                return None
            blocker = next((name for y, x, name in threats if (y, x) == gate), None)
            if blocker in ('soldier ant', 'leocrotta', 'Uruk-hai', 'Mordor orc', 'ogre', 'wolf',
                           'large dog', 'garter snake'):
                return gate, threats, blocker
            # Give an empty doorway one action for monsters to approach.
            # Combat or retreat owns a live contact we cannot attack here.
            if (not MON.is_monster(int(a.glyphs[gate])) and not a._hurt_recently(2)
                    and self._last_zoo_gate_hold != (tuple(here(a)), tuple(threats))):
                return gate, threats, None
        return None

    @Strategy.wrap
    def _hold_zoo_gate(self):
        danger = self._zoo_gate_danger()
        if danger is None:
            yield False
        yield True
        a = self.agent
        gate, threats, blocker = danger
        signature = (tuple(here(a)), tuple(threats))
        if signature != self._last_zoo_gate_hold:
            self._last_zoo_gate_hold = signature
            self.journal(dict(event='native_zoo_gate_hold', turn=int(a.blstats.time), here=here(a),
                              threats=threats, blocker=blocker, hp=int(a.blstats.hitpoints)))
        # hack.c:1588-1629 resolves a confirmed monster attack before
        # movement. Never spend the attack step on an empty opening.
        if blocker is not None:
            a.melee_attack(*gate)
        else:
            a.search(strategic_owned=True)

    @Strategy.wrap
    def _finish_sokoban_trial(self):
        a = self.agent
        if (os.environ.get('JF_STOP_AFTER_SOKO') != '1' or not getattr(a, '_soko_prize_logged', False)
                or self._prize_quit_attempted or a.in_atom_operation
                or not getattr(a.env, 'native_interface_enabled', False) or not at_command_boundary(a)):
            yield False
        yield True
        self._prize_quit_attempted = True
        self.journal(dict(event='sokoban_prize_quit', here=here(a), turn=int(a.blstats.time),
                          hp=int(a.blstats.hitpoints)))

        def answers():
            confirmed = False
            for _ in range(12):
                req = a.env.native_request()
                prompt, choices = req['prompt'], req['choices']
                if req['kind'] == 'more':
                    yield nh.TextCharacters.SPACE
                elif (not confirmed and req['kind'] == 'question' and prompt == 'Really quit?' and 'y' in choices):
                    # end.c:335-355. Bind quit confirmation while the engine
                    # still owns the request, before the generic input handler.
                    confirmed = True
                    yield 'y'
                elif (not confirmed and req['kind'] == 'text' and prompt.startswith('Really quit? ')):
                    # cmd.c:6043-6084. paranoid_confirm:quit uses a text prompt.
                    for char in 'yes\r':
                        if a.env.native_request()['kind'] != 'text':
                            return
                        yield char
                    confirmed = True
                elif (confirmed and req['kind'] == 'question' and 'q' in choices
                      and (prompt.startswith('Do you want to see ') or prompt == 'Do you want your possessions identified?')):
                    # end.c:801-835. Quit disclosure without requesting a dump.
                    yield 'q'
                else:
                    return

        with a.atom_operation():
            a.step(nh.Command.QUIT, answers())
        self.journal(dict(event='sokoban_prize_quit_returned', here=here(a), turn=int(a.blstats.time)))

    @Strategy.wrap
    def _puzzle(self):
        a, gl = self.agent, self.agent.global_logic
        level = a.current_level()
        pause_for_survey = jf_config.SOKO_RESURVEY_AFTER_HALLUCINATION and level.level_number > 1
        if (level.dungeon_number != Level.SOKOBAN or a.step_count == self._empty_puzzle_step
                or (pause_for_survey and a.blstats.prop_mask & nh.BL_MASK_HALLU)
                or (self.solver_started and gl.milestone > Milestone.SOLVE_SOKOBAN)):
            yield False
        yield True
        self.route_review = None
        self.assess()
        self.solver_started = True
        gl.milestone = Milestone.SOLVE_SOKOBAN
        if gl._soko_over_budget():
            return
        self.journal(dict(event='native_solver_handoff', here=here(a), purpose=self.owner.book.public()))
        if jf_config.SOKO_PRIZE_OWNER and gl.soko_prize_priority().check_condition():
            solver = gl.soko_prize_priority(approach_via=self._puzzle_approach_via)
        else:
            blocked_push = self._blocked_push_refuge.offer if jf_config.SOKO_BLOCKED_PUSH_REFUGE else None
            solver = gl.solve_sokoban_strategy(approach_via=self._puzzle_approach_via, blocked_push=blocked_push)

        # Rebid survival and combat at a safe command boundary while the
        # solver owns the turn. The previous HP-loss trigger also covers
        # threats we could not see coming.
        last_hp = int(a.blstats.hitpoints)
        last_hunger = a.blstats.hunger_state
        damage = None
        weak = False
        engulfed = False
        hallucinating = False
        threats = []

        def safety_check():
            nonlocal last_hp, last_hunger, damage, weak, engulfed, hallucinating, threats
            # display.c:1116-1171 replaces the ordinary map with the
            # swallower's interior. Combat owns this observation even if
            # resistance prevented damage on the turn we were engulfed.
            if utils.any_in(a.glyphs, G.SWALLOW):
                engulfed = True
                return True
            if pause_for_survey and a.blstats.prop_mask & nh.BL_MASK_HALLU:
                hallucinating = True
                gl.soko_boulders()
                return True
            hp = int(a.blstats.hitpoints)
            if hp < last_hp:
                damage = (last_hp, hp)
            last_hp = hp
            hunger = a.blstats.hunger_state
            # eat.c:newuhs stops travel at Weak, before the first possible faint.
            # Give the existing food and prayer strategies that boundary once.
            weak = weak or last_hunger < Hunger.WEAK <= hunger
            last_hunger = hunger
            if damage is not None or weak:
                return True
            if jf_config.SOKO_ZOO_GATE_HOLD and self._zoo_gate_danger() is not None:
                return True
            turn = int(a.blstats.time)
            prayer_due = getattr(gl, '_soko_squeeze_prayer_due', None)
            if (jf_config.SOKO_TRACK_SQUEEZE_LUCK and prayer_due is not None
                    and turn >= prayer_due and Hunger.WEAK <= hunger <= Hunger.FAINTING
                    and at_command_boundary(a) and a.emergency_strategy().check_condition()):
                gl._soko_squeeze_prayer_due = None
                self.journal(dict(event='native_solver_yielded_after_squeeze_luck', turn=turn,
                                  here=here(a), hunger=int(hunger)))
                return True
            if turn == self._last_puzzle_threat_yield:
                return False
            threats = self._nearby_puzzle_threats()
            if threats:
                # If no responder accepts, allow progress on this turn.
                self._last_puzzle_threat_yield = turn
            return bool(threats)

        started = a.step_count
        solver.until(a, safety_check).run()
        if (jf_config.DECISION1_SOKO_EMPTY_HANDOFF and level.level_number > 1
                and a.step_count == started and not (engulfed or hallucinating or damage is not None or weak or threats)):
            # A lower-floor solver that returned without input cannot advance
            # until something changes. Let another strategy act first, even
            # if remembered pits disagree with the solver's board assessment.
            self._empty_puzzle_step = started
            self.journal(dict(event='native_solver_yielded_without_input', here=here(a), turn=int(a.blstats.time)))
        if engulfed or damage is not None or weak:
            self._puzzle_contact = (None, 0)
        if engulfed:
            self.journal(dict(event='native_solver_yielded_while_engulfed', here=here(a),
                              turn=int(a.blstats.time), hp=int(a.blstats.hitpoints)))
        elif hallucinating:
            self.journal(dict(event='native_solver_yielded_for_hallucination', here=here(a), turn=int(a.blstats.time)))
        elif damage is not None:
            self.journal(dict(event='native_solver_yielded_for_damage', here=here(a),
                              turn=int(a.blstats.time), hp=list(damage)))
        elif weak:
            self.journal(dict(event='native_solver_yielded_for_hunger', here=here(a),
                              turn=int(a.blstats.time), hunger=int(a.blstats.hunger_state)))
        elif threats:
            if (jf_config.SOKO_ZOO_CORRIDOR_ALIGN or jf_config.SOKO_CLEAR_ZOO_NYMPH) \
                    and a.current_level().key() == (Level.SOKOBAN, 1):
                contact = (tuple(here(a)), tuple((m['name'], *m['position']) for m in threats))
                previous, count = self._puzzle_contact
                self._puzzle_contact = contact, count + 1 if contact == previous else 1
            self.journal(dict(event='native_solver_yielded_for_threat', here=here(a),
                              turn=int(a.blstats.time), hp=last_hp, threats=threats))

    @Strategy.wrap
    def _inventory_followup(self):
        gl = self.agent.global_logic
        advisor = gl.__dict__.get('_item_id_advisor')
        if (advisor is None or self.agent.current_level().dungeon_number == Level.SOKOBAN
                or not (advisor.handoff.pending_decision or advisor.planning_memory.plan is not None)):
            yield False
        skill = gl.item_id_advisor_step()
        if not skill.check_condition():
            yield False
        yield True
        self.route_review = None
        self.owner.book.suspend_for_native_emergency('complete_existing_inventory_advisor_handoff')
        self.journal(dict(event='native_inventory_followup', purpose=self.owner.book.public()))
        skill.run()

    @Strategy.wrap
    def _restore_armor(self):
        recovery = getattr(self.agent, '_stolen_shield_recovery', None)
        if recovery is not None and recovery.strategy().check_condition():
            yield True
            self.route_review = None
            recovery.strategy().run()
            return
        if not self.world.equipment.restoration_candidates():
            yield False
        yield True
        self.route_review = None
        self.world.equipment.restore_pending()

    def _solved_zoo_layout(self):
        a = self.agent
        b = a.blstats
        level = a.current_level()
        if (level.key() != (Level.SOKOBAN, 1) or b.prop_mask or getattr(level, 'soko_holes', ())
                or not at_command_boundary(a)):
            return None
        tag = getattr(a.global_logic, '_bh_tags', {}).get(level.key())
        door = PrizeApproach.ENTRIES.get(tag)
        if door is not None:
            ymin, ymax = PrizeApproach.REWARD_ROWS[tag]
            if ymin <= b.y <= ymax and 42 <= b.x < door[1]:
                return tag
        return None

    def _zoo_retreat_door(self):
        if jf_config.SOKO_ZOO_LOW_HP_RETREAT:
            return PrizeApproach.ENTRIES.get(self._solved_zoo_layout())
        return None

    @Strategy.wrap
    def _zoo_prize_refuge(self):
        if not jf_config.SOKO_ZOO_PRIZE_REFUGE:
            yield False
        a = self.agent
        b, gl = a.blstats, a.global_logic
        tag = self._solved_zoo_layout()
        if tag is None or getattr(a, '_soko_prize_logged', False) or b.hunger_state >= Hunger.WEAK:
            yield False
        pos = (int(b.y), int(b.x))
        if pos == self._zoo_prize_refuge_target:
            # sokoban.des:631-637. Use the native floor pickup only after
            # observing the permanent ward, and leave the scare scroll down.
            prize = gl._soko_prize_below(a.current_level())
            if pos in getattr(a, '_soko_reward_marks', ()) and prize:
                yield True
                self._zoo_prize_refuge_target = None
                a.inventory.pickup(prize)
            elif self._zoo_prize_refuge_looked != pos:
                yield True
                self._zoo_prize_refuge_looked = pos
                a.inventory.get_items_below_me()
            else:
                yield False
            return
        if (4 * b.hitpoints >= 3 * b.max_hitpoints or gl.dive.shot_recently()
                or (a.inventory.engraving_below_me or '').lower() == 'elbereth'):
            yield False
        # mon.c:642-672 and monmove.c:603-649. A fast melee contact can
        # close and strike in one turn. Use only unoccupied walking edges
        # that stay outside the public melee envelope until reaching cover.
        hostiles = [(int(y), int(x), mon) for _, y, x, mon, _ in a.get_visible_monsters()
                    if has_active_attack(mon) and max(abs(y - b.y), abs(x - b.x)) <= 6]
        fast = [(y, x, mon) for y, x, mon in hostiles if mon.mmove > NORMAL_SPEED]
        if not fast or any(has_ranged_attack(mon.mname) for _, _, mon in hostiles):
            yield False
        walking = a.walking_bfs()
        chars = a.last_observation['chars']
        prizes = [p for p in PrizeApproach.TARGETS[tag] if walking[p] > 0 and
                  (p == self._zoo_prize_refuge_target or
                   (int(chars[p]) in (ord('('), ord('"')) and nh.glyph_is_object(int(a.glyphs[p]))))]
        if not prizes:
            yield False
        target = min(prizes, key=lambda p: (int(walking[p]), p))
        reverse = a.walking_bfs(*target)
        options = []
        for step in a.neighbors(*pos, shuffle=False):
            if (walking[step] != 1 or reverse[step] != walking[target] - 1
                    or a.current_level().objects[step] in G.TRAPS):
                continue
            if any(max(abs(step[0] - y), abs(step[1] - x)) < melee_reach(mon) for y, x, mon in hostiles):
                continue
            clearance = min(max(abs(step[0] - y), abs(step[1] - x)) for y, x, _ in fast)
            options.append((clearance, step))
        if not options:
            yield False
        yield True
        _, step = max(options)
        self._zoo_prize_refuge_target = target
        self.journal(dict(event='native_zoo_prize_refuge_step', here=here(a), turn=int(b.time),
                          step=step, target=target, hp=int(b.hitpoints)))
        a.move(*step)

    @Strategy.wrap
    def _hold_were_doorway(self):
        a = self.agent
        b = a.blstats
        if (not jf_config.DECISION1_WERE_DOORWAY_HOLD or b.dungeon_number != Level.DUNGEONS_OF_DOOM
                or b.depth > 4 or b.prop_mask or b.hunger_state >= Hunger.WEAK or a.character.is_lycanthrope
                or a.character.prop.polymorph or a.in_atom_operation or not at_command_boundary(a)):
            yield False
        site = tuple(here(a))
        if (site in self._held_were_doorways or a.current_level().objects[b.y, b.x] not in G.DOOR_OPENED
                or any(distance((b.y, b.x), m[1:3]) <= 2 and has_active_attack(m[3])
                       for m in a.get_visible_monsters())):
            yield False
        # The public glyph can be visible through a gap in remembered
        # terrain, so BFS-filtered combat may not know the route yet.
        # monst.c:2121-2139 gives the human form weapon attacks. Moving
        # closer lets a change of form bring the infectious bite into reach.
        axis = ((0, -3), (0, 3), (-3, 0), (3, 0))
        height, width = a.glyphs.shape
        for dy, dx in axis:
            y, x = b.y + dy, b.x + dx
            if not (0 <= y < height and 0 <= x < width and nh.glyph_is_monster(int(a.glyphs[y, x]))):
                continue
            mon = MON.permonst(a.glyphs[y, x])
            if ord(mon.mlet) != MON.S_HUMAN or not mon.mflags2 & MON.M2_WERE:
                continue
            yield True
            self._held_were_doorways.add(site)
            self.journal(dict(event='were_doorway_hold', here=site, threat=mon.mname, turn=int(b.time)))
            a.search()
            return
        yield False

    @Strategy.wrap
    def _were_stair_escape(self):
        a = self.agent
        b = a.blstats
        level = a.current_level()
        key = level.key()
        if (not jf_config.DECISION1_WERE_STAIR_ESCAPE or key[0] != Level.DUNGEONS_OF_DOOM
                or not 2 <= key[1] <= 4 or key in self._were_stair_attempts
                or b.prop_mask or b.carrying_capacity or a.character.prop.polymorph
                or a.character.is_lycanthrope or b.hunger_state >= Hunger.WEAK
                or a.in_atom_operation or not at_command_boundary(a)):
            yield False

        def nearby_threats():
            hero = a.blstats
            return [(int(y), int(x), mon) for _, y, x, mon, _ in a.get_visible_monsters()
                    if distance((hero.y, hero.x), (y, x)) <= 3 and has_active_attack(mon)
                    and not a.monster_tracker.peaceful_monster_mask[y, x]]

        def can_leave(mon):
            # mhitu.c:1310-1317 explains the bite risk. mondata.c:930-945
            # allows nearby stalking monsters to follow across a stair.
            return (mon.mflags2 & MON.M2_WERE and not mon.mflags2 & MON.M2_STALK
                    and mon.mmove <= NORMAL_SPEED)

        threats = nearby_threats()
        if len(threats) != 1 or not can_leave(threats[0][2]):
            yield False
        y, x, monster = threats[0]
        origin = int(b.y), int(b.x)
        separation = distance(origin, (y, x))
        if separation > 2:
            yield False

        walking = a.walking_bfs()
        targets = []
        for target in level.get_stairs(down=True, up=True):
            if not 0 <= walking[target] <= 6:
                continue
            path = a.path(*origin, *target, walk_only=True)
            if len(path) == 1 or (distance(path[1], (y, x)) > separation
                                  and all(level.objects[pos] not in G.TRAPS for pos in path[1:])):
                targets.append(target)
        if not targets:
            yield False
        target = min(targets, key=lambda pos: (walking[pos], level.objects[pos] in G.STAIR_DOWN, pos))
        steps = int(walking[target])

        def unsafe():
            threats = nearby_threats()
            return (a.current_level() is not level or a.blstats.prop_mask
                    or a.blstats.hunger_state >= Hunger.WEAK or len(threats) > 1
                    or any(not can_leave(mon) for _, _, mon in threats))

        yield True
        self._were_stair_attempts.add(key)
        self.journal(dict(event='were_stair_escape_started', here=here(a), turn=int(b.time),
                          hp=int(b.hitpoints), threat=monster.mname, target=list(map(int, target))))
        try:
            if steps:
                a.go_to(*target, max_steps=steps, replan_on_blocker=True, callback=unsafe)
            if not unsafe() and (a.blstats.y, a.blstats.x) == target:
                a.move('<' if level.objects[target] in G.STAIR_UP else '>')
        except RouteUnavailable:
            return
        if a.current_level() is not level:
            self.world.navigation.remember_escape(key)
            self.journal(dict(event='were_stair_escape_crossed', here=here(a), turn=int(a.blstats.time),
                              hp=int(a.blstats.hitpoints), lycan=a.character.is_lycanthrope))

    @Strategy.wrap
    def _armed_retreat(self):
        a = self.agent
        b, dive = a.blstats, a.global_logic.dive
        either_stair = jf_config.DECISION1_ARMED_STAIR_ESCAPE
        if (not (either_stair or jf_config.DECISION1_ARMED_WERE_RETREAT)
                or b.depth > (7 if either_stair else 6) or b.depth <= 1
                or b.dungeon_number != Level.DUNGEONS_OF_DOOM or b.prop_mask or b.carrying_capacity
                or a.character.prop.polymorph or a.in_atom_operation or not at_command_boundary(a)):
            yield False
        level = a.current_level()
        pending = getattr(dive, '_armed_retreat_commit', None)
        pursuing = pending is not None and pending[0] == level.key() and b.time <= pending[2]
        hostiles = [m for m in a.get_visible_monsters()
                    if distance((b.y, b.x), m[1:3]) <= 2 and has_active_attack(m[3])]
        # mondata.c:930-945 and dog.c:590-600. A follower can make stair
        # travel no safer than the fight. Refuse faster or extra pursuers.
        if any(mon.mmove > NORMAL_SPEED or getattr(mon, 'mflags2', MON.M2_STALK) & MON.M2_STALK
               or mon.mname in ('shopkeeper', 'Wizard of Yendor')
               or (not either_stair and mon.mname not in ('wererat', 'werejackal', 'werewolf'))
               for _, _, _, mon, _ in hostiles) or len(hostiles) > 1:
            dive._armed_retreat_commit = None
            yield False
        weapon_draw = False
        if not pursuing:
            if not hostiles:
                yield False
            _, y, x, mon, _ = hostiles[0]
            if ord(mon.mlet) != MON.S_HUMAN:
                yield False
            text = a.message or ''
            low_hp = b.hitpoints * 2 <= b.max_hitpoints
            # NetHack 3.6.7 weapon.c:830-836 and mhitu.c:98-107,761-777.
            # Wielding spends the weapon attack. Thrusts and swings
            # both identify a weapon attack by the visible pursuer.
            weapon_draw = either_stair and low_hp and f'The {mon.mname} wields ' in text
            if not weapon_draw:
                hit = any(f'The {mon.mname} {verb} ' in text for verb in ('swings', 'thrusts'))
                if not hit or not a._hurt_recently(1) or distance((b.y, b.x), (y, x)) != 1:
                    yield False
                previous_hp = max((hp for turn, hp in dive._hp_history if turn == b.time - 1), default=b.hitpoints)
                heavy_hit = (previous_hp - b.hitpoints) * 4 >= b.max_hitpoints
                if not low_hp and not (either_stair and heavy_hit):
                    yield False
        retreat = dive.retreat_by_stairs(armed_pursuit=True, allow_down=either_stair,
                                         short_known_route=weapon_draw)
        if not retreat.check_condition():
            yield False
        yield True
        name = 'armed_stair_escape' if either_stair else 'armed_were_retreat'
        if not pursuing:
            self.journal(dict(event=f'{name}_started', here=here(a), turn=int(b.time),
                              hp=int(b.hitpoints), threat=mon.mname, message=a.message))
        retreat.run()
        if a.current_level().key() != level.key():
            self.journal(dict(event=f'{name}_escaped', here=here(a),
                              turn=int(a.blstats.time), hp=int(a.blstats.hitpoints)))

    def strategy(self):
        """Explicit priorities from the native survival substrate, not its tour."""
        a, gl = self.agent, self.agent.global_logic
        eye_blocker = a.feye_blocker(allow_boxed_escape=True)
        theft_avoidance = avoid_nymph_contact(a)
        armed_retreat = self._armed_retreat()
        were_stair_escape = self._were_stair_escape()
        stair_escape = nearby_stair_escape(a).condition(lambda: jf_config.DECISION1_NEARBY_STAIR_ESCAPE)
        clear_zoo_nymph = self._clear_zoo_nymph()
        hallucination_retreat = self._sokoban_retreat.while_hallucinating()
        cockatrice_ward = self._sokoban_retreat.ward_against_cockatrice()
        owlbear_ward = self._sokoban_retreat.ward_against_owlbear()
        # Give the existing approach hold its first action. The retreat can
        # then start on a fresh observation and retain ownership on its own.
        retreat = self._sokoban_retreat.strategy(lambda: self._last_puzzle_threat_yield is not None
                                                and 0 < a.blstats.time - self._last_puzzle_threat_yield <= 2,
                                                self._zoo_retreat_door)
        zoo_retreat = retreat.condition(lambda: self._zoo_retreat_door() is not None)
        # A running fight drops the outer arbitration callbacks until it returns.
        # Let the existing ranged escape recheck admission inside that fight.
        ward_emergency = a.emergency_strategy().condition(self._ward_hunger_handoff_ready)
        fast_ward_recovery = gl.dive.elbereth_rest().condition(self._fast_fight_ward_recovery_ready)
        post_fill_ward = self._ward_solved_lower_board()
        faint_guard = gl.dive.faint_guard().condition(lambda: jf_config.FAINT_GUARD)
        # eat.c:2977-2993 can make the first faint immediate. The fight may
        # start beyond the guard's radius before a native threat closes.
        # Leave idle shelter to outer arbitration. A close but low-risk
        # target can still be worth finishing while the hero is Weak.
        combat_faint_guard = gl.dive.faint_guard(allow_idle=False).condition(lambda: (
            jf_config.DECISION1_FIGHT_FAINT_GUARD
            and a.blstats.dungeon_number == Level.DUNGEONS_OF_DOOM and a.blstats.depth <= 4
            and not a.in_atom_operation and at_command_boundary(a)))
        projectile_cover = getattr(a, '_projectile_cover', None)
        cover_skills = [('projectile_cover', projectile_cover.strategy())] if projectile_cover is not None else []
        stealth_prize_route = self._stealth_prize_route.step().condition(lambda: jf_config.SOKO_STEALTH_PRIZE_ROUTE)
        fight = a.fight2().preempt(a, [self._native(ward_emergency, 'ward_hunger_emergency'),
                                       self._native(combat_faint_guard, 'combat_faint_guard'),
                                       *(self._native(skill, name) for name, skill in cover_skills),
                                       self._native(fast_ward_recovery, 'fast_ward_recovery'),
                                       self._native(post_fill_ward, 'post_fill_ward'),
                                       self._native(eye_blocker, 'passive_eye_blocker'),
                                       self._native(armed_retreat, 'armed_retreat'),
                                       self._native(were_stair_escape, 'were_stair_escape'),
                                       self._native(stair_escape, 'nearby_stair_escape'),
                                       self._native(hallucination_retreat, 'sokoban_hallucination_retreat'),
                                       self._native(cockatrice_ward, 'sokoban_cockatrice_ward'),
                                       self._native(clear_zoo_nymph, 'clear_zoo_nymph'),
                                       self._native(theft_avoidance, 'avoid_nymph_contact'),
                                       self._native(self._zoo_prize_refuge(), 'sokoban_zoo_prize_refuge'),
                                       self._native(self._door_refuge.strategy(), 'defensive_door_refuge'),
                                       self._native(zoo_retreat, 'sokoban_zoo_retreat'),
                                       self._native(owlbear_ward, 'sokoban_owlbear_ward'),
                                       self._native(self._hold_zoo_gate(), 'sokoban_zoo_gate_hold'),
                                       self._native(stealth_prize_route, 'stealth_prize_route'),
                                       self._native(self._close_fed_zoo_contact(), 'fed_zoo_corridor_contact')],
                                   continue_after_preemption=False)
        skills = [
            ('finish_sokoban_trial', self._finish_sokoban_trial()),
            ('critical_healing', a.critical_healing()),
            ('blind_combat_escape', a.blind_combat_escape()),
            ('unihorn', a.unihorn()),
            ('deadly_status_and_hunger', a.emergency_strategy()),
            ('critical_ward_recheck', gl.dive.ward_recheck.strategy().condition(
                lambda: jf_config.DECISION1_CRITICAL_WARD_RECHECK)),
            *cover_skills,
            ('unseen_threat', a.unseen_threat()),
            ('urgent_sustenance_sequence', gl.sustenance_sequence().condition(lambda: jf_config.SUSTENANCE_PLAN)),
            ('nearby_stair_escape', stair_escape),
            ('fight_or_flight', a.fight_or_flight()),
            ('conflict_recovery', gl.conflict_ring_off()),
            ('combat_items', gl.combat_items()),
            ('passive_eye_blocker', eye_blocker),
            ('engulfed_fight', a.engulfed_fight()),
            ('meal_equipment_recovery', a.inventory.meal_equipment.strategy()),
            ('were_unload', a.were_unload().condition(lambda: jf_config.LYCAN_FIXES)),
            ('unload_to_eat', a.unload_to_eat()),
            ('faint_shelter', gl.dive.faint_shelter()),
            ('faint_guard', faint_guard),
            ('blocked_push_refuge', self._blocked_push_refuge.strategy()),
            ('sokoban_zoo_prize_refuge', self._zoo_prize_refuge()),
            ('defensive_door_refuge', self._door_refuge.strategy()),
            ('were_doorway_hold', self._hold_were_doorway()),
            ('sokoban_retreat', retreat),
            ('sokoban_hallucination_retreat', hallucination_retreat),
            ('armed_retreat', armed_retreat),
            ('were_stair_escape', were_stair_escape),
            ('retreat_and_heal', gl.dive.elbereth_rest().condition(lambda: jf_config.SURVIVAL_IN_TOUR)),
            ('retreat_upstairs', gl.dive.retreat_upstairs().condition(lambda: jf_config.SURVIVAL_IN_TOUR)),
            ('sokoban_top_retreat', gl.soko_top_retreat()),
            ('sokoban_blind_wait', gl.soko_blind_wait()),
            ('water_demon_vigil', gl.dive.water_demon_vigil()),
            ('food_shop_obligations', a.inventory.recover_food_shop_obligations()),
            ('ring_recovery', gl.recover_ring_trial()),
            ('amulet_recovery', gl.recover_amulet_trial()),
            ('armor_restoration', self._restore_armor()),
            ('owned_tool_equipment', a.inventory.tool_equipment.strategy()),
            ('owned_floor_recovery', a.inventory.floor_recovery.strategy()),
            ('urgent_carried_food', a.eat_from_inventory().condition(lambda: a.blstats.hunger_state >= Hunger.WEAK)),
            ('urgent_floor_food', a.eat_staple_from_ground().condition(lambda: a.blstats.hunger_state >= Hunger.WEAK)),
            ('urgent_corpse_food', a.eat_corpses_from_ground(only_below_me=False, walk_only=True).condition(lambda: a.blstats.hunger_state >= Hunger.WEAK)),
            ('underfoot_entrance_ascent', self.world.navigation.ascend_known_entrance_underfoot().condition(
                lambda: jf_config.DECISION1_SHORT_ENTRANCE_ASCENT)),
            ('were_refetch', a.were_refetch(underfoot_only=True).condition(
                lambda: jf_config.DECISION1_WERE_REFETCH and jf_config.LYCAN_FIXES)),
            ('clear_zoo_nymph', clear_zoo_nymph),
            ('avoid_nymph_contact', theft_avoidance),
            ('sokoban_cockatrice_ward', cockatrice_ward),
            ('hold_fast_puzzle_contact', self._hold_fast_puzzle_contact()),
            ('post_fill_ward', post_fill_ward),
            ('align_zoo_corridor', self._align_zoo_corridor()),
            ('sokoban_owlbear_ward', owlbear_ward),
            ('sokoban_zoo_gate_hold', self._hold_zoo_gate()),
            ('stealth_prize_route', stealth_prize_route),
            ('fed_zoo_corridor_contact', self._close_fed_zoo_contact()),
            ('fight', self._fight_with_handoffs(fight)),
            ('hungry_floor_meal', self._hungry_floor_meal().condition(
                lambda: jf_config.DECISION1_HUNGRY_FLOOR_MEAL or jf_config.DECISION1_HUNGRY_ADJACENT_MEAL
                or jf_config.DECISION1_PERISHABLE_FLOOR_MEAL)),
            ('collect_food_reserve', self._collect_food_reserve()),
            ('first_spare_projectile', self.world.loot.first_spare_projectile(
                route_owner=lambda: self.world.navigation.owns_route_transaction).condition(
                    lambda: jf_config.DECISION1_FIRST_PROJECTILE)),
            ('shed_empty_wand', self.world.loot.shed_empty_wand()),
            ('bear_trap_escape', a.escape_bear_trap()),
            ('follow_guard', gl.follow_guard()),
            ('unsqueeze', a.unsqueeze()),
            ('unbox_boulders', a.unbox_boulders()),
            ('rust_exit', a.recover_rust_exit()),
            ('sokoban_exit', a.soko_exit_break()),
            ('gas_escape', a.gas_escape()),
            ('blindfold_recovery', a.unstick_blindfold()),
            ('cure_disease', a.cure_disease()),
            ('blind_hunger_retreat', self._blind_hunger_retreat()),
            ('blind_doorway_retreat', self._blind_doorway_retreat()),
            # Recheck damage and emergency resources after each status wait.
            ('unexpected_status', gl.wait_out_unexpected_state_strategy(once=True)),
            ('sokoban_food', gl.soko_food().condition(lambda: jf_config.SOKO_GATHER
                and a.current_level().dungeon_number == Level.SOKOBAN and not a.hostile_near(5))),
            ('sokoban_rock_reserve', gl.soko_rocks()),
            ('wear_sokoban_prize', gl.wear_soko_prize()),
        ]
        native = [self._native(skill, name) for name,skill in skills]
        recovery_index = next(i for i,(name,_) in enumerate(skills) if name == 'armor_restoration')
        native.insert(recovery_index, self._inventory_followup())
        native.append(self._puzzle())
        return self._turn().repeat().preempt(a, native, continue_after_preemption=False).repeat()
