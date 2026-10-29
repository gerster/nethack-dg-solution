"""Public exit knowledge for offered mapping, not map completeness or travel policy.

NetHack3.6.7 read.c:1545-1581 maps terrain but does not guarantee a useful
route. Level.get_stairs reads the bot's remembered public terrain only.
"""


def offered(actions, items):
    by_ref = {i['ref']: i for i in items}
    return any(a.get('action') == 'read' and not a.get('identify_target')
               and by_ref.get(a.get('letter'), {}).get('known_type') == 'magic mapping'
               for a in actions)


def context(agent):
    level = agent.current_level()
    current = [int(agent.blstats.dungeon_number), int(agent.blstats.level_number)]
    if list(level.key()) != current:
        return dict(available=False, reason='public level memory does not match current level')
    milestone = agent.global_logic.milestone
    return dict(available=True, level=current,
                current_bot_objective=getattr(milestone, 'name', str(milestone)),
                known_up_stairs=[list(map(int, p)) for p in sorted(level.get_stairs(up=True))],
                known_down_stairs=[list(map(int, p)) for p in sorted(level.get_stairs(down=True))])


def enrich(packet, facts):
    if facts is None:
        return
    for key, action in packet['legal_actions'].items():
        if offered([action], packet['items']):
            packet['decision_context']['actions'][key]['public_mapping_context'] = facts
