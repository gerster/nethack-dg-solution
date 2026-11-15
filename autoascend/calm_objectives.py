"""Two bounded decisions over the same freshly admitted public action set."""
import json


def groups(packet):
    result = {}
    for key, description in packet['candidates'].items():
        if key == 'continue_milestone':
            goal = ('continue_current_milestone' if packet.get('authority') else 'explore_current_floor')
        elif key == 'strategic_search_current_area':
            goal = 'search_current_area'
        elif key.startswith('wand_'):
            goal = 'inventory_'+key.rsplit('_',1)[0]
        elif key == 'release_shared_progression':
            goal = 'delegate_legacy_route'
        elif key=='progression_seek_sokoban':
            goal='seek_sokoban_entrance'
        elif key.startswith('navigate_stair_'):
            goal = 'travel_'+key
        elif key.startswith(('meal_', 'food_acquire_')):
            goal = 'obtain_or_eat_food'
        else:
            goal = 'inventory_preparation'
        result.setdefault(goal, {})[key] = description
    return result


def choose(packet, original, rules, transport, fresh, log):
    options = groups(packet)
    state = {k:v for k,v in packet.items() if k not in ('candidates','inventory_context')}
    criteria = {goal:json.dumps(dict(objective=goal, available_exact_actions=actions,
        limits='Admission only; no guaranteed food or survival benefit. Goal selection executes nothing.'),sort_keys=True)
        for goal,actions in options.items()}
    body = dict(model='gemini-decision-1',input=[dict(type='text',text=rules+
        '\nChoose a concrete objective first. A second stage will bind one of its already-admitted actions. Do not infer a goal is completed from choosing it.\n\n'+json.dumps(state,sort_keys=True))],
        questions=dict(objective=dict(type='choice',instructions='Select one offered objective for the next bounded work segment, comparing public resources, progression and uncertainty.',criteria=criteria)))
    calls = []
    def request(body, question):
        value = transport(body)
        calls.append(dict(usage=value.get('usage'),http_attempts=getattr(transport,'last_attempts',None)))
        answers = value.get('answers')
        if (not isinstance(answers,dict) or set(answers)!={question}
                or not isinstance(answers[question],dict)):
            raise ValueError('Invalid objective-stage answer')
        choice = answers[question].get('choice')
        if not isinstance(choice,str) or choice not in body['questions'][question]['criteria']:
            raise ValueError('Unoffered objective-stage choice')
        return choice
    try:
        goal = request(body,'objective')
        log('CALM_OBJECTIVE selected '+json.dumps(dict(objective=goal,executed=False),sort_keys=True))
        # No second paid decision, and no binding, after public state changes.
        if not fresh():
            return dict(objective_stale=True)
        actions = options[goal]
        if len(actions)==1:
            action = next(iter(actions))
        else:
            second = dict(model=original['model'],input=[dict(original['input'][0])],
                questions=dict(intent=dict(original['questions']['intent'])))
            second['input'][0]['text']+='\nSelected objective: '+goal+'. Choose only an offered member action; the goal has not executed.'
            second['questions']['intent']['criteria']=actions
            action = request(second,'intent')
        return dict(answers=dict(intent=dict(choice=action)),objective=goal)
    finally:
        # Every successful paid stage has its own usage, even if a later stage
        # refuses or the public binding becomes stale. No payload/key logging.
        for n,call in enumerate(calls):
            log('CALM_POLICY usage '+json.dumps(dict(actual_api_call=True, model='gemini-decision-1', objective_stage=n+1, actual_invoice='UNKNOWN', **call),sort_keys=True))
