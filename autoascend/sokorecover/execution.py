"""One-command / observe / stop adapter. Transport is supplied by integration."""
from .model import parse,InputError
from .checker import step,replay,fingerprint,IllegalCommand

def execute(observation,result,send,observe,cancel=None):
    """send(single_vi_key), observe()->full JSON. Callbacks must be bounded.

    The adapter owns no processes and retries no command. A timed-out send may
    already have taken effect, so any callback error blocks and requires a fresh
    observation before solving again. The caller must provide synchronous,
    bounded callbacks (e.g. a controller RPC with a request timeout).
    """
    issued=0;last=observation
    def stop(status,reason):return dict(status=status,reason=reason,issued=issued,last_observation=last)
    if observation.get('planning_only'):return stop('blocked','hypothetical static plan requires fresh native clearance')
    if result.get('status')!='solved':return stop('blocked','only independently checked solved results may execute')
    try:
        parse(observation);replay(observation,result['commands'])
        last=observe();parse(last)
        if fingerprint(last)!=fingerprint(observation):return stop('blocked','initial observation mismatch or level change')
        for key in result['commands']:
            if cancel and cancel():return stop('cancelled','interrupted before next command')
            parse(last)
            predicted,_=step(last,key)
            send(key);issued+=1
            # Observation is mandatory even for the very last command.
            last=observe();parse(last)
            if fingerprint(last)!=fingerprint(predicted):return stop('blocked','execution mismatch or level change')
            if last['runtime']['sokoban_rules']!=predicted['runtime']['sokoban_rules']:return stop('blocked','Sokoban flag mismatch')
        if last['traps']:return stop('blocked','final observation is unfinished')
        return stop('solved','completion confirmed in final observation')
    except KeyboardInterrupt:return stop('cancelled','keyboard interruption; obtain a fresh observation')
    except (InputError,IllegalCommand,KeyError,ValueError) as e:return stop('blocked',str(e))
    except Exception as e:return stop('blocked','transport/observation failure: '+str(e))
