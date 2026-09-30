import argparse,json,sys
from . import solve,solve_general,solve_bidirectional,solve_cached,solve_weighted,Limits

def main():
    p=argparse.ArgumentParser(description='Recover Sokoban from a complete current observation')
    p.add_argument('input',help='JSON observation path, or - for stdin')
    p.add_argument('--seconds',type=float,default=10)
    p.add_argument('--states',type=int,default=100000)
    p.add_argument('--expansions',type=int,default=50000)
    p.add_argument('--memory-mb',type=float,default=512)
    p.add_argument('--no-accelerator',action='store_true')
    p.add_argument('--no-references',action='store_true')
    p.add_argument('--reference-fraction',type=float,default=0.5)
    p.add_argument('--algorithm',choices=('production','forward','bidirectional','forward-cached','weighted'),default='production')
    p.add_argument('--terminal-masks',type=int,default=10000)
    p.add_argument('--matching-cache-states',type=int,default=20000000)
    p.add_argument('--heuristic-weight',type=float,default=3.0)
    args=p.parse_args()
    try:
        if args.input=='-':o=json.load(sys.stdin)
        else:
            with open(args.input) as f:o=json.load(f)
        limits=Limits(args.seconds,args.states,args.expansions,args.memory_mb)
        if args.algorithm=='bidirectional':r=solve_bidirectional(o,limits,terminal_masks=args.terminal_masks)
        elif args.algorithm=='weighted':r=solve_weighted(o,limits,heuristic_weight=args.heuristic_weight)
        elif args.algorithm=='forward-cached':r=solve_cached(o,limits,matching_cache_states=args.matching_cache_states)
        elif args.algorithm=='forward':r=solve_general(o,limits,accelerator=not args.no_accelerator)
        else:r=solve(o,limits,accelerator=not args.no_accelerator,references=not args.no_references,reference_fraction=args.reference_fraction)
    except (OSError,ValueError) as e:r={'status':'invalid_state','reason':str(e),'commands':''}
    print(json.dumps(r,indent=2))
    return 0 if r['status']=='solved' else 2
if __name__=='__main__':raise SystemExit(main())
