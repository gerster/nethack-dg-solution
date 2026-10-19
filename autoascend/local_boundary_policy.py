"""Explicit local artifact -> fresh menu -> owned task; no default activation."""
import hashlib
import json
from pathlib import Path
from . import local_boundary_menu, local_boundary_ranker
from .boundary_task import BoundaryTask


class LocalBoundaryPolicy:
    def __init__(self,agent,path):
        self.agent=agent;raw=Path(path).read_bytes()
        self.sha256=hashlib.sha256(raw).hexdigest();self.model=json.loads(raw)
        self.task=None;self.attempted=set()
        agent.log('LOCAL boundary model sha256='+self.sha256)

    def proposal(self):
        if self.task is not None and self.task.status=='active':return {'continue_task':True}
        menu=local_boundary_menu.build(self.agent)
        if menu is None or local_boundary_ranker.choose(self.model,menu)!='boundary_push':return None
        p=menu['legal_actions']['boundary_push']['proposal']
        key=(tuple(p['level']),tuple(p['rock']),tuple(p['dest']))
        if key in self.attempted:return None
        task=BoundaryTask(self.agent)
        if task.status!='active':return None
        return {'menu':menu,'task':task,'key':key}

    def execute(self,proposal):
        if not proposal:return False
        if not proposal.get('continue_task'):
            # Revalidate the whole public decision packet before task ownership.
            if local_boundary_menu.build(self.agent)!=proposal['menu']:return False
            self.task=proposal['task'];self.attempted.add(proposal['key'])
            self.agent.log('LOCAL boundary selected sha256='+self.sha256)
        if self.task is None:return False
        moved=self.task.advance(self.agent)
        if self.task.status!='active':
            self.agent.log(f'LOCAL boundary end status={self.task.status} reason={self.task.reason} actions={self.task.actions}')
        return moved
