"""Time-based action hysteresis. Never replaces missing landmark observations."""
import math
class ActionMemory:
    def __init__(self):self.reset()
    def reset(self):
        self.scores={};self.active=None;self.candidate=None;self.since=None
        self.last_t=None;self.supported=-1e9;self.votes=0
    def update(self,raw,t):
        if self.last_t is not None and (t<=self.last_t or t-self.last_t>1.):self.reset()
        dt=t-self.last_t if self.last_t is not None else .25;self.last_t=t
        alpha=1-math.exp(-dt/.30)
        self.scores={k:(1-alpha)*self.scores.get(k,v)+alpha*v for k,v in raw.items()}
        order=sorted(self.scores,key=self.scores.get,reverse=True)
        top=order[0];score=self.scores[top];margin=score-self.scores[order[1]] if len(order)>1 else score
        if self.active and raw.get(self.active,0)>=.45:self.supported=t
        strong=score>=(.55 if self.active is None else .62) and margin>=.10 and raw.get(top,0)>=.50
        if strong:
            if self.candidate!=top:self.candidate=top;self.since=t;self.votes=1
            else:self.votes+=1
            dwell=.25 if self.active is None else (.45 if top=='idle' else .5)
            if top==self.active or self.votes>=2 and t-self.since>=dwell:
                self.active=top;self.supported=t
        else:self.candidate=None;self.since=None;self.votes=0
        retained=self.active is not None and top!=self.active
        if self.active and t-self.supported>1.2:self.active=None
        return dict(label=self.active,stable=self.active is not None,confidence=self.scores.get(self.active,score),
            timestamp=t,reason=None if self.active else 'CLASSIFYING',probabilities=dict(self.scores),
            retained=retained and self.active is not None,candidate=top)
