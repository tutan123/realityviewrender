"""Appearance-assisted 3-D surface tracking on observed instances only."""
from functools import partial
import numpy as np
from rvr.geometry.v18_tracks import unambiguous,main,evaluate


def distance(a,b):
    if a is None or b is None:return 0.
    # Reduce sensitivity to brightness changes between two auto-exposed cameras.
    d=a.astype(float)-b
    return min(1.,np.linalg.norm(d-.55*d.mean())/78.)


def associate(views,previous,counter,shared=True,strict=True,*,weight=.9):
    groups=[]
    for obs in sorted(views,key=lambda r:-r.count):
        edges=[(np.linalg.norm(obs.xyz[:2]-g[0].xyz[:2])+weight*distance(obs.color,g[0].color),j)
               for j,g in enumerate(groups) if all(x.camera!=obs.camera for x in g)]
        if shared and edges and min(edges)[0]<1.75:groups[min(edges)[1]].append(obs)
        else:groups.append([obs])
    costs=np.full((len(previous),len(groups)),1e3)
    for i,(_,p,v,old) in enumerate(previous):
        for j,group in enumerate(groups):
            new=group[0]
            # A moving mask can expose a different face of the vehicle.
            residual=np.linalg.norm(new.xyz[:2]-p-v)
            before=np.linalg.norm(new.xyz[:2]-p)
            change=min(distance(new.color,item.color) for item in old)
            dz=abs(old[0].xyz[2]-new.xyz[2])
            costs[i,j]=min(residual,before+.45)+weight*change+.4*dz
    links={j:i for i,j in unambiguous(costs,limit=2.35,margin=.42)}
    state=[]
    for j,g in enumerate(groups):
        pos=g[0].xyz[:2]
        if j in links:
            tid,p,v,_=previous[links[j]]
            velocity=.35*v+.65*(pos-p)
        else:
            velocity=np.zeros(2)
            tid=counter
            counter+=1
        state.append((tid,pos,velocity,g))
        for item in g:item.track=tid
    return state,counter


def trial(frames):
    return {key:evaluate(frames,True,True,tracker=partial(associate,weight=w))
            for key,w in [('geometry',0.),('appearance',.9),('conservative',1.6)]}


if __name__=='__main__':
    main(trial)
