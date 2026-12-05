"""Learn lift-cycle intents and direct motor commands from camera-derived observation records."""
import numpy as np
from scipy.spatial import cKDTree

from delta_control import DELTA_XY_METERS


def local(v,yaw):
    s,c=yaw[...,0],yaw[...,1]
    return np.stack((v[...,0]*c+v[...,1]*s,v[...,1]*c-v[...,0]*s),axis=-1)


def world(v,yaw):
    return local(v,yaw*np.array([-1.,1.]))


def motion_key(s,prev,a):
    yaw=s[...,-2:]
    tip=local(s[...,:2]/5,yaw)
    goal=local(s[...,3:5]/5,yaw)
    move=local((s[...,:2]-prev[...,:2])/5,yaw)
    # The optical frame defines relative heading zero by successful demo images.
    return np.concatenate((tip/.04,goal/.08,s[...,2:3]/.25,yaw/.55,move/.025,
                           local(a[...,:2],yaw)*.4,a[...,2:3]*.85,np.arcsinh(goal/.01)*.85,
                           np.arcsinh(yaw[...,0:1]/.08)*.70,(1-yaw[...,1:])*.7),axis=-1)


def place(s):
    return np.concatenate((s[...,3:5]/.04,s[...,-2:]/.10),axis=-1)


def segment(s):
    yaw=s[...,-2:]
    goal=local(s[...,3:5]/5,yaw);tip=local(s[...,:2]/5,yaw)
    return np.concatenate((np.arcsinh(goal/.04)*1.5,goal/.10,yaw/.35,tip/.18),axis=-1)


class PixelCycles:
    commit=3

    def __init__(self,records):
        keys=[];modes=[];ends=[];targets=[];commands=[];gates=[];gate_labels=[]
        initial=[];intents=[];durations=[];offset=0
        for s,a in records:
            low=a[:,2]<=0
            bounds=np.diff(np.r_[False,low,False].astype(np.int32))
            down=np.flatnonzero(bounds==1);up=np.flatnonzero(bounds==-1)
            desc=np.zeros((len(s),4));start=0
            for begin,end in zip(down,up):
                xy=local(s[begin,:2]/5,s[begin,-2:])/.035
                push=local(a[begin:end,:2].mean(axis=0),s[begin,-2:])
                intent=np.r_[xy,1.5*push];desc[start:end]=intent
                initial.append(segment(s[start]));intents.append(intent);durations.append(end-start)
                start=end
            t=np.arange(len(s)-self.commit+1);times=t[:,None]+np.arange(self.commit)
            rest=t>np.flatnonzero(low)[-1];poses=place(s[t])
            keep=np.unique(np.column_stack((np.round(poses/.06),rest)),axis=0,return_index=True)[1]
            gates.append(poses[keep]);gate_labels.append(rest[keep])
            old=np.vstack((s[:1],s[:-1]));last=np.vstack((np.zeros((1,3)),a[:-1]))
            keys.append(np.column_stack((motion_key(s,old,last)[t],desc[t])))
            ends.extend([offset+len(t)]*len(t));offset+=len(t);modes.append(rest)
            cmd=a[times].copy();cmd[...,:2]=local(cmd[...,:2],s[t,None,-2:]);commands.append(cmd)
            tip=local(s[:,:2]/5+DELTA_XY_METERS*a[:,:2],s[:,-2:])
            targets.append(tip[times])
        self.features=np.concatenate(keys);self.modes=np.concatenate(modes);self.ends=np.array(ends)
        self.commands=np.concatenate(commands);self.target=np.concatenate(targets)
        self.chooser=cKDTree(initial);self.intents=np.stack(intents);self.durations=np.array(durations)
        self.gate=cKDTree(np.concatenate(gates));self.gate_labels=np.concatenate(gate_labels)
        self.tables=[]
        for val in (False,True):
            ids=np.flatnonzero(self.modes==val);self.tables.append((cKDTree(self.features[ids]),ids))
        self.reset()

    def reset(self):
        self.previous=None;self.action=np.zeros(3);self.index=None
        self.pending=[];self.intent=None;self.remaining=0;self.was_down=False

    def act(self,s):
        if not self.pending:
            d,ids=self.gate.query(place(s),k=17)
            rest=np.average(self.gate_labels[ids],weights=1/np.maximum(.02,d))>=.60
            if rest:
                self.intent=None;desc=np.zeros(4)
            else:
                if self.intent is None or self.remaining<=0:
                    _,i=self.chooser.query(segment(s))
                    self.intent=self.intents[i];self.remaining=self.durations[i]+self.commit
                desc=self.intent
            q=np.r_[motion_key(s,self.previous if self.previous is not None else s,self.action),desc]
            tree,map_ids=self.tables[int(rest)];dist,i=tree.query(q);idx=map_ids[i]
            if self.index is not None:
                nxt=self.index+self.commit
                if nxt<self.ends[self.index] and self.modes[nxt]==rest and np.linalg.norm(self.features[nxt]-q)<=dist+.6:
                    idx=nxt
            self.index=idx
            acts=self.commands[idx].copy();acts[:,:2]=world(acts[:,:2],s[-2:])
            self.pending.extend(acts)
        a=self.pending.pop(0).copy();j=self.commit-1-len(self.pending)
        ypos=world(self.target[self.index,j],s[-2:])
        delta=(ypos-s[:2]/5)/DELTA_XY_METERS
        a[:2]=np.clip((a[:2]+delta)/2,-1,1)
        if self.was_down and a[2]>0:
            self.intent=None
        self.was_down=a[2]<=0;self.remaining-=1;self.action=a;self.previous=s
        return a
