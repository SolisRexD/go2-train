"""Independent native MuJoCo / SDK-order closed loop. No mjlab, terrain oracle or robot connection."""
import argparse, json, math
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
LEGS=("FR","FL","RR","RL")
SDK=[f"{l}_{j}_joint" for l in LEGS for j in ("hip","thigh","calf")]
CASES=("run","stop_restart","reverse","side","turn","threshold","ledge_up","ledge_down",
       "stairs_up","stairs_down","gap","depression")
Q0=np.array([(-.1 if l[1]=="R" else .1) if j==0 else (.9 if j==1 else -1.8)
             for l in LEGS for j in range(3)])
def put(e,k,v):e.set(k," ".join(f"{x:.8g}" for x in v))


class Trial:
    def __init__(self,kind,seed,stress,lag_override="as_drawn", *, staircase=None):
        rng=np.random.default_rng(seed);self.kind=kind;self.stress=stress
        root=ET.parse(ROOT/"go2-lab/go2_supermimic/robot/go2.xml").getroot()
        root.remove(root.find("asset"));root.remove(root.find("sensor")) if root.find("sensor") is not None else None
        for parent in root.iter():
            for g in list(parent):
                if g.tag=="geom" and ("mesh" in g.attrib or g.get("class")=="visual"):parent.remove(g)
        ET.SubElement(root,"option",timestep=".005",integrator="implicitfast",iterations="40")
        wb=root.find("worldbody");body=wb.find("body"); inert=body.find("inertial")
        mass_scale=rng.uniform(.91,1.12) if stress else rng.uniform(.98,1.02)
        if staircase is not None and not stress:mass_scale=1.
        inert.set("mass",str(float(inert.get("mass"))*mass_scale))
        put(inert,"diaginertia",np.fromstring(inert.get("diaginertia"),sep=" ")*mass_scale)
        com=rng.uniform(-.018,.018,3) if stress else np.zeros(3)
        put(inert,"pos",np.fromstring(inert.get("pos"),sep=" ")+com)
        fr=rng.uniform(.36,1.12) if stress else rng.uniform(.7,1.)
        self.height=float(rng.uniform(.06,.17) if stress else rng.uniform(.03,.09))
        self.width=float(rng.uniform(.055,.17) if stress else rng.uniform(.03,.1))
        tread=float(rng.uniform(.25,.38));first=1.1
        self.speed=.62
        if staircase is not None:
            if kind not in ("stairs_up", "stairs_down"):
                raise ValueError("fixed stair trials require stairs")
            self.height,tread,first,self.speed=staircase
            if not stress:fr=0.85
        h=self.height; w=self.width
        if kind=="threshold": seq=[(w,h),(.7,0),(w,h)]
        elif kind=="gap": seq=[(w,-.20),(.7,0),(w,-.20)]
        elif kind=="depression":seq=[(.50,-h)]
        elif kind=="ledge_up":seq=[(.75,h)]
        elif kind=="ledge_down":seq=[(.75,-h)]
        elif kind.startswith("stairs"):
            sign=1 if kind=="stairs_up" else -1
            seq=[(tread,sign*i*h) for i in range(1,5)]
        else:seq=[]
        self.is_obs=bool(seq);self.end=first+sum(d for d,z in seq)
        seg=[(-8.,first,0.)];left=first
        for length,z in seq:seg.append((left,left+length,z));left+=length
        seg.append((left,18.,seq[-1][1] if kind.startswith("stairs") else 0.))
        self.segments=seg
        for i,(x0,x1,z) in enumerate(seg):
            g=ET.SubElement(wb,"geom",name=f"ground{i}",type="box",condim="3",priority="1")
            put(g,"friction",[fr,.005,.0005]);put(g,"pos",[(x0+x1)/2,0,(z-2)/2]);put(g,"size",[(x1-x0)/2,3,(z+2)/2])
        act=ET.SubElement(root,"actuator")
        gain=rng.uniform(.86,1.14) if stress else 1.
        for i,name in enumerate(SDK):
            inertia=.000111842*(6.33*(1.5 if i%3==2 else 1))**2
            root.find(f".//joint[@name='{name}']").set("armature",str(inertia))
            kp=inertia*(20*math.pi)**2*gain;kd=4*inertia*20*math.pi*gain
            limit=(45.43 if i%3==2 else 23.7)*(.9 if stress else 1)
            ET.SubElement(act,"position",name=name,joint=name,kp=str(kp),kv=str(kd),forcerange=f"{-limit} {limit}")
        self.m=m=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"));self.d=d=mj.MjData(m)
        self.qadr=[m.joint(n).qposadr[0] for n in SDK];self.vadr=[m.joint(n).dofadr[0] for n in SDK]
        self.footids=[m.site(l).id for l in LEGS]
        self.ground=np.array([(mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,i) or "").startswith("ground") for i in range(m.ngeom)])
        self.other=np.array([not self.ground[i] and "_foot_collision" not in (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,i) or "") for i in range(m.ngeom)])
        self.nonfoot=0;d.qpos[2]=.32;self.yaw0=0. if not self.is_obs else rng.uniform(-.12,.12)
        d.qpos[3:7]=[math.cos(self.yaw0/2),0,0,math.sin(self.yaw0/2)]
        d.qpos[self.qadr]=Q0;d.ctrl[:]=Q0
        mj.mj_forward(m,d);mj.mj_step(m,d,nstep=40);mj.mj_forward(m,d)
        self.start=d.qpos[:2].copy();self.prev=Q0.copy();self.cmd=np.zeros(3)
        self.hist=np.zeros((11,45),np.float32);self.mask=np.zeros(11,np.float32)
        self.rng=rng;self.bias=rng.uniform(-.018,.018,12) if stress else np.zeros(12)
        self.delay=int(rng.integers(1,3)) if stress else 0
        if lag_override in ("no_motor","neither"):self.delay=0
        self.sensor_delay=bool(stress and lag_override not in ("no_sensor","neither"))
        self.queue=[Q0.copy()]*self.delay
        self.old_sensor=None;self.age=0;self.errors=[];self.yaw_errors=[];self.rollrates=[];self.gyro_last=None
        self.maxside=0.;self.clear_ticks=0;self.cleared=False;self.fell=False;self.end_x=0.;self.heading=0.
        self.max_tilt=0.;self.outside=False;self.foot_edge_ticks=0;self.idle_speed=[]
        self.info=dict(height_m=h,width_m=w,tread_m=tread,friction=fr,first_m=first,
            mass_scale=mass_scale,com_shift_m=com.tolist(),gain_scale=gain,actuation_delay_ticks=self.delay,
            sensor_delay_ticks=int(self.sensor_delay),
            start_yaw=self.yaw0,encoder_bias_max_rad=float(abs(self.bias).max()),seed=seed)

        if self.is_obs:self.info["forward_command"]=self.speed

    def observation(self,t):
        desired={"run":[1.2,0,0],"reverse":[-.35,0,0],"turn":[0,0,.65],"side":[0,.28,0],
                 "stop_restart":[0 if 2.5<t<4.5 else .64,0,0]}.get(self.kind,[self.speed,0,0])
        self.cmd+=np.clip(desired-self.cmd, -np.array([.6,.5,1.5])*.02,np.array([.6,.5,1.5])*.02)
        d=self.d;rot=d.xmat[1].reshape(3,3)
        sensed=np.r_[d.qvel[3:6],-rot[2],d.qpos[self.qadr]+self.bias,d.qvel[self.vadr]]
        if self.stress:
            sensed+=self.rng.normal(size=30)*np.r_[[.035]*3,[.012]*3,[.003]*12,[.15]*12]
            prev=self.old_sensor;self.old_sensor=sensed.copy()
            if prev is not None and self.sensor_delay:sensed=prev
        self.hist[:-1]=self.hist[1:];self.mask[:-1]=self.mask[1:]
        self.hist[-1]=np.r_[sensed,self.prev,self.cmd];self.mask[-1]=1

    def step(self,target,t,substep=None):
        d=self.d;self.age+=1;self.queue.append(target.copy());d.ctrl[:]=self.queue.pop(0)
        # Previous *issued* joint target, as in the training action manager. The actuator delay is internal.
        self.prev=target.copy()
        if substep is None:
            mj.mj_step(self.m,d,nstep=4)
        else:
            for i in range(4):
                mj.mj_step(self.m,d)
                # Contacts and site_xpos still describe the beginning of this substep.
                substep(self,t+i*.005)
        mj.mj_forward(self.m,d)
        R=d.xmat[1].reshape(3,3);yaw=math.atan2(R[1,0],R[0,0]);c,s=math.cos(yaw),math.sin(yaw)
        vel=d.qvel[:2];local=np.array([c*vel[0]+s*vel[1],-s*vel[0]+c*vel[1]])
        if self.gyro_last is not None:self.rollrates.append(float(np.linalg.norm(d.qvel[3:5]-self.gyro_last)/.02))
        self.gyro_last=d.qvel[3:5].copy()
        self.errors.append(float(np.square(local-self.cmd[:2]).sum()))
        if self.kind=="stop_restart" and 3.8<t<4.5:self.idle_speed.append(float(np.linalg.norm(local)))
        self.yaw_errors.append(float((d.qvel[5]-self.cmd[2])**2))
        tilt=math.degrees(math.acos(np.clip(R[2,2],-1,1)));self.max_tilt=max(self.max_tilt,tilt)
        if not np.isfinite(d.qpos).all() or tilt>55:self.fell=True
        self.end_x=float(d.qpos[0]-self.start[0]);self.maxside=max(self.maxside,abs(float(d.qpos[1]-self.start[1])))
        pts=d.site_xpos[self.footids];self.outside|=bool(np.any(np.abs(pts[:,1])>2.9))
        self.clear_ticks=self.clear_ticks+1 if min(pts[:,0])>self.end+.05 and d.qpos[0]>self.end+.25 else 0
        self.cleared|=self.clear_ticks>=20
        self.heading=max(self.heading,abs(math.degrees(math.atan2(math.sin(yaw-self.yaw0),math.cos(yaw-self.yaw0)))))
        if d.ncon:
            a,b=d.contact.geom1[:d.ncon],d.contact.geom2[:d.ncon]
            self.nonfoot+=int(np.any((self.ground[a]&self.other[b])|(self.ground[b]&self.other[a])))
            foot=~(self.ground|self.other)
            edge=((self.ground[a]&foot[b])|(self.ground[b]&foot[a])) & (abs(d.contact.frame[:d.ncon,2])<.7)
            self.foot_edge_ticks+=int(edge.any())

    def result(self):
        return dict(case=self.kind,stress=self.stress,domain=self.info,steps=self.age,falls=int(self.fell),
            obstacle=self.is_obs,clear_and_survive=bool(self.is_obs and self.cleared and not self.fell and not self.outside),
            tracking_rmse=float(np.mean(self.errors)**.5),yaw_rmse=float(np.mean(self.yaw_errors)**.5),
            angular_accel_xy=float(np.mean(self.rollrates)) if self.rollrates else 0.,max_tilt=self.max_tilt,
            nonfoot_fraction=self.nonfoot/self.age,foot_edge_fraction=self.foot_edge_ticks/self.age,
            stop_speed=float(np.mean(self.idle_speed)) if self.idle_speed else None,
            dx=self.end_x,max_lateral=self.maxside,max_heading=self.heading)


def evaluate(models, seed, repeats, duration, stress, lag_override="as_drawn"):
    output={}
    for model in models:
        p=torch.jit.load(str(model),map_location="cpu").eval(); trials=[]
        for rep in range(repeats):
            group=[Trial(k,seed+rep*100+i,stress,lag_override) for i,k in enumerate(CASES)]
            for step in range(round(duration/.02)):
                active=[g for g in group if not g.fell]
                if not active:break
                for g in active:g.observation(step*.02)
                with torch.inference_mode():
                    actions=p(torch.from_numpy(np.stack([g.hist for g in active])),torch.from_numpy(np.stack([g.mask for g in active]))).numpy()
                if not np.isfinite(actions).all():raise FloatingPointError("policy output")
                for g,a in zip(active,actions):g.step(a,step*.02)
            trials.extend(g.result() for g in group)
        output[model.stem]=trials
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("actors",nargs="+",type=Path)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--repeats",type=int,default=4)
    p.add_argument("--duration",type=float,default=7.5);p.add_argument("--stress",action="store_true")
    p.add_argument("--lag-override",choices=["as_drawn","no_motor","no_sensor","neither"],default="as_drawn")
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    results=evaluate(a.actors,a.seed,a.repeats,a.duration,a.stress,a.lag_override);a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(results,allow_nan=False))
    for name,rows in results.items():print(name,len(rows),sum(r["clear_and_survive"] for r in rows),sum(r["falls"] for r in rows),flush=True)

if __name__=="__main__":main()
