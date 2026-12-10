"""Replay timestamped Go2 telemetry offline, producing absolute motor targets only in a file."""
import argparse, hashlib, json, time
from collections import deque
from pathlib import Path
import numpy as np
import torch

ORDER=[f"{leg}_{j}_joint" for leg in ("FR","FL","RR","RL") for j in ("hip","thigh","calf")]
FIELDS=(("gyro_b_rad_s",3),("q_rad",12),("dq_rad_s",12),("prev_issued_target_rad",12),("command",3))

def frame(row):
    q=np.asarray(row["quat_wxyz"],float)
    if q.shape!=(4,) or not .97<np.linalg.norm(q)<1.03:raise ValueError("invalid body-to-world quaternion")
    w,x,y,z=q/np.linalg.norm(q);g=[2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1]
    terms=[]
    for key,n in FIELDS:
        v=np.asarray(row[key],np.float32)
        if v.shape!=(n,) or not np.isfinite(v).all():raise ValueError(key)
        terms.append(v)
    return np.asarray(np.r_[terms[0],g,*terms[1:]],np.float32)

def replay(actor,log,out):
    contract=json.loads(actor.with_suffix(".json").read_text())
    if hashlib.sha256(actor.read_bytes()).hexdigest()!=contract["sha256"] or contract["joint_order"]!=ORDER:
        raise ValueError("actor contract mismatch")
    p=torch.jit.load(str(actor),map_location="cpu").eval()
    hist=deque(maxlen=11);prev=None;timings=[];errors=[];gaps=0;rows=[]
    with log.open(encoding="utf-8") as fh, torch.inference_mode():
        meta=json.loads(next(fh))
        if meta.get("joint_order")!=ORDER or meta.get("format")!="go2-telemetry-v1":
            raise ValueError("telemetry header/order mismatch")
        for line in fh:
            r=json.loads(line); t=float(r["t_s"])
            if not np.isfinite(t) or prev is not None and t<=prev:raise ValueError("timestamp order")
            if prev is not None:
                dt=t-prev
                if dt<.014:raise ValueError("resample synchronized telemetry to 50 Hz first")
                if dt>.026 or r.get("reset",False):hist.clear();gaps+=1
            prev=t;hist.append(frame(r))
            m=np.zeros((1,11),np.float32);m[:,-len(hist):]=1
            f=np.zeros((1,11,45),np.float32);f[:,-len(hist):]=np.stack(hist)
            start=time.perf_counter_ns();v=p(torch.from_numpy(f),torch.from_numpy(m)).numpy()[0]
            timings.append((time.perf_counter_ns()-start)/1e6)
            if not np.isfinite(v).all(): raise FloatingPointError("nonfinite target")
            rows.append(dict(t_s=t,target_rad=v.tolist()))
            if "reference_target_rad" in r:errors.append(float(np.max(np.abs(v-np.array(r["reference_target_rad"])))))
    if not rows:raise ValueError("no telemetry rows")
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
    return dict(source=meta.get("source"),frames=len(rows),history_resets_after_gap=gaps,hardware_motion=False,
                reference_frames=len(errors),target_max_abs_rad=max(errors) if errors else None,
                cpu_p95_ms=float(np.percentile(timings[10:] or timings,95)))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("actor",type=Path);p.add_argument("telemetry",type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    r=replay(a.actor,a.telemetry,a.out);print(json.dumps(r))
    a.out.with_suffix(".metrics.json").write_text(json.dumps(r,indent=2))
    if r["reference_frames"] and r["target_max_abs_rad"]>2e-5:raise ValueError("reference mismatch")
if __name__=="__main__": main()
