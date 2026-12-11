"""Resume a single-GPU two-stage campaign; no simultaneous training jobs.

Pass --initial-queue for the first pair if already launched externally.
"""
import argparse, json, os, subprocess, sys, time, hashlib
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"outputs/study"
OUT=BASE/"checkpoints"
PRIOR=ROOT/"outputs/external-policies/moe-cts/policy.pt"
PY=str(ROOT/"runtime/.venv/bin/python")
CPU=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONPATH=str(ROOT/"go2-lab"),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")

def dump(path,obj):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

def run(argv):
    print(">",*argv,flush=True);subprocess.run([str(x) for x in argv],check=True,cwd=ROOT,env=CPU)

def trained(stage,h,s,n):
    paths=sorted(OUT.glob(f"*_{stage}-h{h}-s{s}/model_{n}.pt"))
    if len(paths)>1:raise RuntimeError(f"ambiguous checkpoints {paths}")
    return paths[0] if paths else None

def train(gpu,stage,h,s,n,extra=(),external=False):
    log=BASE/(f"h{h}.log" if external else f"{stage}-{h}-{s}.log")
    status=log.with_suffix(".status.json")
    if external:
        while not status.exists() or "exit_code" not in json.loads(status.read_text()): time.sleep(8)
        if json.loads(status.read_text())["exit_code"]:raise RuntimeError(f"training failed, see {log}")
    elif not trained(stage,h,s,n):
        run([sys.executable,"scripts/study_gpu.py","--gpu",gpu,"--log",log,PY,"-u",
             "scripts/terrain_study_train.py","--stage",stage,"--horizon",h,"--seed",s,
             "--iterations",n,"--out",OUT,*extra])
    ck=trained(stage,h,s,n)
    if not ck:raise RuntimeError(f"missing {stage} {h} {s} {n}")
    return ck

def export(name,ck):
    ts=BASE/(name+".ts")
    if not ts.with_suffix(".json").exists():
        run([PY,"scripts/terrain_study_export.py",ck,"--prior",PRIOR,"--out",ts])
    return ts

def assess(name,ck,split):
    ts=export(name,ck);cases=[]
    for stress in [False,True]:
        path=BASE/f"{split}-{name}-{'stress' if stress else 'ordinary'}.json"
        if not path.exists():
            run([PY,"scripts/terrain_study_native.py",ts,"--seed",41701 if split=="selection" else 84971,
                "--repeats",4 if split=="selection" else 8,"--out",path,*(["--stress"] if stress else [])])
        cases+=json.loads(path.read_text())[name]
    return cases

def gate(name,split):
    """Apply separated readiness gates without turning a blocked result into a crash."""
    ordinary=BASE/f"{split}-{name}-ordinary.json"
    stress=BASE/f"{split}-{name}-stress.json"
    out=BASE/f"{split}-{name}-gates.json"
    proc=subprocess.run([sys.executable,"scripts/terrain_study_gate.py",
                         "--ordinary",ordinary,"--stress",stress,"--out",out],
                        cwd=ROOT,env=CPU,text=True,capture_output=True)
    if proc.returncode not in (0,2):
        print(proc.stdout,flush=True);print(proc.stderr,flush=True)
        raise RuntimeError(f"gate failed unexpectedly for {name}: {proc.returncode}")
    return json.loads(out.read_text())

def metrics(rows):
    obstacles=[r for r in rows if r["obstacle"]]
    return dict(trials=len(rows),falls=sum(r["falls"] for r in rows),obstacles=len(obstacles),
        cleared=sum(r["clear_and_survive"] for r in obstacles),nonfoot=mean(r["nonfoot_fraction"] for r in rows),
        edge=mean(r["foot_edge_fraction"] for r in obstacles),tracking=mean(r["tracking_rmse"] for r in rows),
        yaw=mean(r["yaw_rmse"] for r in rows),vibration=mean(r["angular_accel_xy"] for r in rows),
        run_lateral=mean(r["max_lateral"] for r in rows if r["case"]=="run"))

def key(m):
    # Set before evaluations. Falls and complete crossings dominate all smoother metrics.
    return (m["falls"]/m["trials"],-m["cleared"]/m["obstacles"],m["nonfoot"],m["tracking"],m["vibration"])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--initial-queue",action="store_true");a=p.parse_args()
    BASE.mkdir(exist_ok=True,parents=True);os.chdir(ROOT)
    summary={"phase":"ablation","gpu_cap":1,"selection":{},"large":[]};dump(BASE/"campaign.json",summary)
    by_h={2:[],6:[]};cks={}
    for s in (734,915):
        for h in (2,6):
            ck=train(a.gpu,"small",h,s,320,external=a.initial_queue and s==734)
            name=f"h{h}s{s}";cks[name]=ck
            if not by_h[2] and h==2:
                cks["base"]=ck.parent/"model_0.pt";summary["selection"]["base"]=metrics(assess("base",cks["base"],"selection"))
            rows=assess(name,ck,"selection");by_h[h]+=rows;summary["selection"][name]=metrics(rows)
            dump(BASE/"campaign.json",summary)
    h=min(by_h,key=lambda x:(key(metrics(by_h[x])),x));start=f"h{h}s734";ck=cks[start]
    summary.update(selected_horizon=h,phase="large",transfer=start);dump(BASE/"campaign.json",summary)
    names=[start,"base"]
    for i,(s,ts,d) in enumerate(((960,107,.35),(961,211,.55),(962,307,.75)),1):
        ck=train(a.gpu,"large",h,s,768,["--transfer",ck,"--terrain-seed",ts,"--difficulty",d])
        name=f"large{i}";names.append(name);cks[name]=ck
        summary["large"].append({"stage":i,"checkpoint":str(ck),**json.loads((ck.parent/"completed.json").read_text())})
        summary["selection"][name]=metrics(assess(name,ck,"selection"));dump(BASE/"campaign.json",summary)
    large_best=min(names[2:],key=lambda n:key(summary["selection"][n]))
    selected=min(names,key=lambda n:key(summary["selection"][n]))
    summary.update(phase="independent_test",best_large=large_best,selected=selected);dump(BASE/"campaign.json",summary)
    summary["test"]={}
    summary["gates"]={}
    for name in dict.fromkeys(["base",large_best,selected]):
        summary["test"][name]=metrics(assess(name,cks[name],"test"));dump(BASE/"campaign.json",summary)
        summary["gates"][name]=gate(name,"test");dump(BASE/"campaign.json",summary)
    summary["phase"]="complete";summary["hardware_tested"]=False
    dump(BASE/"campaign.json",summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":main()
