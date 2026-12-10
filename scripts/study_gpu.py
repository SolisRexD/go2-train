"""Serialize child jobs on a single idle GPU; refuse cards with compute clients."""
import argparse, csv, fcntl, json, os, subprocess, sys, time
from pathlib import Path


def rows(*args):
    return list(csv.reader(subprocess.check_output(["nvidia-smi",*args,"--format=csv,noheader,nounits"],text=True).splitlines(),skipinitialspace=True))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gpu",type=int,required=True); p.add_argument("--log",type=Path,required=True)
    p.add_argument("command",nargs=argparse.REMAINDER); a=p.parse_args()
    if not a.command: p.error("missing child command")
    with open(f"/tmp/go2-study-gpu-{a.gpu}.lock","w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while True:
            gpu=rows(f"--id={a.gpu}","--query-gpu=uuid,memory.used,utilization.gpu")[0]
            processes=rows("--query-compute-apps=gpu_uuid,pid")
            if int(gpu[1])<900 and int(gpu[2])==0 and not any(x and x[0]==gpu[0] for x in processes): break
            print(f"GPU {a.gpu} occupied; waiting",flush=True);time.sleep(30)
        a.log.parent.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu[0],MUJOCO_GL="egl",PYTHONPATH=str(Path("go2-lab").resolve()),
                 OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONUNBUFFERED="1")
        with a.log.open("w") as log:
            child=subprocess.Popen(a.command,env=env,stdout=log,stderr=subprocess.STDOUT)
            info=dict(gpu=a.gpu,uuid=gpu[0],pid=child.pid,command=a.command,started=time.time())
            status=a.log.with_suffix(".status.json")
            status.write_text(json.dumps(info))
            code=child.wait()
            status.write_text(json.dumps(dict(info,exit_code=code,finished=time.time())))
            sys.exit(code)

if __name__=="__main__": main()
