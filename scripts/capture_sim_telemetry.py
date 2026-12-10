"""Produce a short independent, noiseless SDK-order reference log for shadow replay."""
import argparse,json
from pathlib import Path
import torch
from terrain_study_native import Trial,SDK

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("actor",type=Path)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    sim=Trial("threshold",23867,False)
    actor=torch.jit.load(str(a.actor),map_location="cpu").eval()
    with a.out.open("w") as f,torch.inference_mode():
        print(json.dumps(dict(format="go2-telemetry-v1",source="native_mujoco",joint_order=SDK)),file=f)
        for i in range(300):
            sim.observation(i*.02);d=sim.d
            target=actor(torch.from_numpy(sim.hist.copy())[None],torch.from_numpy(sim.mask.copy())[None]).numpy()[0]
            print(json.dumps(dict(t_s=i*.02,quat_wxyz=d.qpos[3:7].tolist(),gyro_b_rad_s=d.qvel[3:6].tolist(),
                q_rad=d.qpos[sim.qadr].tolist(),dq_rad_s=d.qvel[sim.vadr].tolist(),
                prev_issued_target_rad=sim.prev.tolist(),command=sim.cmd.tolist(),reference_target_rad=target.tolist())),file=f)
            sim.step(target,i*.02)
            if sim.fell:break
if __name__=="__main__":main()
