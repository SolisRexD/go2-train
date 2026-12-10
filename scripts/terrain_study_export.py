"""Export a CPU actor that accepts physical units in Go2 SDK motor order."""
import argparse, hashlib, json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from go2_supermimic.supermimic.driver import JOINTS
from go2_supermimic.supermimic.residual import BlindResidual
from go2_supermimic.supermimic.temporal import pack_observation

SDK = [f"{leg}_{j}_joint" for leg in ("FR","FL","RR","RL") for j in ("hip","thigh","calf")]


class SDKActor(nn.Module):
    def __init__(self, actor, names):
        super().__init__()
        self.actor=actor
        self.register_buffer("sim_from_sdk",torch.tensor([SDK.index(n) for n in names]))
        self.register_buffer("sdk_from_teacher",torch.tensor([JOINTS.index(n) for n in SDK]))

    def forward(self,x,valid):
        q0=self.actor.q0[self.actor.inv]
        scale=self.actor.scale[self.actor.inv]
        f=torch.cat([x[:,:,:6],x[:,:,6:18].index_select(2,self.sim_from_sdk)-q0,
                     x[:,:,18:30].index_select(2,self.sim_from_sdk),
                     (x[:,:,30:42].index_select(2,self.sim_from_sdk)-q0)/scale,x[:,:,42:]],-1)
        return self.actor.targets(f,valid).index_select(1,self.sdk_from_teacher)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    if ck["architecture"]!="velocity-blind-moe-residual-v1": raise ValueError(ck["architecture"])
    sd=ck["actor"];inv=sd["inv"]; names=[JOINTS[i] for i in inv.tolist()]
    c=SimpleNamespace(default_q=sd["q0"][inv][None],action_scale=sd["scale"][inv][None],
                      soft_limits=torch.stack([sd["lo"],sd["hi"]],-1)[inv][None])
    actor=BlindResidual(a.prior,names,c,ck["cfg"]["residual_limit_rad"]).eval()
    actor.load_state_dict(sd);wrap=SDKActor(actor,names).eval()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(615)
    x=torch.randn(4,11,45);valid=torch.ones(4,11);valid[1,:10]=0;valid[2,:4]=0
    # Independent packing from the simulator's action contract, including partial histories.
    f=torch.randn(4,51,45);m=torch.cat([torch.zeros(4,40),valid],1)
    sidx=[names.index(n) for n in SDK]; q0=c.default_q;scale=c.action_scale
    x=torch.cat([f[:,-11:,:6],(f[:,-11:,6:18]+q0)[:,:,sidx],f[:,-11:,18:30][:,:,sidx],
                 (f[:,-11:,30:42]*scale+q0)[:,:,sidx],f[:,-11:,42:]],-1)
    with torch.no_grad():
        ref=(q0+scale*actor(pack_observation(f,m,torch.rand(4,4,21,15))))[:,sidx]
        traced=torch.jit.trace(wrap,(x[:1],valid[:1]),check_trace=False)
        traced.save(str(a.out))
        value=torch.jit.load(str(a.out))(x,valid)
        err=float((value-ref).abs().max())
    if not err<2e-5: raise ValueError(f"SDK/simulator target mismatch: {err}")
    record=dict(sha256=hashlib.sha256(a.out.read_bytes()).hexdigest(),source_checkpoint=str(a.checkpoint),
                prior_sha256=hashlib.sha256(a.prior.read_bytes()).hexdigest(),iteration=ck["iteration"],
                control_dt=.02,history=11,valid_mask="0/1 oldest first",joint_order=SDK,
                layout=["gyro_body_rad_s:3","projected_gravity_body_unit:3","q_rad:12","dq_rad_s:12",
                        "previous_applied_q_target_rad:12","vx_m_s,vy_m_s,wz_rad_s:3"],
                output="absolute joint target rad in SDK order",target_parity_max_rad=err,hardware_ready=False)
    a.out.with_suffix(".json").write_text(json.dumps(record,indent=2)); print(json.dumps(record),flush=True)

if __name__=="__main__":main()
