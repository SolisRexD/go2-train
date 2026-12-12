# sim2real readiness gates

The controller is not considered transferable because it behaves acceptably in one aggregate score. Evaluation is separated into four domains:

1. **Training closed loop:** the exact MuJoCo Warp task used for learning, with fixed seeds, no observation noise, no timing delay, and the same blind actor input contract.
2. **Held out ordinary:** an independent native MuJoCo check with nominal dynamics. This catches obvious overfitting and geometry failures, but does not replace the first domain.
3. **Timing and dynamics stress:** sensor delay, action delay, encoder bias, mass/center of mass/gain/friction variation, and contact differences.
4. **Hardware shadow:** read only telemetry replay with no DDS or motor command publication.

The first domain is a hard prerequisite. Its gate is:

- zero falls;
- 100% complete traversal in every obstacle class: threshold, ledge up/down, stairs up/down, gap, and depression;
- velocity tracking RMSE at most 0.15 m/s;
- stop speed at most 0.10 m/s.

The stress gate is zero falls and at least 95% complete obstacle traversals. If either gate is blocked, do not add another training scale or connect the robot.

Run the primary training closed-loop check on the server with the checkpoint and
the same frozen MoE-CTS prior used for training:

```bash
runtime/.venv/bin/python scripts/terrain_study_trainenv_gate.py \
  /root/supermimic/v5-20261210/outputs/study/checkpoints/.../model_768.pt \
  --prior outputs/external-policies/moe-cts/policy.pt \
  --device cuda:0 --out outputs/trainenv-gate/large2-ideal.json
```

This check uses the training task itself, fixed commands, fixed terrain seeds,
no observation noise, no deliberate actuator lag, and no parameter randomisation.
It is the first result to inspect after retraining. The native evaluator remains
useful as an independent check, but it cannot replace this result.

The [December 13 stair experiment](experiments/stairs-20261213/README.md) adds the paired Warp and CPU tests. Its overall gate remains blocked. The original December 11 separated native result is intentionally blocked: large2 has 0/96 falls and 54/56 ordinary obstacle traversals, but the gap class is only 6/8; the stress domain has 43/96 falls and 11/56 traversals. The machine-readable result is [terrain-study-gates-20261211.json](experiments/terrain-study-gates-20261211.json).

To apply the gate to a new native run:

```bash
python scripts/terrain_study_gate.py \
  --ordinary outputs/terrain-study/test-large2-ordinary.json \
  --stress outputs/terrain-study/test-large2-stress.json \
  --out docs/experiments/terrain-study-gates-latest.json
```

Exit code `2` means one or more native checks failed. Passing native checks alone never authorizes deployment. It never opens a robot connection.
