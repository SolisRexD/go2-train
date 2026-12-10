"""Registers the chase / dodge tasks with mjlab's task registry on import."""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task

from go2_supermimic.env.env_cfg import go2_chase_env_cfg

for task_id, kw in (
  ("Go2-Chase-Flat", {}),
  ("Go2-Chase-Obstacles", {"obstacles": True}),
  ("Go2-Chase-Terrain", {"terrain": True}),
):
  register_mjlab_task(
    task_id=task_id,
    env_cfg=go2_chase_env_cfg(**kw),
    play_env_cfg=go2_chase_env_cfg(play=True, **kw),
    rl_cfg=RslRlOnPolicyRunnerCfg(),  # unused: training is SuperMimic (scripts/train.py)
  )

from go2_supermimic.env.traverse_pilot import TASK, threshold_pilot_cfg

register_mjlab_task(
  task_id=TASK,
  env_cfg=threshold_pilot_cfg(),
  play_env_cfg=threshold_pilot_cfg(play=True),
  rl_cfg=RslRlOnPolicyRunnerCfg(),
)

from go2_supermimic.env.sandbox import TASK as SANDBOX_TASK, sandbox_cfg

register_mjlab_task(
  task_id=SANDBOX_TASK, env_cfg=sandbox_cfg(), play_env_cfg=sandbox_cfg(play=True),
  rl_cfg=RslRlOnPolicyRunnerCfg(),
)

from go2_supermimic.env.velocity import TASK as VELOCITY_TASK, velocity_env_cfg

register_mjlab_task(
  task_id=VELOCITY_TASK, env_cfg=velocity_env_cfg(), play_env_cfg=velocity_env_cfg(play=True),
  rl_cfg=RslRlOnPolicyRunnerCfg(),
)

from go2_supermimic.env.velocity_v2 import TASK as TEMPORAL_TASK, temporal_env_cfg

register_mjlab_task(
  task_id=TEMPORAL_TASK, env_cfg=temporal_env_cfg(), play_env_cfg=temporal_env_cfg(play=True),
  rl_cfg=RslRlOnPolicyRunnerCfg(),
)
