# Decisions

- Use a frozen community MoE-CTS gait as a sampling and residual-control prior; it is not an official Unitree checkpoint.
- Keep SuperMimic world-model fitting, imagined BPTT actor updates and TD(lambda) critic; do not replace the method with PPO.
- Limit training to one server GPU at a time. The scheduler waits for a card with no compute client and records PID/status.
- Treat H2/H6 as an ablation of imagination horizon. The measured latency factor is more consequential than this horizon choice.
- Treat the large model as an offline simulation artifact. Real Go2 control requires separately calibrated DDS/SDK mapping, gains, zero offsets, safety and an on-site operator.
- Do not begin sim2real from an aggregate score. Ordinary, training-closed-loop, held-out and timing/dynamics stress domains are separate gates; any failed earlier gate blocks the next one.
- The ideal gate requires zero falls, 100% completion for every obstacle class, velocity RMSE <= 0.15 and stop speed <= 0.10 m/s. The stress gate requires zero falls and >= 95% obstacle completion.
- 2026-12-13: Retain SuperMimic H6 as a control, add a distinct full-flight physics search (not PPO or imagined policy updates) because short-horizon residual learning underperformed the frozen prior on tall stairs. Select the first fit plus speed and descent taper. Mixed continuation made high steps worse.
- Validate fixed actual stair dimensions separately: max difficulty did not guarantee exposure to tall risers. Require four feet and trunk past the actual exit for 0.4 s, no reset or lane exit. Disable the built-in actuator delay as well as the study override in ideal-mode tests.

- 2026-12-13: Keep the blind actor as control; train a separate 32-coefficient profile residual using first-approach sphere clearance. The approach plane is 26 mm before the lip (22 mm radius + 4 mm). Measure lateral contacts separately. Front-only correction lost rear clearance and completion. Add bounded relative heading hold on straight approach after 4/384 exits in the stabilized selection run, release for steering/stop. No physical sensor equivalence assumed.
- 2026-12-13: Learn lookahead from prior execution receipts only. Sample the online pending queue from issued packets, not future delivered actions. Freeze the base and preview policy. Favor the wide forecaster with learned timing and unit gain on independent native stairs; keep the 9-parameter strength head for ablation. Do not attribute changes across the full stack to timing alone. No confirmed execution acknowledgement or real geometry signal yet.
