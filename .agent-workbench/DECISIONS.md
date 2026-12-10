# Decisions

- Use a frozen community MoE-CTS gait as a sampling and residual-control prior; it is not an official Unitree checkpoint.
- Keep SuperMimic world-model fitting, imagined BPTT actor updates and TD(lambda) critic; do not replace the method with PPO.
- Limit training to one server GPU at a time. The scheduler waits for a card with no compute client and records PID/status.
- Treat H2/H6 as an ablation of imagination horizon. The measured latency factor is more consequential than this horizon choice.
- Treat the large model as an offline simulation artifact. Real Go2 control requires separately calibrated DDS/SDK mapping, gains, zero offsets, safety and an on-site operator.
