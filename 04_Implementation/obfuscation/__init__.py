"""Non-learned traffic obfuscation mechanisms (decisions D26-D32).

Modules:
    padding    per-packet padding requests: uniform 0..P bytes or pad-to-multiple of B bytes
    jitter     per-packet non-negative delay requests ~ U[0, J]
    dummy      time-driven Poisson dummy schedule; dummy sizes from a training-only distribution
    transform  whole-trace transformation through traffic.traffic_replay.TrafficReplay
    seeding    deterministic per-(seed, capture, mechanism) random generators

Each mechanism only produces *requests*; TrafficReplay applies them (padding cap, FIFO queueing,
serialisation, latency bound). Nothing here is learned or reads test data. No RL / LLM code.
"""
