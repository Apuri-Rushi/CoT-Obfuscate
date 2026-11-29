"""Traffic data pipeline for CoT-Obfuscate (Milestone 1).

Modules:
    dataset_loader     read-only discovery and parsing of PingPong pcaps and event timestamps
    feature_extractor  fit-free per-window features (summary vector and packet sequence)
    preprocessing      device filtering, event windows, leakage-safe splits, scaling, output
    traffic_replay     packet-level replay simulator with padding/delay/dummy primitives

No LLM, RL or obfuscation policy lives here.
"""
