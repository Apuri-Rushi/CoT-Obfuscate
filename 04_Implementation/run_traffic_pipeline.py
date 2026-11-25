"""Entry point for the Milestone 1 traffic pipeline.

    .venv/Scripts/python.exe 04_Implementation/run_traffic_pipeline.py --inventory
    .venv/Scripts/python.exe 04_Implementation/run_traffic_pipeline.py \
        --config 05_Experiments/configs/traffic_config.yaml
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from traffic.preprocessing import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
