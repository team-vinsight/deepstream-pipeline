# main.py

from __future__ import annotations
import argparse
from pathlib import Path
from pipeline.app import DeepStreamApp
from config import (
    DEFAULT_CONFIG,
    DEFAULT_DEVICE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple DeepStream application")
    parser.add_argument("--device",default=DEFAULT_DEVICE,help="Camera device path")
    parser.add_argument("--config",default=DEFAULT_CONFIG,help="nvinfer config file path")
    parser.add_argument("--headless",action="store_true",help="Run in headless mode")
    return parser.parse_args()


def main() -> None:
    """
    Entry point for the DeepStream application.
    """
    args = parse_args()
    app = DeepStreamApp(device_path=args.device,config_path=Path(args.config),headless=args.headless,)
    app.run()


if __name__ == "__main__":
    main()