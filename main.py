#!/usr/bin/env -S uv run
"""
Run all configs in configs/ against input image, save to sweep_dir (sweep by default).
"""

import sys

if len(sys.argv) < 2:
    print("Usage: ./main.py in_file.png [sweep_dir]")
    exit(1)

import glob
import importlib.util
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import Img

input_path = sys.argv[1]
output_dir = sys.argv[2] if len(sys.argv) > 2 else "sweep"
os.makedirs(output_dir, exist_ok=True)

base = Img(input_path)

config_files = sorted(
    glob.glob(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "*.py")
    )
)

for cf in config_files:
    name = os.path.splitext(os.path.basename(cf))[0]
    if name.startswith("_"):
        continue
    spec = importlib.util.spec_from_file_location(name, cf)
    if spec is None or spec.loader is None:
        print(f"  Skipping {name} (cannot load module)")
        continue
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pipeline = getattr(mod, "pipeline", None)
    if not callable(
        pipeline
    ):  # idk why you would have such a config, but handling all cases is important :)
        print(f"  Skipping {name} (no pipeline())")
        continue
    print(f"\n--- {name} ---")
    result = pipeline(base)
    out_path = os.path.join(output_dir, f"{name}.png")
    result.save(out_path)
    print(f"  -> {out_path}")

print(f"\nAll done -> {output_dir}/")
