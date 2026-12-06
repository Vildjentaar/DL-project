"""Measure S5 throughput from cache file mtimes. Usage: python measure_cache_speed.py <cache_dir>"""
import sys
from pathlib import Path

files = sorted((p for p in Path(sys.argv[1]).rglob("*") if p.is_file()), key=lambda p: p.stat().st_mtime)
print("cached songs:", len(files))
if len(files) > 1:
    span = files[-1].stat().st_mtime - files[0].stat().st_mtime
    print(f"span {span:.0f}s -> {span / (len(files) - 1):.2f} s/song")
