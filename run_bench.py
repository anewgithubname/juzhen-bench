#!/usr/bin/env python3
"""Convenience launcher: python run_bench.py --device gpu|cpu"""

from juzhen_bench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
