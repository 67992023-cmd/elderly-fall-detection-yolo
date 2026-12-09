#!/usr/bin/env python3
"""Convenient entry point: `python run.py web` or `python run.py monitor`."""

from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
