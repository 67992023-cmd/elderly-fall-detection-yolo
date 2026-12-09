# Contributing to Elderly Fall Detection System

Contributions, bug reports, and tuning improvements are welcome!

## Local Development Setup

```bash
git clone https://github.com/67992023-cmd/elderly-fall-detection-yolo.git
cd elderly-fall-detection-yolo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Tests

```bash
pytest -v
```

## Guidelines

- Keep pose geometry helpers in `src/fall_detector/pose_math.py` pure and unit-tested.
- Keep `src/fall_detector/state_machine.py` deterministic with explicit timestamps so temporal behavior stays easy to test.
- Do not commit `.pt` model weights, `.env` files, or personal snapshots/videos from `data/`.
