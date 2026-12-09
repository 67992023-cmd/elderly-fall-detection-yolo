"""Integration tests for FastAPI Web Dashboard endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.fall_detector.config import DetectorConfig
from src.web.app import create_app


def test_api_health_config_and_events(tmp_path: Path):
    cfg = DetectorConfig(data_dir=str(tmp_path), audio_alarm_enabled=False)
    app = create_app(cfg)

    with TestClient(app) as client:
        # Index page loads
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "CareGuard AI" in r_idx.text

        # Health endpoint
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # Config read & live update
        r_cfg = client.post(
            "/api/config",
            json={"torso_angle_threshold": 60.0, "confirm_seconds": 2.0},
        )
        assert r_cfg.status_code == 200
        assert r_cfg.json()["torso_angle_threshold"] == 60.0
        assert r_cfg.json()["confirm_seconds"] == 2.0

        # Reset defaults
        r_reset = client.post("/api/config/reset")
        assert r_reset.status_code == 200
        assert r_reset.json()["torso_angle_threshold"] == 52.0

        # Start & stop demo stream cleanly
        r_start = client.post(
            "/api/stream/start",
            json={"source": "demo", "source_type": "demo"},
        )
        assert r_start.status_code == 200
        assert r_start.json()["running"] is True

        r_stop = client.post("/api/stream/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["running"] is False

        # Events endpoint
        r_ev = client.get("/api/events")
        assert r_ev.status_code == 200
        assert "events" in r_ev.json()
