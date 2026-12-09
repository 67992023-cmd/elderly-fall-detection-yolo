"""Command-line interface for running the Web Dashboard, Desktop OpenCV Monitor, Video Analyzer, or Diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Optional

import cv2

from src.fall_detector.config import DetectorConfig
from src.fall_detector.engine import FallDetectionEngine


def _cmd_web(args: argparse.Namespace) -> int:
    import os
    import platform
    import uvicorn

    # On macOS, OpenCV's AVFoundation backend must request camera authorization on the
    # main thread; once checked, skip auth inside background camera worker threads.
    if platform.system().lower() == "darwin":
        try:
            probe = cv2.VideoCapture(0)
            probe.release()
        except Exception:
            pass
        os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")

    from src.web.app import create_app

    cfg = DetectorConfig(
        model_name=args.model,
        device=args.device,
        confirm_seconds=args.confirm_seconds,
        audio_alarm_enabled=not args.no_alarm,
    )
    app = create_app(cfg)
    url = f"http://127.0.0.1:{args.port}"
    print(f"\n  Elderly Fall Detection Dashboard starting at {url}")
    print(f"  Model: {cfg.model_name} | Device: {cfg.resolve_device().upper()}")
    print("  Press Ctrl+C to stop.\n")

    if args.open:
        webbrowser.open(url)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_monitor(args: argparse.Namespace) -> int:
    cfg = DetectorConfig(
        model_name=args.model,
        device=args.device,
        confidence=args.confidence,
        torso_angle_threshold=args.torso_angle,
        confirm_seconds=args.confirm_seconds,
        cooldown_seconds=args.cooldown,
        audio_alarm_enabled=not args.no_alarm,
        save_snapshots=not args.no_snapshots,
    )
    engine = FallDetectionEngine(cfg)
    print(f"[INFO] Loading {cfg.model_name} on {engine.device.upper()}...")
    engine.ensure_model_loaded()

    source_raw = str(args.source).strip()
    source: object = int(source_raw) if source_raw.isdigit() else source_raw
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {source_raw}", file=sys.stderr)
        return 1

    writer: Optional[cv2.VideoWriter] = None
    if args.save_output:
        out_path = Path(args.save_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        print(f"[INFO] Saving annotated video to {out_path}")

    print(f"[INFO] Monitoring '{source_raw}'. Press 'q' in the video window or Ctrl+C to exit.")
    window_name = "Elderly Fall Detection (YOLO-Pose)"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[INFO] End of video stream.")
                break

            result = engine.process_frame(
                frame,
                source_label=f"cli:{source_raw}",
                use_tracker=True,
                trigger_alerts=True,
            )

            for ev in result.new_events:
                print(
                    f"[ALERT] {ev.timestamp} | Person #{ev.track_id} FALL DETECTED "
                    f"(angle={ev.torso_angle_deg}deg, ratio={ev.aspect_ratio}, snapshot={ev.snapshot_filename})"
                )

            if writer is not None:
                writer.write(result.annotated_frame)

            if not args.no_display:
                cv2.imshow(window_name, result.annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        print("\n[INFO] Monitoring stopped by user.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    input_path = Path(args.video)
    if not input_path.exists():
        print(f"[ERROR] File not found: {input_path}", file=sys.stderr)
        return 1

    output_path = (
        Path(args.output)
        if args.output
        else Path("data/outputs") / f"analyzed_{input_path.stem}.mp4"
    )
    cfg = DetectorConfig(
        model_name=args.model,
        device=args.device,
        confirm_seconds=args.confirm_seconds,
        audio_alarm_enabled=False,
    )
    engine = FallDetectionEngine(cfg)
    print(f"[INFO] Analyzing '{input_path}' with {cfg.model_name} on {engine.device.upper()}...")
    summary = engine.analyze_video_file(input_path, output_path)
    print(json.dumps(summary, indent=2))
    print(f"[DONE] Saved annotated video to {output_path}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    import platform
    import torch

    cfg = DetectorConfig(model_name=args.model, device=args.device)
    engine = FallDetectionEngine(cfg)

    print("=== Elderly Fall Detection System Check ===")
    print(f"OS / Arch        : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python           : {sys.version.split()[0]}")
    print(f"OpenCV           : {cv2.__version__}")
    print(f"PyTorch          : {torch.__version__}")
    print(f"CUDA available   : {torch.cuda.is_available()}")
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    print(f"Apple MPS        : {mps_ok}")
    print(f"Selected Device  : {engine.device.upper()}")
    print(f"Alarm WAV ready  : {engine.alarm.wav_path.exists()} ({engine.alarm.wav_path})")

    if not args.skip_model:
        print(f"Loading model    : {cfg.model_name} (downloads automatically if needed)...")
        engine.ensure_model_loaded()
        print("Model status     : OK")

    print("System check passed!")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fall-detect",
        description="Real-time Elderly Fall Detection System using YOLO-Pose.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # web
    p_web = sub.add_parser("web", help="Launch the interactive Web Dashboard.")
    p_web.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_web.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    p_web.add_argument("--model", default="yolo11n-pose.pt", help="YOLO-Pose weights file")
    p_web.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p_web.add_argument("--confirm-seconds", type=float, default=1.5)
    p_web.add_argument("--no-alarm", action="store_true", help="Disable local PC audio alarm")
    p_web.add_argument("--open", action="store_true", help="Open dashboard in default browser")
    p_web.set_defaults(func=_cmd_web)

    # monitor
    p_mon = sub.add_parser("monitor", help="Run desktop OpenCV monitor (webcam, RTSP, or video).")
    p_mon.add_argument("--source", default="0", help="Webcam index (0), RTSP URL, or video path")
    p_mon.add_argument("--model", default="yolo11n-pose.pt", help="YOLO-Pose weights file")
    p_mon.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p_mon.add_argument("--confidence", type=float, default=0.35)
    p_mon.add_argument("--torso-angle", type=float, default=52.0)
    p_mon.add_argument("--confirm-seconds", type=float, default=1.5)
    p_mon.add_argument("--cooldown", type=float, default=10.0)
    p_mon.add_argument("--save-output", default=None, help="Optional path to save annotated MP4")
    p_mon.add_argument("--no-display", action="store_true", help="Run headless without GUI window")
    p_mon.add_argument("--no-alarm", action="store_true", help="Disable local PC audio alarm")
    p_mon.add_argument("--no-snapshots", action="store_true", help="Disable snapshot saving")
    p_mon.set_defaults(func=_cmd_monitor)

    # analyze
    p_ana = sub.add_parser("analyze", help="Analyze a recorded video file and export annotated MP4.")
    p_ana.add_argument("video", help="Path to input video file")
    p_ana.add_argument("--output", default=None, help="Path to output annotated MP4")
    p_ana.add_argument("--model", default="yolo11n-pose.pt")
    p_ana.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p_ana.add_argument("--confirm-seconds", type=float, default=1.5)
    p_ana.set_defaults(func=_cmd_analyze)

    # check
    p_chk = sub.add_parser("check", help="Verify environment, PyTorch device, and YOLO-Pose model.")
    p_chk.add_argument("--model", default="yolo11n-pose.pt")
    p_chk.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p_chk.add_argument("--skip-model", action="store_true", help="Skip downloading/loading YOLO weights")
    p_chk.set_defaults(func=_cmd_check)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
