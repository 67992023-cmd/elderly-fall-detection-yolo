# User & Caregiver Guide

This guide walks through setting up **CareGuard AI (Elderly Fall Detection System)** in a real home or lab environment, positioning the camera for best accuracy, tuning false-alarm filters, and reviewing incident logs.

---

## 1. Best Camera Placement Tips

Good camera positioning is the single biggest factor in accurate fall detection:

- **Mounting Height:** Place the webcam or IP camera at **1.8 to 2.5 meters (6–8 feet)** high, angled slightly downward toward the main floor area.
- **Full-Body Visibility:** Make sure the floor where falls could occur is clearly visible — avoid placing the camera directly behind tall furniture, tables, or bed frames that block the lower body.
- **Avoid Top-Down Ceiling Views:** Standard YOLO-Pose models are trained mostly on eye-level and high-corner views. A 20°–40° downward corner view works far better than a straight 90° top-down ceiling camera.
- **Lighting:** Keep rooms evenly lit. Avoid pointing the camera directly at bright sunlit windows (strong backlighting hides body keypoints). For nighttime monitoring, use an RTSP camera with built-in IR night vision.

---

## 2. Understanding Alert States

Every tracked person in the frame moves through three clear states:

| Status | Color | Meaning | Action Taken |
|---|---|---|---|
| **SAFE (`NORMAL`)** | Emerald Green | Person is upright, walking, or sitting normally. | Monitoring quietly |
| **CHECKING FALL (`POSSIBLE_FALL`)** | Amber | Person dropped into a horizontal posture. Confirmation timer is counting up (`0% → 100%`). | Visual warning only — **no alarm yet**. If the person stands back up before the timer finishes, the warning cancels automatically! |
| **FALL DETECTED (`FALL_CONFIRMED`)** | Crimson Red | Person remained horizontal past the Confirmation Delay (default `1.5s`). | Plays **PC Audio Alarm**, flashes red dashboard banner, saves **JPEG snapshot**, and logs event to **CSV/JSONL**. |

---

## 3. Recommended Settings by Room Type

Adjust these live inside **Web Dashboard → Settings**:

| Room Scenario | Torso Angle | Aspect Ratio | Confirmation Delay | Notes |
|---|---|---|---|---|
| **Hallway / Kitchen (Standing Areas)** | `50°` | `1.10` | `1.25s` | Faster alerting since people rarely lie down here. |
| **Living Room (Sofa / Recliner)** | `58°` | `1.20` | `2.50s` | Reduces false alarms when someone leans back on a couch. |
| **Bedroom (Near Bed)** | `65°` | `1.30` | `3.00s` | Helps avoid false triggers while getting into bed; aim camera at the floor area beside the bed. |
| **Testing / Demo** | `52°` | `1.15` | `1.50s` | Balanced default setting. |

---

## 4. Viewing the Dashboard on a Phone or Tablet (Local Wi-Fi)

Because the web server binds to `0.0.0.0:8000` by default, any family member connected to the **same home Wi-Fi** can view the live status and hear browser audio chimes:

1. Start the server on your monitoring PC:
   ```bash
   python run.py web
   ```
2. Find your PC's local IP address:
   - **macOS:** `ipconfig getifaddr en0`
   - **Windows:** `ipconfig` (look for `IPv4 Address`, e.g., `192.168.1.24`)
   - **Linux:** `hostname -I`
3. On your phone or tablet browser, visit:
   ```text
   http://192.168.1.24:8000
   ```
4. Tap **Test Alarm** once on your phone so the mobile browser unlocks Web Audio alert chimes.

---

## 5. Exporting Incident Reports & Snapshots

All confirmed fall incidents are stored locally in the `data/` folder:

- **Snapshots:** `data/snapshots/fall_YYYYMMDD_HHMMSS_<id>.jpg`
- **Spreadsheet Log:** `data/logs/events.csv` (also downloadable with one click via **Incidents → Export CSV** in the dashboard)
- **Structured JSON Log:** `data/logs/events.jsonl`

Each log entry includes:
- Exact local timestamp (`ISO-8601`)
- Video source (`webcam:0`, `rtsp:...`, or uploaded filename)
- Person track ID
- Torso angle (degrees), bounding-box aspect ratio (`W/H`), composite fall score (`0.0–1.0`)
- Duration spent down and detection reasons (e.g., `torso_angle=82deg; wide_bbox=1.85; rapid_drop=0.92/s`)
- Snapshot filename
