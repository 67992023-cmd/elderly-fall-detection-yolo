(() => {
  const state = {
    running: false,
    sourceType: "webcam",
    lastEventCount: 0,
    bannerDismissedForState: false,
    browserChimeEnabled: true,
    lastChimeAt: 0,
  };

  // DOM References
  const statusPill = document.getElementById("statusPill");
  const statusText = document.getElementById("statusText");
  const deviceBadge = document.getElementById("deviceBadge");
  const modelNameLabel = document.getElementById("modelNameLabel");
  const alertBanner = document.getElementById("alertBanner");
  const alertBannerDetail = document.getElementById("alertBannerDetail");
  const dismissBannerBtn = document.getElementById("dismissBannerBtn");

  const liveFeed = document.getElementById("liveFeed");
  const standbyOverlay = document.getElementById("standbyOverlay");
  const streamError = document.getElementById("streamError");
  const cameraSelect = document.getElementById("cameraSelect");
  const sourceInput = document.getElementById("sourceInput");
  const startStopBtn = document.getElementById("startStopBtn");
  const quickWebcamBtn = document.getElementById("quickWebcamBtn");
  const quickDemoBtn = document.getElementById("quickDemoBtn");
  const testAlarmBtn = document.getElementById("testAlarmBtn");

  const metricFps = document.getElementById("metricFps");
  const metricLatency = document.getElementById("metricLatency");
  const metricPersons = document.getElementById("metricPersons");
  const metricAngle = document.getElementById("metricAngle");
  const personList = document.getElementById("personList");

  const eventsList = document.getElementById("eventsList");
  const eventCountBadge = document.getElementById("eventCountBadge");
  const clearEventsBtn = document.getElementById("clearEventsBtn");

  const settingsForm = document.getElementById("settingsForm");
  const resetSettingsBtn = document.getElementById("resetSettingsBtn");
  const settingsSavedMsg = document.getElementById("settingsSavedMsg");

  const videoFileInput = document.getElementById("videoFileInput");
  const analyzeVideoBtn = document.getElementById("analyzeVideoBtn");
  const uploadStatus = document.getElementById("uploadStatus");
  const uploadResult = document.getElementById("uploadResult");

  const snapshotModal = document.getElementById("snapshotModal");
  const modalImage = document.getElementById("modalImage");
  const modalTitle = document.getElementById("modalTitle");
  const modalCaption = document.getElementById("modalCaption");
  const closeModalBtn = document.getElementById("closeModalBtn");
  const modalBackdrop = document.getElementById("modalBackdrop");

  // Subtle Web Audio API fallback chime for remote browser viewers
  function playBrowserChime() {
    if (!state.browserChimeEnabled) return;
    const nowMs = Date.now();
    if (nowMs - state.lastChimeAt < 4000) return;
    state.lastChimeAt = nowMs;
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      const notes = [880, 1174.66, 880];
      notes.forEach((freq, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.value = freq;
        gain.gain.setValueAtTime(0.08, ctx.currentTime + idx * 0.18);
        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + idx * 0.18 + 0.15);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(ctx.currentTime + idx * 0.18);
        osc.stop(ctx.currentTime + idx * 0.18 + 0.16);
      });
    } catch (_e) {
      // Autoplay policies may block until user interacts
    }
  }

  // Load detected PC cameras for the Webcam dropdown
  async function loadCameras() {
    try {
      const res = await fetch("/api/cameras");
      if (!res.ok) return;
      const data = await res.json();
      const cams = data.cameras || [];
      if (!cams.length) return;
      cameraSelect.innerHTML = cams
        .map((c) => `<option value="${c.index}">${c.label}</option>`)
        .join("");
      // Prefer MacBook Built-in / FaceTime camera automatically when present
      const macCam = cams.find(
        (c) =>
          c.label.toLowerCase().includes("macbook") ||
          c.label.toLowerCase().includes("facetime")
      );
      if (macCam) {
        cameraSelect.value = macCam.index;
      }
      sourceInput.value = cameraSelect.value;
    } catch (_err) {
      // Fallback keeps Camera 0
    }
  }

  // Switch camera live if user changes dropdown while running
  cameraSelect.addEventListener("change", () => {
    sourceInput.value = cameraSelect.value;
    if (state.running && state.sourceType === "webcam") {
      startStream("webcam", cameraSelect.value);
    }
  });

  // Source Type Segmented Buttons
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.sourceType = btn.dataset.sourceType;
      if (state.sourceType === "webcam") {
        cameraSelect.classList.remove("hidden");
        sourceInput.classList.add("hidden");
        sourceInput.disabled = false;
        sourceInput.value = cameraSelect.value || "0";
      } else if (state.sourceType === "rtsp") {
        cameraSelect.classList.add("hidden");
        sourceInput.classList.remove("hidden");
        sourceInput.disabled = false;
        sourceInput.value = "";
        sourceInput.placeholder = "rtsp://user:pass@192.168.1.50:554/stream1";
      } else {
        cameraSelect.classList.add("hidden");
        sourceInput.classList.remove("hidden");
        sourceInput.disabled = true;
        sourceInput.value = "Built-in Pose Fall Simulation";
      }
    });
  });

  // Sidebar Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  async function startStream(sourceType, sourceVal) {
    streamError.classList.add("hidden");
    const res = await fetch("/api/stream/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source_type: sourceType,
        source: sourceType === "demo" ? "demo" : sourceVal || "0",
      }),
    });
    const data = await res.json();
    if (data.running) {
      state.running = true;
      liveFeed.src = `/api/stream?ts=${Date.now()}`;
      liveFeed.classList.remove("hidden");
      standbyOverlay.classList.add("hidden");
      updateStartStopButton(true);
    }
  }

  async function stopStream() {
    await fetch("/api/stream/stop", { method: "POST" });
    state.running = false;
    liveFeed.src = "";
    liveFeed.classList.add("hidden");
    standbyOverlay.classList.remove("hidden");
    updateStartStopButton(false);
  }

  function updateStartStopButton(running) {
    if (running) {
      startStopBtn.textContent = "Stop Monitor";
      startStopBtn.classList.remove("btn-primary");
      startStopBtn.classList.add("btn-danger");
    } else {
      startStopBtn.textContent = "Start Monitor";
      startStopBtn.classList.remove("btn-danger");
      startStopBtn.classList.add("btn-primary");
    }
  }

  startStopBtn.addEventListener("click", () => {
    if (state.running) {
      stopStream();
    } else {
      const val = state.sourceType === "webcam" ? cameraSelect.value : sourceInput.value.trim();
      startStream(state.sourceType, val);
    }
  });

  quickWebcamBtn.addEventListener("click", () => {
    document.querySelector('.seg-btn[data-source-type="webcam"]').click();
    startStream("webcam", cameraSelect.value || "0");
  });

  quickDemoBtn.addEventListener("click", () => {
    document.querySelector('.seg-btn[data-source-type="demo"]').click();
    startStream("demo", "demo");
  });

  testAlarmBtn.addEventListener("click", async () => {
    await fetch("/api/test-alarm", { method: "POST" });
    playBrowserChime();
  });

  dismissBannerBtn.addEventListener("click", () => {
    state.bannerDismissedForState = true;
    alertBanner.classList.add("hidden");
  });

  // Poll live status
  async function pollStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) return;
      const st = await res.json();

      deviceBadge.textContent = `DEVICE: ${(st.device || "cpu").toUpperCase()}`;
      modelNameLabel.textContent = `Model: ${st.model_name || "--"}`;

      if (st.error) {
        streamError.textContent = st.error;
        streamError.classList.remove("hidden");
      }

      if (st.running !== state.running) {
        state.running = st.running;
        updateStartStopButton(st.running);
        if (st.running) {
          if (!liveFeed.src || liveFeed.classList.contains("hidden")) {
            liveFeed.src = `/api/stream?ts=${Date.now()}`;
          }
          liveFeed.classList.remove("hidden");
          standbyOverlay.classList.add("hidden");
        } else {
          liveFeed.src = "";
          liveFeed.classList.add("hidden");
          standbyOverlay.classList.remove("hidden");
        }
      }

      // Status Pill & Emergency Banner
      statusPill.className = "status-pill";
      if (!st.running) {
        statusPill.classList.add("standby");
        statusText.textContent = "STANDBY";
        alertBanner.classList.add("hidden");
        state.bannerDismissedForState = false;
      } else if (st.overall_state === "FALL_CONFIRMED") {
        statusPill.classList.add("danger");
        statusText.textContent = "FALL DETECTED";
        if (!state.bannerDismissedForState) {
          alertBanner.classList.remove("hidden");
          alertBannerDetail.textContent = `Confirmed fall on ${st.source_type} (${st.source}). Local alarm & snapshot triggered.`;
        }
        playBrowserChime();
      } else if (st.overall_state === "POSSIBLE_FALL") {
        statusPill.classList.add("warning");
        statusText.textContent = "CHECKING FALL";
        state.bannerDismissedForState = false;
        alertBanner.classList.add("hidden");
      } else {
        statusPill.classList.add("safe");
        statusText.textContent = "SAFE · MONITORING";
        state.bannerDismissedForState = false;
        alertBanner.classList.add("hidden");
      }

      // Telemetry Numbers
      metricFps.innerHTML = `${(st.fps || 0).toFixed(1)} <small>FPS</small>`;
      metricLatency.innerHTML = `${Math.round(st.inference_ms || 0)} <small>ms</small>`;
      metricPersons.textContent = String(st.person_count || 0);

      const persons = st.persons || [];
      const angles = persons
        .map((p) => p.torso_angle_deg)
        .filter((a) => typeof a === "number");
      metricAngle.textContent = angles.length ? `${Math.round(Math.max(...angles))}°` : "--";

      renderPersons(persons);

      if (typeof st.total_events === "number" && st.total_events !== state.lastEventCount) {
        state.lastEventCount = st.total_events;
        loadEvents();
      }
    } catch (_err) {
      // Transient network hiccup while restarting server
    }
  }

  function renderPersons(persons) {
    if (!persons.length) {
      personList.innerHTML =
        '<div class="empty-inline">No people currently visible in frame.</div>';
      return;
    }
    personList.innerHTML = persons
      .map((p) => {
        const angle = p.torso_angle_deg !== null ? `${p.torso_angle_deg.toFixed(0)}°` : "n/a";
        const pct = Math.round((p.confirm_progress || 0) * 100);
        const fillClass = p.state === "FALL_CONFIRMED" ? "progress-fill danger" : "progress-fill";
        return `
          <div class="person-row">
            <span class="person-tag ${p.state}">ID #${p.track_id} · ${p.state.replace("_", " ")}</span>
            <div>
              <div class="muted-text mono">
                Angle: ${angle} &nbsp;|&nbsp; Ratio: ${p.aspect_ratio.toFixed(2)} &nbsp;|&nbsp; Score: ${p.fall_score.toFixed(2)}
              </div>
              <div class="progress-track">
                <div class="${fillClass}" style="width:${pct}%"></div>
              </div>
            </div>
            <span class="mono muted-text">${p.down_duration_sec.toFixed(1)}s</span>
          </div>
        `;
      })
      .join("");
  }

  // Events History
  async function loadEvents() {
    const res = await fetch("/api/events?limit=50");
    if (!res.ok) return;
    const data = await res.json();
    const events = data.events || [];
    eventCountBadge.textContent = String(events.length);
    state.lastEventCount = events.length;

    if (!events.length) {
      eventsList.innerHTML = `
        <div class="empty-state">
          <p>No fall incidents recorded yet.</p>
          <small>Confirmed falls automatically save a snapshot and log entry here.</small>
        </div>
      `;
      return;
    }

    eventsList.innerHTML = events
      .map((ev) => {
        const ts = new Date(ev.timestamp).toLocaleString();
        const angle = ev.torso_angle_deg !== null ? `${Math.round(ev.torso_angle_deg)}°` : "n/a";
        const thumbHtml = ev.snapshot_filename
          ? `<img class="event-thumb" src="/api/snapshots/${encodeURIComponent(ev.snapshot_filename)}" data-snapshot="${encodeURIComponent(ev.snapshot_filename)}" data-caption="${ts} · Person #${ev.track_id} · Torso ${angle} · Source: ${ev.source}" alt="Fall snapshot" />`
          : `<div class="event-thumb-placeholder">No photo</div>`;
        const chips = (ev.reasons || [])
          .map((r) => `<span class="chip">${r}</span>`)
          .join("");
        return `
          <div class="event-item">
            ${thumbHtml}
            <div class="event-meta">
              <h4>Person #${ev.track_id} · Fall Detected</h4>
              <p>${ts}</p>
              <p class="mono">Angle ${angle} · W/H ${ev.aspect_ratio.toFixed(2)} · Down ${ev.down_duration_sec.toFixed(1)}s</p>
              <div class="reason-chips">${chips}</div>
            </div>
          </div>
        `;
      })
      .join("");

    eventsList.querySelectorAll(".event-thumb").forEach((img) => {
      img.addEventListener("click", () => {
        modalImage.src = `/api/snapshots/${img.dataset.snapshot}`;
        modalTitle.textContent = "Confirmed Fall Snapshot";
        modalCaption.textContent = img.dataset.caption;
        snapshotModal.classList.remove("hidden");
      });
    });
  }

  clearEventsBtn.addEventListener("click", async () => {
    if (!confirm("Clear all logged fall events and saved snapshots?")) return;
    await fetch("/api/events", { method: "DELETE" });
    loadEvents();
  });

  // Modal Close
  function closeModal() {
    snapshotModal.classList.add("hidden");
  }
  closeModalBtn.addEventListener("click", closeModal);
  modalBackdrop.addEventListener("click", closeModal);

  // Settings Sync
  const sliders = [
    ["cfgTorsoAngle", "valTorsoAngle", (v) => `${v}°`],
    ["cfgAspectRatio", "valAspectRatio", (v) => Number(v).toFixed(2)],
    ["cfgConfirmSec", "valConfirmSec", (v) => `${Number(v).toFixed(2)}s`],
    ["cfgCooldown", "valCooldown", (v) => `${v}s`],
    ["cfgConfidence", "valConfidence", (v) => Number(v).toFixed(2)],
  ];
  sliders.forEach(([inputId, labelId, fmt]) => {
    const el = document.getElementById(inputId);
    const lbl = document.getElementById(labelId);
    el.addEventListener("input", () => {
      lbl.textContent = fmt(el.value);
    });
  });

  function populateSettings(cfg) {
    document.getElementById("cfgModel").value = cfg.model_name;
    document.getElementById("cfgTorsoAngle").value = cfg.torso_angle_threshold;
    document.getElementById("valTorsoAngle").textContent = `${cfg.torso_angle_threshold}°`;
    document.getElementById("cfgAspectRatio").value = cfg.aspect_ratio_threshold;
    document.getElementById("valAspectRatio").textContent = Number(cfg.aspect_ratio_threshold).toFixed(2);
    document.getElementById("cfgConfirmSec").value = cfg.confirm_seconds;
    document.getElementById("valConfirmSec").textContent = `${Number(cfg.confirm_seconds).toFixed(2)}s`;
    document.getElementById("cfgCooldown").value = cfg.cooldown_seconds;
    document.getElementById("valCooldown").textContent = `${cfg.cooldown_seconds}s`;
    document.getElementById("cfgConfidence").value = cfg.confidence;
    document.getElementById("valConfidence").textContent = Number(cfg.confidence).toFixed(2);
    document.getElementById("cfgAudioAlarm").checked = Boolean(cfg.audio_alarm_enabled);
    document.getElementById("cfgSnapshots").checked = Boolean(cfg.save_snapshots);
    document.getElementById("cfgSkeleton").checked = Boolean(cfg.draw_skeleton);
  }

  async function loadConfig() {
    const res = await fetch("/api/config");
    if (!res.ok) return;
    populateSettings(await res.json());
  }

  settingsForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    state.browserChimeEnabled = document.getElementById("cfgBrowserChime").checked;
    const payload = {
      model_name: document.getElementById("cfgModel").value,
      torso_angle_threshold: parseFloat(document.getElementById("cfgTorsoAngle").value),
      aspect_ratio_threshold: parseFloat(document.getElementById("cfgAspectRatio").value),
      confirm_seconds: parseFloat(document.getElementById("cfgConfirmSec").value),
      cooldown_seconds: parseFloat(document.getElementById("cfgCooldown").value),
      confidence: parseFloat(document.getElementById("cfgConfidence").value),
      audio_alarm_enabled: document.getElementById("cfgAudioAlarm").checked,
      save_snapshots: document.getElementById("cfgSnapshots").checked,
      draw_skeleton: document.getElementById("cfgSkeleton").checked,
    };
    const res = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      populateSettings(await res.json());
      settingsSavedMsg.classList.remove("hidden");
      setTimeout(() => settingsSavedMsg.classList.add("hidden"), 2500);
    }
  });

  resetSettingsBtn.addEventListener("click", async () => {
    const res = await fetch("/api/config/reset", { method: "POST" });
    if (res.ok) {
      populateSettings(await res.json());
      settingsSavedMsg.classList.remove("hidden");
      setTimeout(() => settingsSavedMsg.classList.add("hidden"), 2500);
    }
  });

  // Video File Upload Analysis
  analyzeVideoBtn.addEventListener("click", async () => {
    const file = videoFileInput.files && videoFileInput.files[0];
    if (!file) {
      uploadStatus.textContent = "Please choose a video file first.";
      uploadStatus.classList.remove("hidden");
      return;
    }

    uploadStatus.textContent = `Analyzing "${file.name}" with YOLO-Pose... This may take a moment.`;
    uploadStatus.classList.remove("hidden");
    uploadResult.classList.add("hidden");
    analyzeVideoBtn.disabled = true;

    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        uploadStatus.textContent = data.detail || "Video analysis failed.";
        return;
      }

      uploadStatus.classList.add("hidden");
      uploadResult.classList.remove("hidden");
      const timestamps = (data.events || [])
        .map((e) => `${e.video_time_sec}s (ID #${e.track_id})`)
        .join(", ");

      uploadResult.innerHTML = `
        <strong>Analysis Complete</strong>
        <p class="mono">Frames: ${data.frames_processed} (${data.duration_sec}s @ ${data.fps} FPS)</p>
        <p class="mono">Confirmed Falls: <strong>${data.falls_detected}</strong></p>
        ${timestamps ? `<p class="muted-text">Detected at: ${timestamps}</p>` : '<p class="muted-text">No falls detected in this clip.</p>'}
        <a class="btn btn-primary btn-sm" href="${data.download_url}" download>Download Annotated MP4</a>
      `;
      loadEvents();
    } catch (err) {
      uploadStatus.textContent = `Upload error: ${err}`;
    } finally {
      analyzeVideoBtn.disabled = false;
    }
  });

  // Initialize
  loadCameras();
  loadConfig();
  loadEvents();
  pollStatus();
  setInterval(pollStatus, 600);
})();
