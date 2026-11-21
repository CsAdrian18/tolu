/**
 * Tolu — Lively Local AI Companion Visual UI
 * Connects to Tolu's Python WebSocket backend and renders a smooth, expressive
 * animated orb/character face across 4 states (idle, listening, thinking, speaking)
 * plus live on-screen Timers and Reminders widgets.
 */

(() => {
  const canvas = document.getElementById("tolu-canvas");
  const ctx = canvas.getContext("2d");

  const stateBadgeEl = document.getElementById("state-badge");
  const assistantNameEl = document.getElementById("assistant-name");
  const wakePhraseEl = document.getElementById("wake-phrase");
  const transcriptRowEl = document.getElementById("transcript-row");
  const transcriptTextEl = document.getElementById("transcript-text");
  const replyRowEl = document.getElementById("reply-row");
  const replyTextEl = document.getElementById("reply-text");
  const replySpeakerTagEl = document.getElementById("reply-speaker-tag");
  const devToolbarEl = document.getElementById("dev-toolbar");
  const timersCardEl = document.getElementById("timers-card");
  const timersListEl = document.getElementById("timers-list");
  const remindersCardEl = document.getElementById("reminders-card");
  const remindersListEl = document.getElementById("reminders-list");

  const palette = {
    background: "#0B0C14",
    idle: "#FF6B6B",       // Warm coral
    listening: "#00F5D4",  // Electric teal
    thinking: "#9B5DE5",   // Amethyst violet
    speaking: "#FF8E53",   // Radiant coral-amber
    accent: "#4CC9F0",     // Sky highlight
    text: "#F8F9FA",
  };

  let currentState = "idle";
  let targetLevel = 0.0;
  let smoothLevel = 0.0;
  let demoMode = false;

  let currentRGB = hexToRgb(palette.idle);
  let targetRGB = hexToRgb(palette.idle);

  let nextBlinkAt = 2.4;
  let blinkProgress = 0.0;
  let isBlinking = false;

  const particles = Array.from({ length: 28 }, (_, i) => ({
    angle: (i / 28) * Math.PI * 2,
    radiusOffset: 120 + (i % 5) * 26,
    speed: 0.25 + (i % 7) * 0.07,
    size: 2.0 + (i % 4) * 1.1,
    phase: i * 0.9,
  }));

  function hexToRgb(hex) {
    const clean = (hex || "#FF6B6B").replace("#", "").trim();
    const num = parseInt(clean.length === 3
      ? clean.split("").map((c) => c + c).join("")
      : clean, 16);
    return {
      r: (num >> 16) & 255,
      g: (num >> 8) & 255,
      b: num & 255,
    };
  }

  function rgbString(rgb, alpha = 1.0) {
    return `rgba(${Math.round(rgb.r)}, ${Math.round(rgb.g)}, ${Math.round(rgb.b)}, ${alpha})`;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function formatMMSS(totalSeconds) {
    const s = Math.max(0, Math.round(totalSeconds));
    const hrs = Math.floor(s / 3600);
    const mins = Math.floor((s % 3600) / 60);
    const secs = s % 60;
    if (hrs > 0) {
      return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
    }
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }

  function renderTimersAndReminders(timers, reminders) {
    if (Array.isArray(timers)) {
      timersListEl.innerHTML = "";
      if (timers.length === 0) {
        timersCardEl.classList.add("hidden");
      } else {
        timersCardEl.classList.remove("hidden");
        timers.forEach((t) => {
          const li = document.createElement("li");
          li.className = "widget-item";
          const labelSpan = document.createElement("span");
          labelSpan.className = "widget-item-label";
          labelSpan.textContent = t.label || "Timer";
          const badgeSpan = document.createElement("span");
          badgeSpan.className = "widget-item-badge";
          badgeSpan.textContent = formatMMSS(t.remaining_sec || 0);
          li.appendChild(labelSpan);
          li.appendChild(badgeSpan);
          timersListEl.appendChild(li);
        });
      }
    }

    if (Array.isArray(reminders)) {
      remindersListEl.innerHTML = "";
      if (reminders.length === 0) {
        remindersCardEl.classList.add("hidden");
      } else {
        remindersCardEl.classList.remove("hidden");
        reminders.slice(0, 5).forEach((r) => {
          const li = document.createElement("li");
          li.className = "widget-item";
          const labelSpan = document.createElement("span");
          labelSpan.className = "widget-item-label";
          labelSpan.textContent = r.text || "";
          const badgeSpan = document.createElement("span");
          badgeSpan.className = "widget-item-badge";
          badgeSpan.textContent = r.due_display || "";
          li.appendChild(labelSpan);
          li.appendChild(badgeSpan);
          remindersListEl.appendChild(li);
        });
      }
    }
  }

  function applyPalette(colors) {
    if (!colors || typeof colors !== "object") return;
    Object.assign(palette, colors);
    const root = document.documentElement.style;
    if (colors.background) root.setProperty("--bg-color", colors.background);
    if (colors.idle) root.setProperty("--color-idle", colors.idle);
    if (colors.listening) root.setProperty("--color-listening", colors.listening);
    if (colors.thinking) root.setProperty("--color-thinking", colors.thinking);
    if (colors.speaking) root.setProperty("--color-speaking", colors.speaking);
    if (colors.accent) root.setProperty("--color-accent", colors.accent);
    if (colors.text) root.setProperty("--color-text", colors.text);
    targetRGB = hexToRgb(palette[currentState] || palette.idle);
  }

  function applyStateUpdate(data) {
    if (data.colors) {
      applyPalette(data.colors);
    }
    if (data.assistant_name) {
      assistantNameEl.textContent = data.assistant_name;
      replySpeakerTagEl.textContent = data.assistant_name.toUpperCase();
    }
    if (data.wake_phrase) {
      wakePhraseEl.textContent = `"${data.wake_phrase}"`;
    }
    if (data.state && ["idle", "listening", "thinking", "speaking"].includes(data.state)) {
      currentState = data.state;
      document.body.setAttribute("data-state", currentState);
      stateBadgeEl.textContent = currentState.toUpperCase();
      targetRGB = hexToRgb(palette[currentState] || palette.idle);
    }
    if (typeof data.level === "number") {
      targetLevel = Math.max(0.0, Math.min(1.0, data.level));
    }
    if (typeof data.transcript === "string") {
      transcriptTextEl.textContent = data.transcript;
      transcriptRowEl.classList.toggle("empty", data.transcript.trim().length === 0);
    }
    if (typeof data.reply === "string" && data.reply.trim().length > 0) {
      replyTextEl.textContent = data.reply;
      replyRowEl.classList.remove("empty");
    }
    if (data.timers || data.reminders) {
      renderTimersAndReminders(data.timers, data.reminders);
    }
  }

  let ws = null;
  function connectWebSocket() {
    const params = new URLSearchParams(window.location.search);
    const wsHost = window.location.hostname || "127.0.0.1";
    const wsPort = params.get("ws_port") || "8765";
    const wsUrl = params.get("ws") || `ws://${wsHost}:${wsPort}`;

    try {
      ws = new WebSocket(wsUrl);
    } catch (_) {
      setTimeout(connectWebSocket, 2000);
      return;
    }

    ws.onopen = () => {
      demoMode = false;
    };

    ws.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload && payload.type === "state_update") {
          applyStateUpdate(payload);
        }
      } catch (_) {}
    };

    ws.onclose = () => {
      setTimeout(connectWebSocket, 1500);
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  function sendPushToTalk() {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "push_to_talk" }));
    }
  }

  // Keyboard shortcuts: 'D' toggles dev bar, 'Space' triggers Push-to-Talk
  window.addEventListener("keydown", (e) => {
    if (e.key === "d" || e.key === "D") {
      devToolbarEl.classList.toggle("hidden");
      document.body.classList.toggle("show-cursor");
    } else if (e.code === "Space" && e.target === document.body) {
      e.preventDefault();
      sendPushToTalk();
    }
  });

  document.querySelectorAll("[data-demo-state]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const st = btn.getAttribute("data-demo-state");
      demoMode = true;
      const sampleSubtitles = {
        idle: { transcript: "", reply: "Ready when you are." },
        listening: { transcript: "Listening...", reply: "" },
        thinking: { transcript: "Set a timer for 10 minutes", reply: "" },
        speaking: {
          transcript: "Set a timer for 10 minutes",
          reply: "Timer set for 10 minutes!",
          timers: [{ id: 1, label: "Timer", remaining_sec: 599 }],
          reminders: [{ id: 1, text: "Call mom", due_display: "6:00 PM" }],
        },
      };
      applyStateUpdate({
        state: st,
        level: st === "listening" || st === "speaking" ? 0.55 : 0.0,
        ...sampleSubtitles[st],
      });
    });
  });

  const triggerWakeBtn = document.getElementById("btn-trigger-wake");
  if (triggerWakeBtn) {
    triggerWakeBtn.addEventListener("click", sendPushToTalk);
  }

  let lastTime = performance.now();
  let elapsed = 0.0;

  function renderFrame(now) {
    const dt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;
    elapsed += dt;

    if (demoMode && (currentState === "listening" || currentState === "speaking")) {
      targetLevel = 0.35 + 0.45 * Math.abs(Math.sin(elapsed * 6.2) * Math.cos(elapsed * 3.7));
    }

    currentRGB.r = lerp(currentRGB.r, targetRGB.r, dt * 6.0);
    currentRGB.g = lerp(currentRGB.g, targetRGB.g, dt * 6.0);
    currentRGB.b = lerp(currentRGB.b, targetRGB.b, dt * 6.0);
    smoothLevel = lerp(smoothLevel, targetLevel, dt * 14.0);

    if (!isBlinking && elapsed >= nextBlinkAt) {
      isBlinking = true;
      blinkProgress = 0.0;
    }
    let eyeOpenness = 1.0;
    if (isBlinking) {
      blinkProgress += dt / 0.16;
      if (blinkProgress >= 1.0) {
        isBlinking = false;
        nextBlinkAt = elapsed + 2.6 + Math.random() * 2.5;
        eyeOpenness = 1.0;
      } else {
        eyeOpenness = Math.abs(Math.cos(blinkProgress * Math.PI));
      }
    }

    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;

    ctx.clearRect(0, 0, w, h);

    const breath = Math.sin(elapsed * 2.1) * 7;
    const audioBoost = smoothLevel * 42;
    const baseRadius = 118 + breath + audioBoost * 0.45;

    drawStateEffects(ctx, cx, cy, baseRadius, elapsed, smoothLevel);
    drawParticles(ctx, cx, cy, baseRadius, elapsed, smoothLevel);
    drawOrbBody(ctx, cx, cy, baseRadius, elapsed, smoothLevel);
    drawFaceFeatures(ctx, cx, cy, baseRadius, elapsed, smoothLevel, eyeOpenness);

    requestAnimationFrame(renderFrame);
  }

  function drawStateEffects(ctx, cx, cy, baseRadius, t, level) {
    ctx.save();
    if (currentState === "listening") {
      for (let i = 0; i < 3; i++) {
        const phase = (t * 1.3 + i * 0.33) % 1.0;
        const ringRadius = baseRadius + 15 + phase * (95 + level * 70);
        const alpha = (1.0 - phase) * (0.35 + level * 0.4);
        ctx.beginPath();
        ctx.arc(cx, cy, ringRadius, 0, Math.PI * 2);
        ctx.strokeStyle = rgbString(currentRGB, alpha);
        ctx.lineWidth = 2.5 + level * 3.0;
        ctx.stroke();
      }
    } else if (currentState === "thinking") {
      for (let i = 0; i < 3; i++) {
        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(t * (1.4 + i * 0.35) + (i * Math.PI) / 3);
        ctx.beginPath();
        ctx.ellipse(0, 0, baseRadius + 38 + i * 14, baseRadius * 0.62, 0, 0, Math.PI * 2);
        ctx.strokeStyle = rgbString(currentRGB, 0.42 - i * 0.08);
        ctx.lineWidth = 2.4;
        ctx.stroke();

        const nodeX = baseRadius + 38 + i * 14;
        ctx.beginPath();
        ctx.arc(nodeX, 0, 6 - i, 0, Math.PI * 2);
        ctx.fillStyle = palette.accent;
        ctx.shadowColor = palette.accent;
        ctx.shadowBlur = 14;
        ctx.fill();
        ctx.restore();
      }
    } else if (currentState === "speaking") {
      const points = 72;
      ctx.beginPath();
      for (let i = 0; i <= points; i++) {
        const angle = (i / points) * Math.PI * 2;
        const wave =
          Math.sin(angle * 6 + t * 8) * (8 + level * 22) +
          Math.cos(angle * 4 - t * 5) * (5 + level * 14);
        const r = baseRadius + 24 + wave;
        const x = cx + Math.cos(angle) * r;
        const y = cy + Math.sin(angle) * r;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.strokeStyle = rgbString(currentRGB, 0.52);
      ctx.lineWidth = 3.0;
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.arc(cx, cy, baseRadius + 22 + Math.sin(t * 1.5) * 6, 0, Math.PI * 2);
      ctx.strokeStyle = rgbString(currentRGB, 0.22);
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawParticles(ctx, cx, cy, baseRadius, t, level) {
    ctx.save();
    const speedMult = currentState === "thinking" ? 2.4 : currentState === "speaking" ? 1.8 : 1.0;
    for (const p of particles) {
      const a = p.angle + t * p.speed * speedMult;
      const r = baseRadius + p.radiusOffset - 95 + Math.sin(t * 2 + p.phase) * 14 + level * 25;
      const x = cx + Math.cos(a) * r;
      const y = cy + Math.sin(a) * (r * 0.78);
      const alpha = 0.35 + 0.35 * Math.sin(t * 3 + p.phase);

      ctx.beginPath();
      ctx.arc(x, y, p.size, 0, Math.PI * 2);
      ctx.fillStyle = rgbString(currentRGB, alpha);
      ctx.fill();
    }
    ctx.restore();
  }

  function drawOrbBody(ctx, cx, cy, baseRadius, t, level) {
    ctx.save();

    const outerGrad = ctx.createRadialGradient(cx, cy, baseRadius * 0.2, cx, cy, baseRadius * 1.45);
    outerGrad.addColorStop(0, rgbString(currentRGB, 0.38));
    outerGrad.addColorStop(0.65, rgbString(currentRGB, 0.14));
    outerGrad.addColorStop(1, rgbString(currentRGB, 0.0));
    ctx.fillStyle = outerGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, baseRadius * 1.45, 0, Math.PI * 2);
    ctx.fill();

    const segments = 64;
    const deformAmp = currentState === "idle" ? 3 : 4 + level * 14;
    ctx.beginPath();
    for (let i = 0; i <= segments; i++) {
      const theta = (i / segments) * Math.PI * 2;
      const wobble =
        Math.sin(theta * 3 + t * 3.2) * deformAmp +
        Math.cos(theta * 5 - t * 2.4) * (deformAmp * 0.5);
      const r = baseRadius + wobble;
      const x = cx + Math.cos(theta) * r;
      const y = cy + Math.sin(theta) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();

    const innerGrad = ctx.createRadialGradient(
      cx - baseRadius * 0.25,
      cy - baseRadius * 0.28,
      baseRadius * 0.1,
      cx,
      cy,
      baseRadius * 1.08
    );
    innerGrad.addColorStop(0, "rgba(255, 255, 255, 0.32)");
    innerGrad.addColorStop(0.35, rgbString(currentRGB, 0.42));
    innerGrad.addColorStop(0.85, "rgba(15, 17, 30, 0.92)");
    innerGrad.addColorStop(1, rgbString(currentRGB, 0.78));

    ctx.fillStyle = innerGrad;
    ctx.shadowColor = rgbString(currentRGB, 0.75);
    ctx.shadowBlur = 35 + level * 25;
    ctx.fill();

    ctx.lineWidth = 2.8;
    ctx.strokeStyle = rgbString(currentRGB, 0.9);
    ctx.stroke();

    ctx.restore();
  }

  function drawFaceFeatures(ctx, cx, cy, baseRadius, t, level, eyeOpenness) {
    ctx.save();

    let gazeX = Math.sin(t * 0.9) * 5;
    let gazeY = Math.cos(t * 0.7) * 3;
    if (currentState === "thinking") {
      gazeX = Math.sin(t * 2.2) * 10;
      gazeY = -12 + Math.cos(t * 1.8) * 4;
    } else if (currentState === "listening") {
      gazeX = 0;
      gazeY = -2;
    }

    const eyeOffsetX = 42;
    const eyeY = cy - 16 + gazeY;
    const eyeW = 16 + (currentState === "listening" ? 2 + level * 4 : 0);
    const eyeH = Math.max(2.5, (22 + (currentState === "listening" ? 3 : 0)) * eyeOpenness);

    [-1, 1].forEach((dir) => {
      const ex = cx + dir * eyeOffsetX + gazeX;
      ctx.save();
      ctx.translate(ex, eyeY);

      if (currentState === "speaking") {
        ctx.rotate(dir * -0.06);
      }

      ctx.beginPath();
      ctx.roundRect(-eyeW / 2, -eyeH / 2, eyeW, eyeH, 10);
      ctx.fillStyle = "#FFFFFF";
      ctx.shadowColor = rgbString(currentRGB, 1.0);
      ctx.shadowBlur = 18;
      ctx.fill();

      if (eyeOpenness > 0.45) {
        ctx.beginPath();
        ctx.arc(-eyeW * 0.16, -eyeH * 0.2, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = rgbString(currentRGB, 0.85);
        ctx.fill();
      }
      ctx.restore();
    });

    [-1, 1].forEach((dir) => {
      const cheekX = cx + dir * 64 + gazeX * 0.6;
      const cheekY = cy + 12 + gazeY * 0.5;
      const cheekGrad = ctx.createRadialGradient(cheekX, cheekY, 1, cheekX, cheekY, 18);
      cheekGrad.addColorStop(0, "rgba(255, 107, 139, 0.36)");
      cheekGrad.addColorStop(1, "rgba(255, 107, 139, 0)");
      ctx.fillStyle = cheekGrad;
      ctx.beginPath();
      ctx.arc(cheekX, cheekY, 18, 0, Math.PI * 2);
      ctx.fill();
    });

    const mouthY = cy + 34 + gazeY * 0.4;
    const mouthX = cx + gazeX * 0.5;

    if (currentState === "speaking") {
      const barCount = 11;
      const spacing = 8.5;
      const totalW = (barCount - 1) * spacing;
      for (let i = 0; i < barCount; i++) {
        const normPos = 1.0 - Math.abs((i - (barCount - 1) / 2) / ((barCount - 1) / 2));
        const wave = Math.abs(Math.sin(t * 16 + i * 0.75));
        const barH = 5 + normPos * (6 + level * 42 * (0.45 + 0.55 * wave));
        const bx = mouthX - totalW / 2 + i * spacing;

        ctx.beginPath();
        ctx.roundRect(bx - 2.4, mouthY - barH / 2, 4.8, barH, 3);
        ctx.fillStyle = "#FFFFFF";
        ctx.shadowColor = rgbString(currentRGB, 0.95);
        ctx.shadowBlur = 12;
        ctx.fill();
      }
    } else if (currentState === "listening") {
      const arcOpen = 4 + level * 14;
      ctx.beginPath();
      ctx.ellipse(mouthX, mouthY, 14 + level * 12, arcOpen, 0, 0, Math.PI * 2);
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 3.2;
      ctx.shadowColor = rgbString(currentRGB, 0.9);
      ctx.shadowBlur = 12;
      ctx.stroke();
    } else if (currentState === "thinking") {
      ctx.beginPath();
      for (let i = -18; i <= 18; i += 2) {
        const wy = mouthY + Math.sin(i * 0.25 + t * 7) * 3.5;
        if (i === -18) ctx.moveTo(mouthX + i, wy);
        else ctx.lineTo(mouthX + i, wy);
      }
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 3.2;
      ctx.lineCap = "round";
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.arc(mouthX, mouthY - 5, 16, 0.22 * Math.PI, 0.78 * Math.PI);
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 3.4;
      ctx.lineCap = "round";
      ctx.shadowColor = rgbString(currentRGB, 0.9);
      ctx.shadowBlur = 10;
      ctx.stroke();
    }

    ctx.restore();
  }

  connectWebSocket();
  requestAnimationFrame(renderFrame);
})();
