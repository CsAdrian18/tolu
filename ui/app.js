/**
 * Tolu — Modern, Smooth, Minimal, Feminine Animated Face UI
 * Supports 6 distinct expressions:
 *   idle (slow blink), listening (mic-reactive), thinking (orbital swirl),
 *   speaking (mouth synced to audio volume), happy (crescent smile), error (apologetic alert)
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

  const VALID_STATES = ["idle", "listening", "thinking", "speaking", "happy", "error"];

  const palette = {
    background: "#0B0C14",
    idle: "#FF6B8B",       // Rose-coral
    listening: "#00F5D4",  // Electric teal
    thinking: "#A66CFF",   // Iris violet
    speaking: "#FF8E72",   // Warm coral-peach
    happy: "#FFD166",      // Radiant golden-rose
    error: "#FF4D6D",      // Crimson-rose alert
    accent: "#4CC9F0",     // Sky highlight
    text: "#F8F9FA",
  };

  let currentState = "idle";
  let targetLevel = 0.0;
  let smoothLevel = 0.0;
  let demoMode = false;

  let currentRGB = hexToRgb(palette.idle);
  let targetRGB = hexToRgb(palette.idle);

  // Slow, graceful natural blink timing
  let nextBlinkAt = 3.2;
  let blinkProgress = 0.0;
  let isBlinking = false;

  const particles = Array.from({ length: 24 }, (_, i) => ({
    angle: (i / 24) * Math.PI * 2,
    radiusOffset: 122 + (i % 5) * 24,
    speed: 0.22 + (i % 6) * 0.06,
    size: 1.8 + (i % 3) * 1.1,
    phase: i * 0.85,
  }));

  function hexToRgb(hex) {
    const clean = (hex || "#FF6B8B").replace("#", "").trim();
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
    if (colors.happy) root.setProperty("--color-happy", colors.happy);
    if (colors.error) root.setProperty("--color-error", colors.error);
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
    if (data.state && VALID_STATES.includes(data.state)) {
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
        thinking: { transcript: "Tolu, turn off the lights", reply: "" },
        speaking: {
          transcript: "Tolu, how are you feeling today?",
          reply: "Running hundred percent locally on your Pi and feeling wonderful!",
        },
        happy: {
          transcript: "Tolu, lights on",
          reply: "Turned the lights on!",
        },
        error: {
          transcript: "Tolu, lights off",
          reply: "I couldn't reach your Hubspace light right now.",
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

    // Slow, serene blinking in idle; natural blinks in other states
    const blinkDuration = currentState === "idle" ? 0.24 : 0.16;
    if (!isBlinking && elapsed >= nextBlinkAt) {
      isBlinking = true;
      blinkProgress = 0.0;
    }
    let eyeOpenness = 1.0;
    if (isBlinking) {
      blinkProgress += dt / blinkDuration;
      if (blinkProgress >= 1.0) {
        isBlinking = false;
        nextBlinkAt = elapsed + (currentState === "idle" ? 3.8 : 2.8) + Math.random() * 2.4;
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

    const breath = Math.sin(elapsed * 1.9) * 6.5;
    const audioBoost = smoothLevel * 38;
    const baseRadius = 118 + breath + audioBoost * 0.42;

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
        const phase = (t * 1.25 + i * 0.33) % 1.0;
        const ringRadius = baseRadius + 14 + phase * (92 + level * 68);
        const alpha = (1.0 - phase) * (0.34 + level * 0.4);
        ctx.beginPath();
        ctx.arc(cx, cy, ringRadius, 0, Math.PI * 2);
        ctx.strokeStyle = rgbString(currentRGB, alpha);
        ctx.lineWidth = 2.2 + level * 2.8;
        ctx.stroke();
      }
    } else if (currentState === "thinking") {
      for (let i = 0; i < 3; i++) {
        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(t * (1.35 + i * 0.32) + (i * Math.PI) / 3);
        ctx.beginPath();
        ctx.ellipse(0, 0, baseRadius + 36 + i * 14, baseRadius * 0.62, 0, 0, Math.PI * 2);
        ctx.strokeStyle = rgbString(currentRGB, 0.4 - i * 0.08);
        ctx.lineWidth = 2.2;
        ctx.stroke();

        const nodeX = baseRadius + 36 + i * 14;
        ctx.beginPath();
        ctx.arc(nodeX, 0, 5.5 - i, 0, Math.PI * 2);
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
          Math.sin(angle * 6 + t * 8) * (7 + level * 22) +
          Math.cos(angle * 4 - t * 5) * (4 + level * 14);
        const r = baseRadius + 22 + wave;
        const x = cx + Math.cos(angle) * r;
        const y = cy + Math.sin(angle) * r;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.strokeStyle = rgbString(currentRGB, 0.5);
      ctx.lineWidth = 2.6;
      ctx.stroke();
    } else if (currentState === "happy") {
      // Soft sparkling aura halo
      for (let i = 0; i < 2; i++) {
        const r = baseRadius + 24 + i * 16 + Math.sin(t * 4 + i) * 5;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.strokeStyle = rgbString(currentRGB, 0.36 - i * 0.12);
        ctx.lineWidth = 2.4;
        ctx.stroke();
      }
    } else if (currentState === "error") {
      // Gentle alert pulse ring
      const pulse = 0.5 + 0.5 * Math.sin(t * 5.0);
      ctx.beginPath();
      ctx.arc(cx, cy, baseRadius + 20 + pulse * 14, 0, Math.PI * 2);
      ctx.strokeStyle = rgbString(currentRGB, 0.25 + pulse * 0.35);
      ctx.lineWidth = 2.8;
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.arc(cx, cy, baseRadius + 20 + Math.sin(t * 1.4) * 5, 0, Math.PI * 2);
      ctx.strokeStyle = rgbString(currentRGB, 0.22);
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawParticles(ctx, cx, cy, baseRadius, t, level) {
    ctx.save();
    const speedMult =
      currentState === "thinking" ? 2.2 :
      currentState === "speaking" || currentState === "happy" ? 1.7 : 1.0;
    for (const p of particles) {
      const a = p.angle + t * p.speed * speedMult;
      const r = baseRadius + p.radiusOffset - 95 + Math.sin(t * 2 + p.phase) * 14 + level * 24;
      const x = cx + Math.cos(a) * r;
      const y = cy + Math.sin(a) * (r * 0.78);
      const alpha = 0.32 + 0.32 * Math.sin(t * 2.8 + p.phase);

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
    outerGrad.addColorStop(0, rgbString(currentRGB, 0.36));
    outerGrad.addColorStop(0.65, rgbString(currentRGB, 0.13));
    outerGrad.addColorStop(1, rgbString(currentRGB, 0.0));
    ctx.fillStyle = outerGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, baseRadius * 1.45, 0, Math.PI * 2);
    ctx.fill();

    const segments = 64;
    const deformAmp = currentState === "idle" ? 2.5 : 3.5 + level * 12;
    ctx.beginPath();
    for (let i = 0; i <= segments; i++) {
      const theta = (i / segments) * Math.PI * 2;
      const wobble =
        Math.sin(theta * 3 + t * 3.0) * deformAmp +
        Math.cos(theta * 5 - t * 2.2) * (deformAmp * 0.45);
      const r = baseRadius + wobble;
      const x = cx + Math.cos(theta) * r;
      const y = cy + Math.sin(theta) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();

    const innerGrad = ctx.createRadialGradient(
      cx - baseRadius * 0.24,
      cy - baseRadius * 0.28,
      baseRadius * 0.1,
      cx,
      cy,
      baseRadius * 1.08
    );
    innerGrad.addColorStop(0, "rgba(255, 255, 255, 0.30)");
    innerGrad.addColorStop(0.35, rgbString(currentRGB, 0.40));
    innerGrad.addColorStop(0.85, "rgba(14, 16, 28, 0.93)");
    innerGrad.addColorStop(1, rgbString(currentRGB, 0.78));

    ctx.fillStyle = innerGrad;
    ctx.shadowColor = rgbString(currentRGB, 0.72);
    ctx.shadowBlur = 34 + level * 24;
    ctx.fill();

    ctx.lineWidth = 2.4;
    ctx.strokeStyle = rgbString(currentRGB, 0.88);
    ctx.stroke();

    ctx.restore();
  }

  function drawFaceFeatures(ctx, cx, cy, baseRadius, t, level, eyeOpenness) {
    ctx.save();

    // Subtle horizontal shake in error state; gentle float in others
    let gazeX = Math.sin(t * 0.85) * 4.5;
    let gazeY = Math.cos(t * 0.65) * 2.8;
    if (currentState === "thinking") {
      gazeX = Math.sin(t * 2.0) * 9;
      gazeY = -12 + Math.cos(t * 1.6) * 3.5;
    } else if (currentState === "listening") {
      gazeX = 0;
      gazeY = -2;
    } else if (currentState === "error") {
      gazeX = Math.sin(t * 14.0) * 3.5;
      gazeY = 3;
    }

    const eyeOffsetX = 43;
    const eyeY = cy - 15 + gazeY;
    const eyeW = 16 + (currentState === "listening" ? 2 + level * 3.5 : 0);
    const eyeH = Math.max(2.2, (22 + (currentState === "listening" ? 3 : 0)) * eyeOpenness);

    // 1. Delicate Arched Feminine Brows + Eyes + Eyelash Wing
    [-1, 1].forEach((dir) => {
      const ex = cx + dir * eyeOffsetX + gazeX;
      ctx.save();
      ctx.translate(ex, eyeY);

      // Soft arched brow above each eye
      const browLift =
        currentState === "listening" ? -6 - level * 3 :
        currentState === "happy" ? -5 :
        currentState === "thinking" ? (dir === 1 ? -7 : -2) : -3;
      const browTilt =
        currentState === "error" ? dir * -0.26 :
        currentState === "thinking" ? dir * 0.14 : dir * 0.05;

      ctx.save();
      ctx.translate(0, -18 + browLift);
      ctx.rotate(browTilt);
      ctx.beginPath();
      ctx.arc(0, 6, 15, 1.18 * Math.PI, 1.82 * Math.PI);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.78)";
      ctx.lineWidth = 2.3;
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.restore();

      if (currentState === "happy") {
        // Joyful upward crescent arc eyes (^ ^)
        ctx.beginPath();
        ctx.arc(0, 4, 13, 1.12 * Math.PI, 1.88 * Math.PI);
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 3.8;
        ctx.lineCap = "round";
        ctx.shadowColor = rgbString(currentRGB, 1.0);
        ctx.shadowBlur = 16;
        ctx.stroke();
      } else {
        // Smooth almond/pill eye with subtle feminine outer lash flick
        if (currentState === "speaking") {
          ctx.rotate(dir * -0.05);
        } else if (currentState === "error") {
          ctx.rotate(dir * -0.12);
        }

        ctx.beginPath();
        ctx.roundRect(-eyeW / 2, -eyeH / 2, eyeW, eyeH, 10);
        ctx.fillStyle = "#FFFFFF";
        ctx.shadowColor = rgbString(currentRGB, 1.0);
        ctx.shadowBlur = 18;
        ctx.fill();

        // Outer eyelash wing accent
        ctx.beginPath();
        const wingStartX = dir * (eyeW * 0.42);
        const wingStartY = -eyeH * 0.32;
        ctx.moveTo(wingStartX, wingStartY);
        ctx.quadraticCurveTo(
          wingStartX + dir * 5,
          wingStartY - 1,
          wingStartX + dir * 7.5,
          wingStartY - 4.5
        );
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 2.2;
        ctx.lineCap = "round";
        ctx.stroke();

        // Dual luminous catchlight sparkles inside open eye
        if (eyeOpenness > 0.45) {
          ctx.beginPath();
          ctx.arc(-eyeW * 0.16, -eyeH * 0.22, 3.2, 0, Math.PI * 2);
          ctx.fillStyle = rgbString(currentRGB, 0.88);
          ctx.fill();

          ctx.beginPath();
          ctx.arc(eyeW * 0.18, eyeH * 0.2, 1.6, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
          ctx.fill();
        }
      }
      ctx.restore();
    });

    // 2. Soft Rose Cheek Blush
    const blushAlpha = currentState === "happy" ? 0.52 : 0.34;
    [-1, 1].forEach((dir) => {
      const cheekX = cx + dir * 63 + gazeX * 0.6;
      const cheekY = cy + 12 + gazeY * 0.5;
      const cheekGrad = ctx.createRadialGradient(cheekX, cheekY, 1, cheekX, cheekY, 20);
      cheekGrad.addColorStop(0, `rgba(255, 107, 139, ${blushAlpha})`);
      cheekGrad.addColorStop(1, "rgba(255, 107, 139, 0)");
      ctx.fillStyle = cheekGrad;
      ctx.beginPath();
      ctx.arc(cheekX, cheekY, 20, 0, Math.PI * 2);
      ctx.fill();
    });

    // 3. Mouth / Vocal Expression Synced to State & Audio Volume
    const mouthY = cy + 34 + gazeY * 0.4;
    const mouthX = cx + gazeX * 0.5;

    if (currentState === "speaking") {
      // Smooth organic vocal mouth opening + internal harmonic wave synced to audio volume
      const openH = 4 + level * 22 * (0.65 + 0.35 * Math.sin(t * 15));
      const mouthW = 20 + level * 12;

      ctx.beginPath();
      ctx.moveTo(mouthX - mouthW, mouthY);
      ctx.quadraticCurveTo(mouthX, mouthY - openH * 0.55, mouthX + mouthW, mouthY);
      ctx.quadraticCurveTo(mouthX, mouthY + openH * 1.15, mouthX - mouthW, mouthY);
      ctx.closePath();

      ctx.fillStyle = rgbString(currentRGB, 0.35);
      ctx.fill();
      ctx.lineWidth = 3.0;
      ctx.strokeStyle = "#FFFFFF";
      ctx.shadowColor = rgbString(currentRGB, 0.95);
      ctx.shadowBlur = 12;
      ctx.stroke();
    } else if (currentState === "listening") {
      const arcOpen = 3.5 + level * 13;
      ctx.beginPath();
      ctx.ellipse(mouthX, mouthY, 13 + level * 11, arcOpen, 0, 0, Math.PI * 2);
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 3.0;
      ctx.shadowColor = rgbString(currentRGB, 0.9);
      ctx.shadowBlur = 12;
      ctx.stroke();
    } else if (currentState === "thinking") {
      // Subtle contemplative curve
      ctx.beginPath();
      for (let i = -16; i <= 16; i += 2) {
        const wy = mouthY + Math.sin(i * 0.26 + t * 6.5) * 3.0;
        if (i === -16) ctx.moveTo(mouthX + i, wy);
        else ctx.lineTo(mouthX + i, wy);
      }
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 3.0;
      ctx.lineCap = "round";
      ctx.stroke();
    } else if (currentState === "happy") {
      // Bright radiant smile
      ctx.beginPath();
      ctx.arc(mouthX, mouthY - 7, 19, 0.16 * Math.PI, 0.84 * Math.PI);
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 3.6;
      ctx.lineCap = "round";
      ctx.shadowColor = rgbString(currentRGB, 0.95);
      ctx.shadowBlur = 14;
      ctx.stroke();
    } else if (currentState === "error") {
      // Soft sympathetic downward curve
      ctx.beginPath();
      ctx.arc(mouthX, mouthY + 12, 15, 1.22 * Math.PI, 1.78 * Math.PI);
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 3.2;
      ctx.lineCap = "round";
      ctx.stroke();
    } else {
      // Idle serene minimal smile
      ctx.beginPath();
      ctx.arc(mouthX, mouthY - 5, 16, 0.22 * Math.PI, 0.78 * Math.PI);
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 3.2;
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
