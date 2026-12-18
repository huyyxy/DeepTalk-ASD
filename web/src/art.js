function drawWaves(g, phase) {
  g.clearRect(0, 0, 1600, 900);
  const grad = g.createLinearGradient(0, 0, 1600, 0);
  grad.addColorStop(0, "rgba(16, 185, 129, 0.44)");
  grad.addColorStop(0.28, "rgba(5, 150, 105, 0.30)");
  grad.addColorStop(0.52, "rgba(45, 212, 191, 0.14)");
  grad.addColorStop(0.78, "rgba(52, 211, 153, 0.36)");
  grad.addColorStop(1, "rgba(110, 231, 183, 0.46)");
  g.strokeStyle = grad;
  g.lineWidth = 1.25;
  for (let i = 0; i < 44; i++) {
    g.beginPath();
    for (let x = 0; x <= 1600; x += 6) {
      const f = x / 1600;
      const y =
        652 +
        Math.sin(10.5 * f + i * 0.034 + phase) * 86 +
        Math.sin(f * 16.5 + i * 0.068 - phase * 0.65) * 48 +
        1.7 * i +
        Math.sin(6.5 * f + phase * 0.4) * i * 0.9;
      if (x === 0) g.moveTo(x, y);
      else g.lineTo(x, y);
    }
    g.stroke();
  }
}

export function drawRollingBars(canvas, levels, speechFlags, head) {
  if (!canvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(160, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(44, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const g = canvas.getContext("2d");
  g.clearRect(0, 0, w, h);

  const mid = h / 2;
  const n = levels.length;
  const padX = 4 * dpr;
  const usableW = w - padX * 2;
  const slot = usableW / n;
  const barW = Math.max(1.5 * dpr, slot * 0.58);
  const radius = Math.min(barW / 2, 2 * dpr);
  const minH = Math.max(2 * dpr, h * 0.06);
  const maxH = h * 0.86;

  g.strokeStyle = "rgba(148, 163, 184, 0.12)";
  g.lineWidth = Math.max(1, dpr * 0.75);
  g.beginPath();
  g.moveTo(padX, mid);
  g.lineTo(w - padX, mid);
  g.stroke();

  for (let i = 0; i < n; i++) {
    const idx = (head + i) % n;
    const v = levels[idx];
    const voiced = speechFlags[idx] === 1;
    const x = padX + i * slot + (slot - barW) / 2;
    const recency = 0.42 + 0.58 * (i / (n - 1));
    if (v <= 0.005) {
      g.fillStyle = "rgba(148, 163, 184, 0.16)";
      const bh = minH;
      g.beginPath();
      g.roundRect(x, mid - bh / 2, barW, bh, radius);
      g.fill();
    } else {
      const bh = minH + v * (maxH - minH);
      const alpha = Math.min(1, (0.38 + v * 0.62) * recency);
      const rgb = voiced ? "52, 211, 153" : "94, 234, 212";
      g.fillStyle = `rgba(${rgb}, ${(voiced ? alpha : alpha * 0.65).toFixed(3)})`;
      g.beginPath();
      g.roundRect(x, mid - bh / 2, barW, bh, radius);
      g.fill();
    }
  }
}

export function paintStandbyWaves() {
  const c = document.getElementById("art");
  if (!c) return;
  const g = c.getContext("2d");
  c.width = 1600;
  c.height = 900;
  drawWaves(g, 0);

  if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
  const welcome = document.getElementById("welcome");
  let phase = 0;
  let last = performance.now();
  function tick(now) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    if (welcome && !welcome.hidden && !document.hidden) {
      phase += dt * 0.35;
      drawWaves(g, phase);
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
