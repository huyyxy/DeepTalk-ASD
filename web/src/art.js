export function drawRollingBars(canvas, levels, speechFlags, head) {
  if (!canvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(160, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(38, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const g = canvas.getContext("2d");
  g.clearRect(0, 0, w, h);

  const mid = h / 2;
  const n = levels.length;
  const padX = 5 * dpr;
  const usableW = w - padX * 2;
  const slot = usableW / n;
  const barW = Math.max(1.5 * dpr, slot * 0.56);
  const radius = Math.min(barW / 2, 2 * dpr);
  const minH = Math.max(2 * dpr, h * 0.08);
  const maxH = h * 0.82;

  g.strokeStyle = "rgba(148, 163, 184, 0.28)";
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
    const recency = 0.45 + 0.55 * (i / (n - 1));
    if (v <= 0.005) {
      g.fillStyle = "rgba(148, 163, 184, 0.28)";
      const bh = minH;
      g.beginPath();
      g.roundRect(x, mid - bh / 2, barW, bh, radius);
      g.fill();
    } else {
      const bh = minH + v * (maxH - minH);
      const alpha = Math.min(1, (0.45 + v * 0.55) * recency);
      g.fillStyle = voiced
        ? `rgba(5, 150, 105, ${alpha.toFixed(3)})`
        : `rgba(100, 116, 139, ${(alpha * 0.65).toFixed(3)})`;
      g.beginPath();
      g.roundRect(x, mid - bh / 2, barW, bh, radius);
      g.fill();
    }
  }
}
