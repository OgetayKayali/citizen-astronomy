(() => {
  const figure = document.querySelector(".transit[data-points]");
  if (!figure) return;
  const seconds = time => {
    const [h, m, s] = time.split(":").map(Number);
    return h * 3600 + m * 60 + s;
  };
  const points = JSON.parse(figure.dataset.points).map(([time, flux, fit]) =>
    ({ time, t: seconds(time), flux, fit, residual: flux - fit }));
  const deepest = points.reduce((best, p, i) => p.fit < points[best].fit ? i : best, 0);
  const start = points[0].t;
  const span = points.at(-1).t - start;
  const description = figure.querySelector("img").alt;
  figure.innerHTML = `
    <output for="exposure"><span>Measured <b></b></span>
      <span>Fit <b class="model"></b></span><span>Residual <b></b></span></output>
    <canvas role="img"></canvas>
    <input id="exposure" type="range" min="1" max="${points.length}" value="${deepest + 1}" aria-label="Exposure">
    <figcaption><span></span><button type="button">Deepest fit</button></figcaption>`;
  const canvas = figure.querySelector("canvas");
  canvas.setAttribute("aria-label", description);
  const ctx = canvas.getContext("2d");
  const slider = figure.querySelector("input");
  const [measured, fitted, residual] = figure.querySelectorAll("output b");
  const label = figure.querySelector("figcaption span");
  const left = 40;
  const right = 9;
  function draw() {
    const p = points[slider.value - 1];
    label.textContent = `Frame ${slider.value} of ${points.length} · ${p.time} UTC`;
    slider.setAttribute("aria-valuetext", label.textContent);
    measured.textContent = p.flux.toFixed(5);
    fitted.textContent = p.fit.toFixed(5);
    residual.textContent = (p.residual > 0 ? "+" : "") + p.residual.toFixed(5);
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width) return;
    const scale = window.devicePixelRatio || 1;
    canvas.width = width * scale;
    canvas.height = height * scale;
    ctx.scale(scale, scale);
    const x = t => left + (t - start) / span * (width - left - right);
    const y = flux => 16 + (1.08 - flux) / .19 * (height - 121);
    const zero = height - 51;
    const r = diff => zero - diff * 285;
    function line(x1, y1, x2, y2, color) {
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.strokeStyle = color;
      ctx.stroke();
    }
    function dot(cx, cy, size, color) {
      ctx.beginPath();
      ctx.arc(cx, cy, size, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.fillStyle = "#ccdce5";
    ctx.font = "12px Segoe UI, sans-serif";
    for (const level of [1.05, 1, .95, .90]) {
      ctx.fillText(level.toFixed(2), 2, y(level) + 4);
      line(left, y(level), width - right, y(level), level === 1 ? "#6f889d" : "#324658");
    }
    ctx.fillText("Residual", 2, zero - 31);
    ctx.fillText("0", 19, zero + 4);
    line(left, zero, width - right, zero, "#879aad");
    ctx.textAlign = "center";
    for (let h = 3; h <= 8; h += width < 370 ? 2 : 1) {
      ctx.fillText(`0${h}:00`, x(h * 3600), height - 5);
    }
    for (const q of points) {
      dot(x(q.t), y(q.flux), 1.85, "#8ae3d7b5");
      dot(x(q.t), r(q.residual), 1.55, "#8ae3d7b5");
    }
    line(x(p.t), 9, x(p.t), zero + 25, "#dce8ec88");
    ctx.beginPath();
    points.forEach(q => ctx.lineTo(x(q.t), y(q.fit)));
    ctx.strokeStyle = "#ffbd78";
    ctx.lineWidth = 2.5;
    ctx.stroke();
    dot(x(p.t), y(p.fit), 4, "#ffbd78");
    for (const cy of [y(p.flux), r(p.residual)]) {
      dot(x(p.t), cy, 6, "#0a1824");
      dot(x(p.t), cy, 4, "white");
    }
  }
  slider.addEventListener("input", draw);
  figure.querySelector("button").addEventListener("click", () => {
    slider.value = deepest + 1;
    draw();
  });
  function pick(event) {
    const offset = event.clientX - canvas.getBoundingClientRect().left - left;
    const t = start + span * offset / (canvas.clientWidth - left - right);
    const distance = p => Math.abs(p.t - t);
    slider.value = points.reduce((best, p, i) => distance(p) < distance(points[best]) ? i : best, 0) + 1;
    draw();
  }
  canvas.addEventListener("pointerdown", pick);
  canvas.addEventListener("pointermove", event => { if (event.buttons === 1) pick(event); });
  new ResizeObserver(draw).observe(canvas);
  draw();
})();
