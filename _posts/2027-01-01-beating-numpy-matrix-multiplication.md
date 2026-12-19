---
layout: post
title: "Beating NumPy Matrix Multiplication"
date: 2027-01-01
categories: ML
topic: Software Engineering
description: "Get in we are beating NumPy"
---

NumPy is fast, but we can go faster. NumPy uses an optimized library called BLAS and LAPACK. These originally were written in FORTRAN but today
in NumPy they get used in optimized C libs. There are different flavor of BLAS like OpenBLAS, BLIS, Intel MKL and others.

They are well optimized and even some of the assembly code was hand modified to make it even more performant. If NumPy is so optimized calling these
libraries then is there any hope to beat out their matrix multiplication? Let's take it for a ride and try.

## Matrix Multiplication

Matrix multiplication of an `NxN` matrix is `O(n^3)`. This means its pretty slow in the worst case which is way its been so optimized for modern hardware.
There are technically better algorithms used for matrix multiplication that can get as low as `O(n^2.371339)` but due to stability and modern hardware optimizations its better to stick with the traditional approach.

<div id="matmul-complexity-demo" style="max-width:900px;margin:1rem auto;padding:0.9rem;border:1px solid #444;border-radius:10px;">
  <canvas id="matmul-complexity-canvas" width="880" height="420" style="width:100%;height:auto;display:block;border-radius:6px;background:#10161d;"></canvas>
  <div style="margin-top:0.6rem;display:flex;gap:0.9rem;flex-wrap:wrap;align-items:center;font-size:0.85rem;">
    <label style="display:flex;gap:0.35rem;align-items:center;">N
      <input id="matmul-complexity-n" type="range" min="2" max="8" step="1" value="5" style="width:120px;">
      <span id="matmul-complexity-n-val" style="min-width:1.2em;">5</span>
    </label>
    <button id="matmul-complexity-pause" type="button" style="padding:0.25rem 0.6rem;border:1px solid #4db0ff;border-radius:4px;background:transparent;color:#4db0ff;cursor:pointer;">pause</button>
  </div>
</div>

<script>
(() => {
  const canvas = document.getElementById('matmul-complexity-canvas');
  const nInput = document.getElementById('matmul-complexity-n');
  const nLabel = document.getElementById('matmul-complexity-n-val');
  const pauseBtn = document.getElementById('matmul-complexity-pause');
  if (!canvas || !nInput || !nLabel || !pauseBtn) return;

  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const COL = {
    bg: '#10161d',
    a: '#4db0ff',
    b: '#ffb74d',
    c: '#7bd88f',
    cur: '#ffd54f',
    text: '#aaa',
    bright: '#e6edf3',
    grid: 'rgba(210,210,210,0.16)',
    axis: 'rgba(210,210,210,0.4)'
  };

  let n = Number(nInput.value);
  let done = 0;      // multiply-adds completed in this pass (0..n^3)
  let acc = 0;       // milliseconds toward the next multiply-add
  let last = 0;
  let paused = false;

  function text(str, x, y, color, size = 13, weight = 400, align = 'left', family = 'sans-serif') {
    ctx.fillStyle = color;
    ctx.font = `${weight} ${size}px ${family}`;
    ctx.textAlign = align;
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(str, x, y);
  }

  function paintCell(gx, gy, row, col, cell, fill, stroke) {
    const pad = Math.max(1, Math.floor(cell * 0.09));
    const x = gx + col * cell + pad;
    const y = gy + row * cell + pad;
    const w = cell - 2 * pad;
    const h = cell - 2 * pad;
    ctx.fillStyle = fill;
    ctx.fillRect(x, y, w, h);
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, w - 2, h - 2);
    }
  }

  function drawMatrices(i, j, k, completedCells, currentCell, partial) {
    const leftX = 22, leftW = 516;
    const gap = 18;
    const cell = Math.min(28, Math.floor((leftW - 2 * gap) / (3 * n)));
    const grid = cell * n;
    const totalWidth = 3 * grid + 2 * gap;
    const startX = leftX + Math.max(0, Math.floor((leftW - totalWidth) / 2));
    const top = 72;
    const ax = startX;
    const bx = ax + grid + gap;
    const cx = bx + grid + gap;

    text('A', ax, 54, COL.a, 15, 700);
    text('B', bx, 54, COL.b, 15, 700);
    text('C = A · B', cx, 54, COL.c, 15, 700);

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        // A: highlight the active row i, with A[i,k] brightest.
        let fillA = 'rgba(77,176,255,0.10)';
        let strokeA = null;
        if (r === i) fillA = 'rgba(77,176,255,0.32)';
        if (r === i && c === k) { fillA = COL.a; strokeA = '#e6edf3'; }
        paintCell(ax, top, r, c, cell, fillA, strokeA);

        // B: highlight the active column j, with B[k,j] brightest.
        let fillB = 'rgba(255,183,77,0.10)';
        let strokeB = null;
        if (c === j) fillB = 'rgba(255,183,77,0.32)';
        if (r === k && c === j) { fillB = COL.b; strokeB = '#e6edf3'; }
        paintCell(bx, top, r, c, cell, fillB, strokeB);

        // C: fill cells as their inner product finishes.
        const linear = r * n + c;
        let fillC = 'rgba(123,216,143,0.10)';
        let strokeC = null;
        if (linear < completedCells) {
          fillC = COL.c;
        } else if (linear === currentCell && currentCell >= 0) {
          fillC = `rgba(123,216,143,${(0.22 + 0.65 * partial).toFixed(3)})`;
          strokeC = COL.cur;
        }
        paintCell(cx, top, r, c, cell, fillC, strokeC);
      }
    }
  }

  function drawTextBlock(i, j, k, total) {
    const nx = n * n;
    text('C[i][j] += A[i][k] * B[k][j]', 32, 262, '#9aa7b4', 14, 600, 'left', 'monospace');
    text(`C[${i}][${j}] += A[${i}][${k}] * B[${k}][${j}]`, 32, 288, COL.cur, 15, 700, 'left', 'monospace');
    text(`multiply-adds: ${done} / ${total}  (N³ = ${n}³ = ${total})`, 32, 322, COL.bright, 13, 600, 'left', 'monospace');
    text(`output cells: ${nx}  (N² = ${n}²)   ·   each cell needs N = ${n} multiply-adds`, 32, 346, COL.text, 13, 400, 'left', 'monospace');

    // Progress bar for the current pass.
    const barX = 32, barY = 362, barW = 496, barH = 8;
    ctx.fillStyle = 'rgba(210,210,210,0.12)';
    ctx.fillRect(barX, barY, barW, barH);
    ctx.fillStyle = COL.a;
    ctx.fillRect(barX, barY, barW * (done / total), barH);

    text('Every one of the N² output cells runs the inner k loop N times, so the total work is N² × N = N³.', 32, 400, '#8899a6', 12);
  }

  function drawChart() {
    const chartX = 600, chartY = 80, chartW = 240, chartH = 200;
    const maxN = 8, maxOps = maxN * maxN * maxN;

    text('operations vs N', chartX, 56, COL.bright, 14, 600);

    // Axes and horizontal grid lines.
    ctx.strokeStyle = COL.grid;
    ctx.lineWidth = 1;
    for (const v of [0, 256, 512]) {
      const y = chartY + chartH * (1 - v / maxOps);
      ctx.beginPath();
      ctx.moveTo(chartX, y);
      ctx.lineTo(chartX + chartW, y);
      ctx.stroke();
      text(String(v), chartX - 8, y + 4, COL.text, 11, 400, 'right', 'monospace');
    }
    ctx.strokeStyle = COL.axis;
    ctx.beginPath();
    ctx.moveTo(chartX, chartY);
    ctx.lineTo(chartX, chartY + chartH);
    ctx.lineTo(chartX + chartW, chartY + chartH);
    ctx.stroke();

    for (const v of [0, 2, 4, 6, 8]) {
      const x = chartX + chartW * (v / maxN);
      text(String(v), x, chartY + chartH + 18, COL.text, 11, 400, 'center', 'monospace');
    }
    text('N', chartX + chartW + 14, chartY + chartH + 4, COL.text, 12, 600, 'left', 'monospace');

    function plot(fn, color, width) {
      ctx.beginPath();
      for (let s = 0; s <= 120; s++) {
        const nv = maxN * s / 120;
        const x = chartX + chartW * (nv / maxN);
        const y = chartY + chartH * (1 - fn(nv) / maxOps);
        if (s === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    }

    plot(v => v * v, COL.b, 2);
    plot(v => v * v * v, COL.a, 2.5);

    // Current N marker.
    const xN = chartX + chartW * (n / maxN);
    const yCubed = chartY + chartH * (1 - (n * n * n) / maxOps);
    const ySquared = chartY + chartH * (1 - (n * n) / maxOps);

    ctx.strokeStyle = 'rgba(255,213,79,0.45)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(xN, chartY);
    ctx.lineTo(xN, chartY + chartH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = COL.b;
    ctx.beginPath();
    ctx.arc(xN, ySquared, 4.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = COL.a;
    ctx.beginPath();
    ctx.arc(xN, yCubed, 4.5, 0, Math.PI * 2);
    ctx.fill();

    const align = n >= 6 ? 'right' : 'left';
    const dx = align === 'right' ? -10 : 10;
    text(`N³ = ${n * n * n}`, xN + dx, yCubed - 8, COL.a, 12, 700, align, 'monospace');
    text(`N² = ${n * n}`, xN + dx, ySquared + 18, COL.b, 12, 700, align, 'monospace');

    // Legend.
    ctx.fillStyle = COL.a;
    ctx.fillRect(chartX, 318, 16, 3);
    text('N³ multiply-adds', chartX + 24, 322, COL.text, 12);

    ctx.fillStyle = COL.b;
    ctx.fillRect(chartX, 342, 16, 3);
    text('N² output cells', chartX + 24, 346, COL.text, 12);
  }

  function draw() {
    const total = n * n * n;
    const atEnd = done >= total;
    const idx = atEnd ? total - 1 : done;
    const k = idx % n;
    const j = Math.floor(idx / n) % n;
    const i = Math.floor(idx / (n * n));
    const completedCells = Math.min(n * n, Math.floor(done / n));
    const currentCell = atEnd ? -1 : Math.floor(done / n);
    const partial = (done % n) / n;

    ctx.fillStyle = COL.bg;
    ctx.fillRect(0, 0, W, H);

    drawMatrices(i, j, k, completedCells, currentCell, partial);
    drawTextBlock(i, j, k, total);
    drawChart();
  }

  function setN(value) {
    n = value;
    nLabel.textContent = String(n);
    done = 0;
    acc = 0;
    draw();
  }

  nInput.addEventListener('input', () => setN(Number(nInput.value)));
  pauseBtn.addEventListener('click', () => {
    paused = !paused;
    pauseBtn.textContent = paused ? 'play' : 'pause';
  });

  function frame(ts) {
    if (!last) last = ts;
    const dt = Math.min(100, ts - last);
    last = ts;
    if (!paused) {
      const total = n * n * n;
      const stepMs = Math.max(8, 6000 / total);
      acc += dt;
      while (acc >= stepMs) {
        acc -= stepMs;
        done += 1;
        if (done > total) done = 0;
      }
      draw();
    }
    requestAnimationFrame(frame);
  }

  draw();
  requestAnimationFrame(frame);
})();
</script>

## Benchmarking NumPy

To make this benchmark fair we will be limiting NumPy to one thread and testing on a range of values.

```python
import os
import time

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

REPEATS = 5

rng = np.random.default_rng(12345)
print(f"numpy={np.__version__} dtype=float32 threads=1 repeats={REPEATS}")
for n in (1024, 2048, 4096, 8192):
    a = rng.standard_normal((n, n), dtype=np.float32)
    b = rng.standard_normal((n, n), dtype=np.float32)
    _ = a @ b  # warm up BLAS
    samples = []
    for repeat in range(REPEATS):
        start = time.perf_counter()
        c = a @ b
        samples.append(time.perf_counter() - start)
    samples.sort()
    median = samples[REPEATS // 2]
    print(f"N={n:<5} median_seconds={median:.6f} median_gflops={2 * n**3 / median / 1e9:.2f}")
```

Results on an Intel Core Ultra 9 285K (NumPy 2.3.4, OpenBLAS 0.3.30, float32, 1 thread pinned to core 3, one warm-up run plus median of 5 timed runs):

| N | Median time (s) | GFLOPS |
|---:|---:|---:|
| 1024 | 0.014482 | 148.29 |
| 2048 | 0.107986 | 159.09 |
| 4096 | 0.873380 | 157.36 |
| 8192 | 6.874747 | 159.93 |

Pretty good NumPy but we can beat this even if it kills us.

## Rev up the kernels

NumPy is built to work on all machines and hardware configurations. It's fast and in order to beat it we need to use our hardware in a more optimal way. All of these optimizations will be done for my CPU (Intel Core Ultra 9 285K)

Here are they ways we will beat NumPy:

- Tuning microkernel
- Tuning blocks to our specific cache
- Packing the data into a format that the kernel can use more efficiently
- Deferred C accumulation and prefetch
- Aligned page buffers

<style>
.mm-widget { max-width:1040px; margin:1rem auto; border:1px solid #444; border-radius:10px; padding:0.9rem; background:rgba(16,22,29,0.35); }
.mm-widget .mm-layout { display:grid; grid-template-columns:minmax(0, 1fr) minmax(0, 1fr); grid-template-areas:"code anim" "code controls"; column-gap:0.9rem; row-gap:0.7rem; align-items:start; }
.mm-widget .mm-code-col { grid-area:code; min-width:0; display:flex; flex-direction:column; align-self:stretch; }
.mm-widget .mm-anim-col { grid-area:anim; min-width:0; }
.mm-widget .mm-controls-col { grid-area:controls; min-width:0; }
.mm-widget .mm-pane-label { font-size:0.8rem; color:#8899a6; margin-bottom:0.4rem; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
.mm-widget .mm-code-box { position:relative; flex:1 1 auto; min-height:264px; overflow:auto; background:#0c1117; border:1px solid #2a3440; border-radius:6px; padding:0.5rem 0; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:10.5px; line-height:1.42; }
.mm-widget .mm-line { display:flex; gap:0.55rem; padding:0 0.55rem; white-space:pre-wrap; border-left:3px solid transparent; color:#c9d4df; }
.mm-widget .mm-line.mm-active { background:rgba(255,213,79,0.14); border-left-color:#ffd54f; color:#f4f7fa; }
.mm-widget .mm-num { color:#4f5b68; text-align:right; min-width:2.4em; flex:0 0 auto; user-select:none; }
.mm-widget .mm-src { white-space:pre-wrap; overflow-wrap:anywhere; min-width:0; }
.mm-widget .mm-btn { padding:0.25rem 0.6rem; border:1px solid #4db0ff; border-radius:4px; background:transparent; color:#4db0ff; cursor:pointer; font-size:0.82rem; }
.mm-widget .mm-btn:hover { background:rgba(77,176,255,0.12); }
.mm-widget .mm-btn:disabled { opacity:0.35; cursor:default; }
.mm-widget .mm-code-toggle { display:none; }
.mm-widget .mm-controls-row { display:flex; gap:0.5rem; flex-wrap:wrap; align-items:center; font-size:0.85rem; }
.mm-widget .mm-progress-track { margin-top:0.45rem; height:4px; background:rgba(210,210,210,0.12); border-radius:2px; overflow:hidden; }
.mm-widget .mm-progress-fill { height:100%; width:0%; background:#4db0ff; }
.mm-widget .mm-desc { margin-top:0.75rem; }
.mm-widget .mm-touch-hint { display:none; color:#8899a6; font-size:0.78rem; }
.mm-widget.mm-single .mm-prev, .mm-widget.mm-single .mm-next { display:none; }
.mm-widget.mm-single .mm-progress-track { display:none; }
.mm-widget.mm-single .mm-touch-hint { display:none !important; }
@media screen and (max-width: 720px) {
  .mm-widget { padding:0.65rem; }
  .mm-widget .mm-layout { grid-template-columns:minmax(0, 1fr); grid-template-areas:"anim" "controls" "code"; row-gap:0.65rem; }
  .mm-widget .mm-code-col { display:none; }
  .mm-widget .mm-layout.mm-code-open .mm-code-col { display:flex; }
  .mm-widget .mm-code-box { flex:none; min-height:0; max-height:340px; }
  .mm-widget .mm-code-toggle { display:inline-block; }
  .mm-widget .mm-btn { min-height:38px; font-size:0.9rem; padding:0.35rem 0.75rem; }
  .mm-widget .mm-touch-hint { display:inline; }
}
</style>

### Tuning microkernel

> _Your explanation here._

<div class="mm-widget mm-single" data-steps="0">
  <div class="mm-layout">
    <div class="mm-code-col">
      <div class="mm-pane-label mm-code-label"></div>
      <div class="mm-code-box"></div>
    </div>
    <div class="mm-anim-col">
      <div class="mm-pane-label">animation</div>
      <canvas class="mm-canvas" width="540" height="500" style="width:100%;height:auto;display:block;border-radius:6px;background:#10161d;touch-action:pan-y;"></canvas>
    </div>
    <div class="mm-controls-col">
      <div class="mm-controls-row">
        <button class="mm-btn mm-prev" type="button">◀ prev</button>
        <button class="mm-btn mm-pause" type="button">pause</button>
        <button class="mm-btn mm-next" type="button">next ▶</button>
        <button class="mm-btn mm-replay" type="button">replay</button>
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe the animation to change step</span>
      </div>
      <div class="mm-progress-track"><div class="mm-progress-fill"></div></div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### Blocking loops and packing

> _Your explanation here._

<div class="mm-widget" data-steps="1,2,3">
  <div class="mm-layout">
    <div class="mm-code-col">
      <div class="mm-pane-label mm-code-label"></div>
      <div class="mm-code-box"></div>
    </div>
    <div class="mm-anim-col">
      <div class="mm-pane-label">animation</div>
      <canvas class="mm-canvas" width="540" height="500" style="width:100%;height:auto;display:block;border-radius:6px;background:#10161d;touch-action:pan-y;"></canvas>
    </div>
    <div class="mm-controls-col">
      <div class="mm-controls-row">
        <button class="mm-btn mm-prev" type="button">◀ prev</button>
        <button class="mm-btn mm-pause" type="button">pause</button>
        <button class="mm-btn mm-next" type="button">next ▶</button>
        <button class="mm-btn mm-replay" type="button">replay</button>
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe the animation to change step</span>
      </div>
      <div class="mm-progress-track"><div class="mm-progress-fill"></div></div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### Kernel setup: counters, pointers, prefetch, and zeroing

> _Your explanation here._

<div class="mm-widget" data-steps="4,5,6,7">
  <div class="mm-layout">
    <div class="mm-code-col">
      <div class="mm-pane-label mm-code-label"></div>
      <div class="mm-code-box"></div>
    </div>
    <div class="mm-anim-col">
      <div class="mm-pane-label">animation</div>
      <canvas class="mm-canvas" width="540" height="500" style="width:100%;height:auto;display:block;border-radius:6px;background:#10161d;touch-action:pan-y;"></canvas>
    </div>
    <div class="mm-controls-col">
      <div class="mm-controls-row">
        <button class="mm-btn mm-prev" type="button">◀ prev</button>
        <button class="mm-btn mm-pause" type="button">pause</button>
        <button class="mm-btn mm-next" type="button">next ▶</button>
        <button class="mm-btn mm-replay" type="button">replay</button>
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe the animation to change step</span>
      </div>
      <div class="mm-progress-track"><div class="mm-progress-fill"></div></div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### The unrolled K loop and remainder

> _Your explanation here._

<div class="mm-widget" data-steps="8,13">
  <div class="mm-layout">
    <div class="mm-code-col">
      <div class="mm-pane-label mm-code-label"></div>
      <div class="mm-code-box"></div>
    </div>
    <div class="mm-anim-col">
      <div class="mm-pane-label">animation</div>
      <canvas class="mm-canvas" width="540" height="500" style="width:100%;height:auto;display:block;border-radius:6px;background:#10161d;touch-action:pan-y;"></canvas>
    </div>
    <div class="mm-controls-col">
      <div class="mm-controls-row">
        <button class="mm-btn mm-prev" type="button">◀ prev</button>
        <button class="mm-btn mm-pause" type="button">pause</button>
        <button class="mm-btn mm-next" type="button">next ▶</button>
        <button class="mm-btn mm-replay" type="button">replay</button>
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe the animation to change step</span>
      </div>
      <div class="mm-progress-track"><div class="mm-progress-fill"></div></div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### FMA_STEP: twelve FMAs per k

> _Your explanation here._

<div class="mm-widget" data-steps="9,10,11,12">
  <div class="mm-layout">
    <div class="mm-code-col">
      <div class="mm-pane-label mm-code-label"></div>
      <div class="mm-code-box"></div>
    </div>
    <div class="mm-anim-col">
      <div class="mm-pane-label">animation</div>
      <canvas class="mm-canvas" width="540" height="500" style="width:100%;height:auto;display:block;border-radius:6px;background:#10161d;touch-action:pan-y;"></canvas>
    </div>
    <div class="mm-controls-col">
      <div class="mm-controls-row">
        <button class="mm-btn mm-prev" type="button">◀ prev</button>
        <button class="mm-btn mm-pause" type="button">pause</button>
        <button class="mm-btn mm-next" type="button">next ▶</button>
        <button class="mm-btn mm-replay" type="button">replay</button>
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe the animation to change step</span>
      </div>
      <div class="mm-progress-track"><div class="mm-progress-fill"></div></div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### Epilogue: writing or accumulating into C

> _Your explanation here._

<div class="mm-widget" data-steps="14,15,16">
  <div class="mm-layout">
    <div class="mm-code-col">
      <div class="mm-pane-label mm-code-label"></div>
      <div class="mm-code-box"></div>
    </div>
    <div class="mm-anim-col">
      <div class="mm-pane-label">animation</div>
      <canvas class="mm-canvas" width="540" height="500" style="width:100%;height:auto;display:block;border-radius:6px;background:#10161d;touch-action:pan-y;"></canvas>
    </div>
    <div class="mm-controls-col">
      <div class="mm-controls-row">
        <button class="mm-btn mm-prev" type="button">◀ prev</button>
        <button class="mm-btn mm-pause" type="button">pause</button>
        <button class="mm-btn mm-next" type="button">next ▶</button>
        <button class="mm-btn mm-replay" type="button">replay</button>
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe the animation to change step</span>
      </div>
      <div class="mm-progress-track"><div class="mm-progress-fill"></div></div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### Why this is fast

> _Your explanation here._

<div class="mm-widget mm-single" data-steps="17">
  <div class="mm-layout">
    <div class="mm-code-col">
      <div class="mm-pane-label mm-code-label"></div>
      <div class="mm-code-box"></div>
    </div>
    <div class="mm-anim-col">
      <div class="mm-pane-label">animation</div>
      <canvas class="mm-canvas" width="540" height="500" style="width:100%;height:auto;display:block;border-radius:6px;background:#10161d;touch-action:pan-y;"></canvas>
    </div>
    <div class="mm-controls-col">
      <div class="mm-controls-row">
        <button class="mm-btn mm-prev" type="button">◀ prev</button>
        <button class="mm-btn mm-pause" type="button">pause</button>
        <button class="mm-btn mm-next" type="button">next ▶</button>
        <button class="mm-btn mm-replay" type="button">replay</button>
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe the animation to change step</span>
      </div>
      <div class="mm-progress-track"><div class="mm-progress-fill"></div></div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

<script>
(() => {
  // Exact source lines extracted from matmul.cpp.
  const SRC_SEGMENTS = [[24, ["// Tuned for Intel Core Ultra 9 285K (48 KB L1d, 3 MB private L2/P-core, 36 MB L3).", "// 4-loop design (jc -> pc -> ir -> jr):", "// - packed_a (6 x KC = 6 KB) stays resident in 48 KB L1d.", "// - packed_b (KC x NC = 2 MB) stays resident in 3 MB L2 across all rows of A.", "constexpr std::size_t MR = 6;", "constexpr std::size_t NR = 16;", "constexpr std::size_t KC = 256;", "constexpr std::size_t NC = 2048;", "", "// +64 floats of padding allow software-pipelined loads in the last K iteration.", "alignas(64) static float packed_a[MR * KC + 64];", "alignas(64) static float packed_b[KC * NC + 64];"]], [100, ["#define FMA_STEP(AOFF, BOFF) \\", "    \"vbroadcastss \" #AOFF \"+0(%[pa]), %%ymm2\\n\\t\" \\", "    \"vbroadcastss \" #AOFF \"+4(%[pa]), %%ymm3\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm2, %%ymm4\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm2, %%ymm5\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm3, %%ymm6\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm3, %%ymm7\\n\\t\" \\", "    \"vbroadcastss \" #AOFF \"+8(%[pa]), %%ymm2\\n\\t\" \\", "    \"vbroadcastss \" #AOFF \"+12(%[pa]), %%ymm3\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm2, %%ymm8\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm2, %%ymm9\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm3, %%ymm10\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm3, %%ymm11\\n\\t\" \\", "    \"vbroadcastss \" #AOFF \"+16(%[pa]), %%ymm2\\n\\t\" \\", "    \"vbroadcastss \" #AOFF \"+20(%[pa]), %%ymm3\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm2, %%ymm12\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm2, %%ymm13\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm3, %%ymm14\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm3, %%ymm15\\n\\t\" \\", "    \"vmovaps \" #BOFF \"(%[pb]), %%ymm0\\n\\t\" \\", "    \"vmovaps \" #BOFF \"+32(%[pb]), %%ymm1\\n\\t\"", "", "#define KERNEL_BODY \\", "    \"vmovaps (%[pb]), %%ymm0\\n\\t\" \\", "    \"vmovaps 32(%[pb]), %%ymm1\\n\\t\" \\", "    \"lea (%[ldc], %[ldc], 2), %%rax\\n\\t\" \\", "    \"lea (%[c], %%rax, 1), %%rdx\\n\\t\" \\", "    \"prefetcht0 (%[c])\\n\\t\" \\", "    \"prefetcht0 (%[c], %[ldc], 1)\\n\\t\" \\", "    \"prefetcht0 (%[c], %[ldc], 2)\\n\\t\" \\", "    \"prefetcht0 (%%rdx)\\n\\t\" \\", "    \"prefetcht0 (%%rdx, %[ldc], 1)\\n\\t\" \\", "    \"prefetcht0 (%%rdx, %[ldc], 2)\\n\\t\" \\", "    \"vxorps %%ymm4, %%ymm4, %%ymm4\\n\\t\" \\", "    \"vxorps %%ymm5, %%ymm5, %%ymm5\\n\\t\" \\", "    \"vxorps %%ymm6, %%ymm6, %%ymm6\\n\\t\" \\", "    \"vxorps %%ymm7, %%ymm7, %%ymm7\\n\\t\" \\", "    \"vxorps %%ymm8, %%ymm8, %%ymm8\\n\\t\" \\", "    \"vxorps %%ymm9, %%ymm9, %%ymm9\\n\\t\" \\", "    \"vxorps %%ymm10, %%ymm10, %%ymm10\\n\\t\" \\", "    \"vxorps %%ymm11, %%ymm11, %%ymm11\\n\\t\" \\", "    \"vxorps %%ymm12, %%ymm12, %%ymm12\\n\\t\" \\", "    \"vxorps %%ymm13, %%ymm13, %%ymm13\\n\\t\" \\", "    \"vxorps %%ymm14, %%ymm14, %%ymm14\\n\\t\" \\", "    \"vxorps %%ymm15, %%ymm15, %%ymm15\\n\\t\" \\", "    \"test %[ki], %[ki]\\n\\t\" \\", "    \"jz 2f\\n\\t\" \\", "    \".p2align 4\\n\\t\" \\", "    \"1:\\n\\t\" \\", "    FMA_STEP(0, 64) \\", "    FMA_STEP(24, 128) \\", "    FMA_STEP(48, 192) \\", "    FMA_STEP(72, 256) \\", "    \"add $96, %[pa]\\n\\t\" \\", "    \"add $256, %[pb]\\n\\t\" \\", "    \"dec %[ki]\\n\\t\" \\", "    \"jne 1b\\n\\t\" \\", "    \"2:\\n\\t\" \\", "    \"test %[kl], %[kl]\\n\\t\" \\", "    \"jz 4f\\n\\t\" \\", "    \"3:\\n\\t\" \\", "    FMA_STEP(0, 64) \\", "    \"add $24, %[pa]\\n\\t\" \\", "    \"add $64, %[pb]\\n\\t\" \\", "    \"dec %[kl]\\n\\t\" \\", "    \"jne 3b\\n\\t\" \\", "    \"4:\\n\\t\"", "", "// 6x16 AVX2+FMA microkernel: prefetches C before K loop and accumulates after K loop", "// so the FMA pipeline never stalls waiting on L3/DRAM loads of C.", "template <bool FirstK>", "static inline void microkernel_6x16(const float *pa, const float *pb,", "                                    float *c, std::size_t kc, std::size_t ldc_bytes) {", "    std::size_t k_iter = kc / 4;", "    std::size_t k_left = kc % 4;", "    if constexpr (FirstK) {", "        __asm__ __volatile__(", "            KERNEL_BODY", "            \"vmovups %%ymm4, (%[c])\\n\\t\"", "            \"vmovups %%ymm5, 32(%[c])\\n\\t\"", "            \"vmovups %%ymm6, (%[c], %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm7, 32(%[c], %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm8, (%[c], %[ldc], 2)\\n\\t\"", "            \"vmovups %%ymm9, 32(%[c], %[ldc], 2)\\n\\t\"", "            \"vmovups %%ymm10, (%%rdx)\\n\\t\"", "            \"vmovups %%ymm11, 32(%%rdx)\\n\\t\"", "            \"vmovups %%ymm12, (%%rdx, %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm13, 32(%%rdx, %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm14, (%%rdx, %[ldc], 2)\\n\\t\"", "            \"vmovups %%ymm15, 32(%%rdx, %[ldc], 2)\\n\\t\"", "            : [pa] \"+r\"(pa), [pb] \"+r\"(pb), [ki] \"+r\"(k_iter), [kl] \"+r\"(k_left)", "            : [c] \"r\"(c), [ldc] \"r\"(ldc_bytes)", "            : \"rax\", \"rdx\", \"cc\", \"memory\",", "              \"ymm0\", \"ymm1\", \"ymm2\", \"ymm3\", \"ymm4\", \"ymm5\", \"ymm6\", \"ymm7\",", "              \"ymm8\", \"ymm9\", \"ymm10\", \"ymm11\", \"ymm12\", \"ymm13\", \"ymm14\", \"ymm15\"", "        );", "    } else {", "        __asm__ __volatile__(", "            KERNEL_BODY", "            \"vaddps (%[c]), %%ymm4, %%ymm4\\n\\t\"", "            \"vaddps 32(%[c]), %%ymm5, %%ymm5\\n\\t\"", "            \"vmovups %%ymm4, (%[c])\\n\\t\"", "            \"vmovups %%ymm5, 32(%[c])\\n\\t\"", "            \"vaddps (%[c], %[ldc], 1), %%ymm6, %%ymm6\\n\\t\"", "            \"vaddps 32(%[c], %[ldc], 1), %%ymm7, %%ymm7\\n\\t\"", "            \"vmovups %%ymm6, (%[c], %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm7, 32(%[c], %[ldc], 1)\\n\\t\"", "            \"vaddps (%[c], %[ldc], 2), %%ymm8, %%ymm8\\n\\t\"", "            \"vaddps 32(%[c], %[ldc], 2), %%ymm9, %%ymm9\\n\\t\"", "            \"vmovups %%ymm8, (%[c], %[ldc], 2)\\n\\t\"", "            \"vmovups %%ymm9, 32(%[c], %[ldc], 2)\\n\\t\"", "            \"vaddps (%%rdx), %%ymm10, %%ymm10\\n\\t\"", "            \"vaddps 32(%%rdx), %%ymm11, %%ymm11\\n\\t\"", "            \"vmovups %%ymm10, (%%rdx)\\n\\t\"", "            \"vmovups %%ymm11, 32(%%rdx)\\n\\t\"", "            \"vaddps (%%rdx, %[ldc], 1), %%ymm12, %%ymm12\\n\\t\"", "            \"vaddps 32(%%rdx, %[ldc], 1), %%ymm13, %%ymm13\\n\\t\"", "            \"vmovups %%ymm12, (%%rdx, %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm13, 32(%%rdx, %[ldc], 1)\\n\\t\"", "            \"vaddps (%%rdx, %[ldc], 2), %%ymm14, %%ymm14\\n\\t\"", "            \"vaddps 32(%%rdx, %[ldc], 2), %%ymm15, %%ymm15\\n\\t\"", "            \"vmovups %%ymm14, (%%rdx, %[ldc], 2)\\n\\t\"", "            \"vmovups %%ymm15, 32(%%rdx, %[ldc], 2)\\n\\t\"", "            : [pa] \"+r\"(pa), [pb] \"+r\"(pb), [ki] \"+r\"(k_iter), [kl] \"+r\"(k_left)", "            : [c] \"r\"(c), [ldc] \"r\"(ldc_bytes)", "            : \"rax\", \"rdx\", \"cc\", \"memory\",", "              \"ymm0\", \"ymm1\", \"ymm2\", \"ymm3\", \"ymm4\", \"ymm5\", \"ymm6\", \"ymm7\",", "              \"ymm8\", \"ymm9\", \"ymm10\", \"ymm11\", \"ymm12\", \"ymm13\", \"ymm14\", \"ymm15\"", "        );", "    }", "}", "", "void matmul(const float *a, const float *b, float *c, std::size_t n) {", "    alignas(64) float edge_c[MR * NR];", "    const std::size_t ldc_bytes = n * sizeof(float);", "", "    for (std::size_t jc = 0; jc < n; jc += NC) {", "        const std::size_t nc = std::min(NC, n - jc);", "", "        for (std::size_t pc = 0; pc < n; pc += KC) {", "            const std::size_t kc = std::min(KC, n - pc);", "            const bool first_k = (pc == 0);", "            pack_b(&b[pc * n + jc], packed_b, kc, nc, n);", "", "            for (std::size_t ir = 0; ir < n; ir += MR) {", "                const std::size_t mr = std::min(MR, n - ir);", "                pack_a_panel(&a[ir * n + pc], packed_a, mr, kc, n);", "", "                for (std::size_t jr = 0; jr < nc; jr += NR) {", "                    const std::size_t nr = std::min(NR, nc - jr);", "                    float *cp = &c[ir * n + jc + jr];", "", "                    if (mr == MR && nr == NR) {", "                        if (first_k) {", "                            microkernel_6x16<true>(packed_a, &packed_b[jr * kc], cp, kc, ldc_bytes);", "                        } else {", "                            microkernel_6x16<false>(packed_a, &packed_b[jr * kc], cp, kc, ldc_bytes);", "                        }", "                    } else {", "                        if (!first_k) {", "                            for (std::size_t r = 0; r < mr; ++r)", "                                std::copy_n(cp + r * n, nr, edge_c + r * NR);", "                        }", "                        if (first_k) {", "                            microkernel_6x16<true>(packed_a, &packed_b[jr * kc], edge_c, kc, NR * sizeof(float));", "                        } else {", "                            microkernel_6x16<false>(packed_a, &packed_b[jr * kc], edge_c, kc, NR * sizeof(float));", "                        }", "                        for (std::size_t r = 0; r < mr; ++r)", "                            std::copy_n(edge_c + r * NR, nr, cp + r * n);", "                    }", "                }", "            }", "        }", "    }", "}"]]];
  const SRC = new Map();
  for (const [start, lines] of SRC_SEGMENTS) {
    lines.forEach((line, i) => SRC.set(start + i, line));
  }
  const srcLine = n => SRC.has(n) ? SRC.get(n) : '';

  const W = 540, H = 500;
  let ctx = null;
  let FONT_SCALE = 1;
  const COL = {
    bg: '#10161d', a: '#4db0ff', b: '#ffb74d', c: '#7bd88f', cur: '#ffd54f',
    text: '#aaa', bright: '#e6edf3', dim: 'rgba(210,210,210,0.16)'
  };
  const TX = 96, TY = 172, CP = 24, RP = 25, HG = 8;

  function text(str, x, y, color, size = 12, weight = 400, align = 'left', family = 'monospace') {
    ctx.fillStyle = color;
    ctx.font = `${weight} ${(size * FONT_SCALE).toFixed(2)}px ${family}`;
    ctx.textAlign = align;
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(str, x, y);
  }

  function wrapText(str, x, y, maxW, lineH, color, size = 11, weight = 400) {
    const scaledSize = size * FONT_SCALE;
    const scaledLineH = lineH * Math.min(1.35, Math.max(1, FONT_SCALE));
    ctx.fillStyle = color;
    ctx.font = `${weight} ${scaledSize.toFixed(2)}px sans-serif`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    const words = String(str).split(' ');
    let line = '';
    let yy = y;
    for (const word of words) {
      const test = line ? line + ' ' + word : word;
      if (ctx.measureText(test).width > maxW && line) {
        ctx.fillText(line, x, yy);
        yy += scaledLineH;
        line = word;
      } else {
        line = test;
      }
    }
    if (line) ctx.fillText(line, x, yy);
    return yy;
  }

  function box(x, y, w, h, fill, stroke, lw = 1) {
    ctx.fillStyle = fill;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lw;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
  }

  function arrow(x1, y1, x2, y2, color, lw = 2) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const s = 7;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - s * Math.cos(ang - 0.45), y2 - s * Math.sin(ang - 0.45));
    ctx.lineTo(x2 - s * Math.cos(ang + 0.45), y2 - s * Math.sin(ang + 0.45));
    ctx.closePath();
    ctx.fill();
  }

  function dot(x, y, r, color) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  function drawCTile(tx, ty, fillFn, activeIdx = -1, labelColor) {
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 16; c++) {
        const half = c >= 8 ? 1 : 0;
        const idx = r * 2 + half;
        const x = tx + c * 24 + (c >= 8 ? 8 : 0);
        const y = ty + r * 25;
        ctx.fillStyle = fillFn(r, half, idx, c);
        ctx.fillRect(x, y, 22, 22);
      }
    }
    for (let r = 0; r < 6; r++) {
      for (let half = 0; half < 2; half++) {
        const idx = r * 2 + half;
        const x0 = tx + half * 192 + (half ? 8 : 0);
        const y = ty + r * 25;
        text(`ymm${4 + idx}`, x0 + 95, y + 15, idx === activeIdx ? '#10161d' : (labelColor || 'rgba(230,237,243,0.85)'), 9, 700, 'center');
      }
    }
  }

  function drawRegBox(x, y, w, h, label, content, color, active) {
    box(x, y, w, h, active ? 'rgba(255,255,255,0.06)' : 'rgba(210,210,210,0.03)', active ? color : 'rgba(210,210,210,0.16)', active ? 2 : 1);
    text(label, x + 8, y + 17, active ? color : '#8899a6', 11, 700);
    text(content, x + 8, y + 34, active ? '#e6edf3' : '#9aa7b4', 10, 500);
  }

  function colX(c, tx) { return tx + c * CP + (c >= 8 ? HG : 0); }

  // ---------- Scenes ----------

  function sceneTile(t) {
    text('One 6 × 16 tile of C = 96 outputs', 20, 28, COL.bright, 14, 600, 'left', 'sans-serif');
    const tx = 96, ty = 104;
    drawCTile(tx, ty, () => 'rgba(123,216,143,0.34)');
    text('16 columns  (NR = 16)', tx + 196, 90, COL.b, 11, 600, 'center', 'sans-serif');
    text('6 rows (MR = 6)', 20, 290, COL.a, 11, 600, 'left', 'sans-serif');
    ctx.strokeStyle = 'rgba(123,216,143,0.55)';
    ctx.lineWidth = 1;
    ctx.strokeRect(tx - 4.5, ty - 4.5, 400, 158);
    text('12 YMM × 8 floats = 96 floats per tile', 20, 330, '#9fb0c0', 11.5);
    text('Each row = 2 registers: cols 0–7 and 8–15', 20, 360, '#9fb0c0', 11.5);
    text('ymm4–ymm15 are the 12 accumulators', 20, 390, COL.cur, 11.5, 600);
  }

  function sceneBlocking(t) {
    text('matmul blocks and packs for one 6 × 16 microkernel tile', 20, 28, COL.bright, 13, 600, 'left', 'sans-serif');
    const phase = Math.floor((t % 6) / 2);
    const packB = phase === 0, packA = phase === 1, kern = phase === 2;

    box(20, 58, 240, 136, packA ? 'rgba(77,176,255,0.16)' : 'rgba(77,176,255,0.05)', packA ? COL.a : 'rgba(77,176,255,0.45)', packA ? 2 : 1);
    text('packed_a', 34, 82, COL.a, 13, 700);
    text('6 × KC floats (6 × 256)', 34, 106, '#c9d4df', 10.5);
    text('= 6 KB  →  48 KB L1d', 34, 128, COL.a, 11, 600);
    text('pack_a_panel: 6 rows × kc', 34, 156, '#8899a6', 10);
    text('24 B per k step', 34, 174, '#8899a6', 10);

    box(280, 58, 240, 136, packB ? 'rgba(255,183,77,0.16)' : 'rgba(255,183,77,0.05)', packB ? COL.b : 'rgba(255,183,77,0.45)', packB ? 2 : 1);
    text('packed_b', 294, 82, COL.b, 13, 700);
    text('KC × NC floats (256 × 2048)', 294, 106, '#c9d4df', 10);
    text('= 2 MB  →  3 MB L2', 294, 128, COL.b, 11, 600);
    text('16-col panels', 294, 156, '#8899a6', 10);
    text('64 B per k step', 294, 174, '#8899a6', 10);

    box(150, 268, 240, 102, kern ? 'rgba(123,216,143,0.16)' : 'rgba(123,216,143,0.05)', kern ? COL.c : 'rgba(123,216,143,0.45)', kern ? 2 : 1);
    text('microkernel_6x16', 164, 292, COL.c, 12.5, 700);
    text('6 × 16 tile of C', 164, 316, '#c9d4df', 10.5);
    text('reads packed_a + packed_b', 164, 336, '#8899a6', 10);
    text('accumulates in ymm4–ymm15', 164, 354, '#8899a6', 10);

    arrow(140, 196, 214, 266, packA ? COL.a : 'rgba(77,176,255,0.35)', packA ? 2.5 : 1.5);
    arrow(400, 196, 326, 266, packB ? COL.b : 'rgba(255,183,77,0.35)', packB ? 2.5 : 1.5);

    const lines = [
      'jc → pc: pack_b once per panel, reused by every ir',
      'ir: pack_a per 6-row strip (6 KB, stays in L1d)',
      'jr: microkernel on each 16-col strip of packed_b'
    ];
    lines.forEach((s, i) => text(s, 20, 410 + i * 26, i === phase ? COL.cur : '#9fb0c0', 10.5, i === phase ? 600 : 400));
  }

  function sceneTiles(t) {
    text('C is processed one 6 × 16 tile at a time', 20, 28, COL.bright, 13, 600, 'left', 'sans-serif');
    const cols = 8, rows = 5, tw = 48, th = 32, gap = 6, gx = 32, gy = 62;
    const seq = Math.floor(t * 2) % (cols * rows);
    const activeRow = Math.floor(seq / cols), activeCol = seq % cols;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = gx + c * (tw + gap), y = gy + r * (th + gap);
        const active = r === activeRow && c === activeCol;
        box(x, y, tw, th, active ? 'rgba(255,213,79,0.22)' : 'rgba(123,216,143,0.1)', active ? COL.cur : 'rgba(123,216,143,0.35)', active ? 2 : 1);
        if (active) text('6×16', x + tw / 2, y + 20, COL.cur, 10, 700, 'center');
      }
    }
    text('rows = ir, cols = jr', 20, 268, '#8899a6', 10);

    text('microkernel_6x16(packed_a, &packed_b[jr*kc], cp, kc, ldc)', 20, 296, COL.cur, 10.5, 600);
    const lines = [
      'full tile: kernel reads/writes C directly at cp',
      'edge tile: copy rows to edge_c, run full 6×16 kernel',
      'caller always hands the kernel a full 6×16 tile'
    ];
    lines.forEach((s, i) => text(s, 20, 334 + i * 30, '#9fb0c0', 11));
  }

  function sceneCounters(t) {
    text('Splitting kc into full groups of 4 and a remainder', 20, 28, COL.bright, 13, 600, 'left', 'sans-serif');
    const barX = 30, barY = 86, barW = 480, barH = 44, segs = 64, sw = barW / segs;
    const activeSeg = Math.floor(t * 8) % segs;
    for (let i = 0; i < segs; i++) {
      ctx.fillStyle = i === activeSeg ? COL.cur : (i % 2 === 0 ? 'rgba(77,176,255,0.55)' : 'rgba(77,176,255,0.35)');
      ctx.fillRect(barX + i * sw + 0.5, barY, sw - 1, barH);
    }
    ctx.strokeStyle = 'rgba(210,210,210,0.35)';
    ctx.lineWidth = 1;
    ctx.strokeRect(barX + 0.5, barY + 0.5, barW - 1, barH - 1);
    text('1 segment = 1 k · 64 groups of 4 k-steps', barX, barY + 66, COL.a, 10.5, 600);
    text('k_iter = kc / 4 = 64 (main unrolled loop)', barX, barY + 90, '#c9d4df', 10.5);

    box(30, 206, 220, 74, 'rgba(123,216,143,0.08)', 'rgba(123,216,143,0.4)');
    text('k_left = kc % 4', 44, 232, COL.c, 11.5, 700);
    text('= 0 for KC = 256', 44, 252, '#c9d4df', 10.5);
    text('runs one FMA_STEP at a time', 44, 270, '#8899a6', 9.5);

    box(270, 206, 240, 74, 'rgba(255,183,77,0.08)', 'rgba(255,183,77,0.4)');
    text('FirstK = (pc == 0)', 284, 232, COL.b, 11.5, 700);
    text('true → overwrite C', 284, 252, '#c9d4df', 10.5);
    text('false → add into C', 284, 270, '#8899a6', 9.5);

    wrapText('FMA_STEP handles one k: 24 B of packed_a and 64 B of packed_b.', 20, 326, 500, 20, '#9fb0c0', 11);
    wrapText('KC = 256 guarantees a multiple of 4 for full blocks.', 20, 372, 500, 20, '#8899a6', 10.5);
  }

  function sceneRows(t) {
    text('KERNEL_BODY: first B loads and row pointers', 20, 24, COL.bright, 12.5, 600, 'left', 'sans-serif');
    text('ymm0/ymm1 ← B first row (cols 0–7, 8–15)', 20, 46, '#8899a6', 10);
    const bx = 74, by = 58;
    for (let c = 0; c < 16; c++) {
      const half = c >= 8 ? 1 : 0;
      ctx.fillStyle = half === 0 ? 'rgba(255,183,77,0.55)' : 'rgba(255,183,77,0.35)';
      ctx.fillRect(bx + c * 24 + (c >= 8 ? 8 : 0), by, 22, 24);
    }
    text('ymm0', bx + 96, by + 42, COL.b, 10.5, 600, 'center');
    text('ymm1', bx + 296, by + 42, COL.b, 10.5, 600, 'center');

    const pulse = Math.floor(t * 2) % 6;
    const rows = [
      ['row 0', 'c + 0·ldc', 'base c'],
      ['row 1', 'c + 1·ldc', 'base c'],
      ['row 2', 'c + 2·ldc', 'base c'],
      ['row 3', 'rdx + 0·ldc', 'base rdx'],
      ['row 4', 'rdx + 1·ldc', 'base rdx'],
      ['row 5', 'rdx + 2·ldc', 'base rdx']
    ];
    rows.forEach((r, i) => {
      const y = 118 + i * 42;
      const active = i === pulse;
      const inRdx = i >= 3;
      box(118, y, 286, 30, active ? 'rgba(123,216,143,0.18)' : (inRdx ? 'rgba(255,183,77,0.08)' : 'rgba(77,176,255,0.08)'), active ? COL.cur : 'rgba(210,210,210,0.22)', active ? 2 : 1);
      text(r[0], 28, y + 20, i < 3 ? COL.a : COL.b, 10.5, 700);
      text(r[1], 132, y + 20, '#dbe5ef', 11, 600);
      text(r[2], 298, y + 20, '#8d9aa8', 9.5);
    });
    text('lea (%[ldc], %[ldc], 2), %rax  → rax = 3·ldc', 20, 408, '#c9d4df', 10.5);
    text('lea (%[c], %rax, 1), %rdx      → rdx = c + 3·ldc', 20, 432, '#c9d4df', 10.5);
    text('rows 0–2 use base c · rows 3–5 use base rdx', 20, 464, '#8899a6', 10);
  }

  function scenePrefetch(t) {
    text('Prefetch all six C rows before the K loop', 20, 28, COL.bright, 13, 600, 'left', 'sans-serif');
    for (let r = 0; r < 6; r++) {
      const y = 74 + r * 34;
      box(30, y, 200, 24, 'rgba(123,216,143,0.1)', 'rgba(123,216,143,0.35)');
      text(`C row ${r}`, 42, y + 16, COL.c, 11, 600);
      const ph = (t * 0.8 + r * 0.13) % 1;
      const x = 230 + ph * 190;
      arrow(230, y + 12, 420, y + 12, 'rgba(255,213,79,0.25)', 1);
      dot(x, y + 12, 4, COL.cur);
    }
    ['L3', 'L2', 'L1d'].forEach((label, i) => {
      box(426, 74 + i * 74, 84, 54, 'rgba(77,176,255,0.08)', 'rgba(77,176,255,0.4)');
      text(label, 468, 96 + i * 74, COL.a, 12, 700, 'center');
      text(i === 2 ? '6 rows warm' : 'toward core', 468, 114 + i * 74, '#8899a6', 9.5, 400, 'center');
    });
    text('prefetcht0 issues one request per C row (6 total)', 20, 358, COL.cur, 11.5, 600);
    wrapText('C is not read or written during the K loop. By the time the epilogue needs it, the tile is already in cache, so the FMA pipeline never stalls on C.', 20, 390, 500, 22, '#9fb0c0', 10.5);
  }

  function sceneZero(t) {
    text('vxorps clears all 12 accumulators to 0.0f', 20, 28, COL.bright, 13, 600, 'left', 'sans-serif');
    const tx = 96, ty = 88;
    const activeIdx = Math.floor(t * 4) % 12;
    drawCTile(tx, ty, (r, half, idx) => idx === activeIdx ? 'rgba(255,213,79,0.3)' : 'rgba(123,216,143,0.13)', activeIdx);
    for (let r = 0; r < 6; r++) {
      for (let half = 0; half < 2; half++) {
        const idx = r * 2 + half;
        const x0 = tx + half * 192 + (half ? 8 : 0);
        const y = ty + r * 25;
        text('0.0', x0 + 95, y + 16, idx === activeIdx ? COL.cur : '#5f7a6c', 9.5, 500, 'center');
      }
    }
    text(`vxorps ymm${4 + activeIdx}, ymm${4 + activeIdx}, ymm${4 + activeIdx}`, 20, 330, COL.cur, 12, 600);
    wrapText('The K loop accumulates only into these registers. There are no C loads or stores inside the loop; C is only touched once, in the epilogue.', 20, 366, 490, 22, '#9fb0c0', 11.5);
  }

  function sceneFma(t, baseRow) {
    const CYC = 5.2, BCAST_END = 1.3, FMA_END = 4.1;
    const c = t % CYC;
    let activeRow = -1, activeBhalf = -1, activeReg = -1, activeSlot = -1;
    if (c < BCAST_END) {
      activeRow = baseRow + (c < 0.65 ? 0 : 1);
    } else if (c < FMA_END) {
      activeSlot = Math.min(3, Math.floor((c - BCAST_END) / 0.7));
      activeReg = (baseRow / 2) * 4 + activeSlot;
      activeRow = baseRow + (activeSlot >= 2 ? 1 : 0);
      activeBhalf = activeSlot % 2;
    }
    const doneSlots = c < BCAST_END ? 0 : (c >= FMA_END ? 4 : Math.min(4, Math.floor((c - BCAST_END) / 0.7)));

    text(`FMA_STEP rows ${baseRow}–${baseRow + 1}`, 20, 24, COL.bright, 13, 600, 'left', 'sans-serif');
    text(`k-step in progress`, 520, 24, '#8899a6', 10.5, 500, 'right', 'sans-serif');

    const bcastRow = c < BCAST_END ? activeRow : -1;
    drawRegBox(19, 38, 118, 46, 'ymm0', 'B cols 0–7', COL.b, activeBhalf === 0);
    drawRegBox(149, 38, 118, 46, 'ymm1', 'B cols 8–15', COL.b, activeBhalf === 1);
    drawRegBox(279, 38, 118, 46, 'ymm2', `A[${baseRow}, k]`, COL.a, (bcastRow === baseRow) || (c >= BCAST_END && c < FMA_END && activeSlot < 2));
    drawRegBox(409, 38, 118, 46, 'ymm3', `A[${baseRow + 1}, k]`, COL.a, (bcastRow === baseRow + 1) || (c >= BCAST_END && c < FMA_END && activeSlot >= 2));

    text('B row k', TX, 108, '#b58b52', 11, 500);
    for (let col = 0; col < 16; col++) {
      const half = col >= 8 ? 1 : 0;
      let fill = 'rgba(255,183,77,0.22)';
      if (activeBhalf === half) fill = COL.b;
      else if (activeBhalf !== -1) fill = 'rgba(255,183,77,0.2)';
      ctx.fillStyle = fill;
      ctx.fillRect(colX(col, TX), 116, 22, 24);
    }

    text('A[:, k]', 50, 160, '#6f9fc4', 11, 500);
    for (let r = 0; r < 6; r++) {
      let fill = 'rgba(77,176,255,0.12)';
      const inPair = r === baseRow || r === baseRow + 1;
      if (r === activeRow) fill = COL.a;
      else if (inPair) fill = 'rgba(77,176,255,0.36)';
      const y = TY + r * RP;
      ctx.fillStyle = fill;
      ctx.fillRect(46, y, 28, 22);
      text(String(r), 60, y + 15, r === activeRow ? '#0b1015' : '#9cc9ea', 10, 700, 'center');
    }

    drawCTile(TX, TY, (r, half, idx) => {
      const groupBase = (baseRow / 2) * 4;
      if (r < baseRow) return 'rgba(123,216,143,0.7)';
      if (r > baseRow + 1) return 'rgba(123,216,143,0.14)';
      const slot = (r === baseRow ? 0 : 2) + half;
      const globalIdx = groupBase + slot;
      if (globalIdx === activeReg) return COL.cur;
      if (slot < doneSlots) return 'rgba(123,216,143,0.7)';
      return 'rgba(123,216,143,0.2)';
    }, activeReg);

    if (c < BCAST_END) {
      for (let half = 0; half < 2; half++) {
        const x0 = TX + half * 192 + (half ? 8 : 0);
        const y = TY + baseRow * RP;
        ctx.strokeStyle = 'rgba(77,176,255,0.6)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x0 - 1.5, y - 1.5, 193, 25);
        ctx.strokeRect(x0 - 1.5, y + RP - 1.5, 193, 25);
      }
    }

    let asm, desc;
    if (c < BCAST_END) {
      const reg = activeRow === baseRow ? 2 : 3;
      asm = `vbroadcastss A[${activeRow}, k], ymm${reg}`;
      desc = `all 8 lanes = A[${activeRow}, k]`;
    } else if (c < FMA_END) {
      const dst = 4 + activeReg;
      const bReg = activeBhalf === 0 ? 0 : 1;
      const aReg = activeSlot >= 2 ? 3 : 2;
      const row = baseRow + (activeSlot >= 2 ? 1 : 0);
      const cols = activeBhalf === 0 ? '0–7' : '8–15';
      asm = `vfmadd231ps ymm${bReg}, ymm${aReg}, ymm${dst}`;
      desc = `ymm${dst} += ymm${bReg} × ymm${aReg}  →  C row ${row}, cols ${cols}`;
    } else {
      asm = 'FMA_STEP complete';
      desc = `rows ${baseRow}–${baseRow + 1} updated: 4 FMAs = 32 outputs`;
    }
    box(20, 334, 500, 54, 'rgba(255,255,255,0.03)', 'rgba(210,210,210,0.16)');
    text(asm, 32, 356, COL.cur, 13, 600);
    text(desc, 32, 376, '#aab4bf', 11, 400, 'left', 'sans-serif');

    text('Per row: 1 broadcast + 2 FMAs (2 halves) = 16 outputs', 20, 420, '#9fb0c0', 10.5);
    text('B stays in ymm0/ymm1 across all 6 rows: 2 loads per k', 20, 446, '#9fb0c0', 10.5);
  }

  function sceneUnroll(t) {
    text('One iteration = four FMA_STEP calls, then advance pa/pb', 20, 26, COL.bright, 12.5, 600, 'left', 'sans-serif');
    const active = Math.floor(t * 0.9) % 4;
    const offsets = [[0, 64], [24, 128], [48, 192], [72, 256]];

    text('packed_a (24 B)', 20, 62, COL.a, 10, 700);
    for (let i = 0; i < 4; i++) {
      const y = 92 + i * 38;
      box(20, y, 150, 30, i === active ? 'rgba(77,176,255,0.28)' : 'rgba(77,176,255,0.08)', i === active ? COL.a : 'rgba(77,176,255,0.35)', i === active ? 2 : 1);
      text(`A +${offsets[i][0]}..+${offsets[i][0] + 23}  (k+${i})`, 28, y + 20, i === active ? COL.bright : '#b8c6d4', 9.5);
    }

    text('packed_b (64 B)', 184, 62, COL.b, 10, 700);
    for (let i = 0; i < 4; i++) {
      const y = 92 + i * 38;
      box(184, y, 150, 30, i === active ? 'rgba(255,183,77,0.28)' : 'rgba(255,183,77,0.08)', i === active ? COL.b : 'rgba(255,183,77,0.35)', i === active ? 2 : 1);
      text(`BOFF = ${offsets[i][1]}`, 196, y + 20, i === active ? COL.bright : '#b8c6d4', 10);
    }
    box(184, 248, 150, 28, 'rgba(255,183,77,0.05)', 'rgba(255,183,77,0.25)');
    text('BOFF 256 = padding', 193, 266, '#a58a66', 8.5);

    text('FMA calls', 348, 62, COL.cur, 10, 700);
    for (let i = 0; i < 4; i++) {
      const y = 92 + i * 38;
      box(348, y, 172, 30, i === active ? 'rgba(255,213,79,0.2)' : 'rgba(210,210,210,0.03)', i === active ? COL.cur : 'rgba(210,210,210,0.16)', i === active ? 2 : 1);
      text(`FMA_STEP(${offsets[i][0]}, ${offsets[i][1]})`, 356, y + 20, i === active ? COL.cur : '#9aa7b4', 9.5, i === active ? 700 : 400);
    }

    text('add $96, %[pa]     # 4 × 24 B', 20, 326, '#c9d4df', 11);
    text('add $256, %[pb]    # 4 × 64 B', 20, 352, '#c9d4df', 11);
    text('dec %[ki]  ·  jne 1b', 20, 378, COL.cur, 11, 600);
    text('ki = kc / 4 = 64 iterations for KC = 256', 20, 412, '#8899a6', 10.5);
  }

  function sceneLookahead(t) {
    const c = t % 2.4;
    const half = c < 1.2 ? 0 : 1;
    text('FMA_STEP ends by loading the NEXT k’s B row', 20, 28, COL.bright, 13, 600, 'left', 'sans-serif');

    const rows = [
      ['B row k  (already in ymm0/ymm1)', 'rgba(255,183,77,0.22)', 70],
      ['B row k+1  (loaded by lookahead)', 'rgba(255,183,77,0.55)', 116],
      ['+64 floats padding (past the panel)', 'rgba(255,213,79,0.12)', 162]
    ];
    rows.forEach((r, i) => {
      box(56, r[2], 420, 32, r[1], i === 2 ? 'rgba(255,213,79,0.55)' : 'rgba(255,183,77,0.5)', i === 1 ? 2 : 1);
      text(r[0], 70, r[2] + 21, i === 1 ? COL.bright : '#b8a27e', 11, i === 1 ? 600 : 400);
    });
    text('...', 480, 160, '#8899a6', 12);

    const y = 236;
    const p1 = (t * 0.8) % 1;
    arrow(150, 148, 190, y, half === 0 ? COL.cur : 'rgba(255,213,79,0.35)', half === 0 ? 2 : 1);
    dot(150 + (190 - 150) * p1, 148 + (y - 148) * p1, 3.5, COL.cur);
    arrow(382, 148, 342, y, half === 1 ? COL.cur : 'rgba(255,213,79,0.35)', half === 1 ? 2 : 1);
    dot(382 + (342 - 382) * p1, 148 + (y - 148) * p1, 3.5, COL.cur);

    drawRegBox(120, y, 150, 50, 'ymm0', 'next B 0–7', COL.b, half === 0);
    drawRegBox(270, y, 150, 50, 'ymm1', 'next B 8–15', COL.b, half === 1);

    text('vmovaps BOFF(%[pb]), ymm0', 20, 332, COL.cur, 12, 600);
    text('vmovaps BOFF+32(%[pb]), ymm1', 20, 356, COL.cur, 12, 600);
    wrapText('The load is one step ahead of the FMAs. On the last k of a group, BOFF=256 points one row past the panel; the +64 floats of padding in packed_b make that read safe.', 20, 392, 490, 22, '#9fb0c0', 11.5);
  }

  function sceneRemainder(t) {
    text('After the unrolled loop, leftover k steps run one at a time', 20, 28, COL.bright, 13, 600, 'left', 'sans-serif');
    const active = Math.floor(t * 3) % 3;
    const barX = 30, barY = 74, barW = 300, barH = 42;
    for (let i = 0; i < 16; i++) {
      ctx.fillStyle = i % 2 === 0 ? 'rgba(77,176,255,0.5)' : 'rgba(77,176,255,0.32)';
      ctx.fillRect(barX + i * (barW / 16) + 0.5, barY, barW / 16 - 1, barH);
    }
    ctx.strokeStyle = 'rgba(210,210,210,0.3)';
    ctx.strokeRect(barX + 0.5, barY + 0.5, barW - 1, barH - 1);
    text('k_iter: 64 groups of 4 k (done)', barX, barY + 64, COL.a, 11, 600);

    for (let i = 0; i < 3; i++) {
      const x = 360 + i * 52;
      box(x, barY, 44, barH, i === active ? 'rgba(255,213,79,0.28)' : 'rgba(255,213,79,0.08)', i === active ? COL.cur : 'rgba(255,213,79,0.35)', i === active ? 2 : 1);
      text(`k${i}`, x + 22, barY + 26, i === active ? COL.cur : '#b8a27e', 11, 600, 'center');
    }
    text('k_left: 0–3 steps', 360, barY + 66, COL.cur, 10, 500);
    text('kc % 4', 360, barY + 84, '#8899a6', 9.5);

    text('3:', 36, 168, COL.cur, 11, 600);
    text('FMA_STEP(0, 64)', 60, 168, COL.cur, 11, 600);
    const lines = [
      'add $24, %[pa]      # one 6-float k step',
      'add $64, %[pb]      # one 16-float B row',
      'dec %[kl]  ·  jne 3b'
    ];
    lines.forEach((s, i) => text(s, 60, 196 + i * 26, '#c9d4df', 11.5));
    wrapText('KC = 256 is divisible by 4, so full K blocks skip this path. But the final block has kc = min(KC, n - pc), which can leave 1–3 steps for the remainder loop.', 20, 300, 490, 22, '#9fb0c0', 11.5);
  }

  function sceneStore(t) {
    text('pc == 0 (FirstK): store the 12 accumulators into C', 20, 28, COL.bright, 13, 600, 'left', 'sans-serif');
    const row = Math.floor(t * 3) % 6;
    for (let r = 0; r < 6; r++) {
      const y = 76 + r * 54;
      const active = r === row;
      for (let half = 0; half < 2; half++) {
        const x = 30 + half * 108;
        box(x, y, 102, 36, active ? 'rgba(255,213,79,0.2)' : 'rgba(123,216,143,0.14)', active ? COL.cur : 'rgba(123,216,143,0.4)', active ? 2 : 1);
        text(`ymm${4 + r * 2 + half}`, x + 51, y + 23, active ? COL.cur : '#bfe3cd', 10, 700, 'center');
      }
      arrow(244, y + 18, 306, y + 18, active ? COL.cur : 'rgba(123,216,143,0.35)', active ? 2.5 : 1);
      box(312, y, 200, 36, active ? 'rgba(123,216,143,0.22)' : 'rgba(123,216,143,0.08)', active ? COL.cur : 'rgba(123,216,143,0.35)', active ? 2 : 1);
      text(`C row ${r} ← 2 × 32 B`, 322, y + 23, active ? COL.bright : '#a9c9b3', 10, active ? 600 : 400);
      if (active) {
        const ph = (t * 3) % 1;
        dot(244 + 62 * ph, y + 18, 4, COL.cur);
      }
    }
    text('12 vmovups stores: 2 per row (32 B each)', 20, 424, COL.cur, 11, 600);
    wrapText('No C read at all: the 12 accumulator registers overwrite the old C tile. One store pair per row writes all 16 columns.', 20, 452, 500, 20, '#9fb0c0', 10.5);
  }

  function sceneAccum(t, addrLabel) {
    text('pc > 0: C = C + accumulators (deferred accumulation)', 20, 28, COL.bright, 13, 600, 'left', 'sans-serif');
    if (addrLabel) text(addrLabel, 20, 50, COL.cur, 10.5, 600);
    const ph = (t * 0.9) % 1;
    box(24, 88, 118, 78, 'rgba(255,183,77,0.1)', 'rgba(255,183,77,0.5)');
    text('C in memory', 83, 116, COL.b, 11.5, 700, 'center');
    text('old partial sum', 83, 136, '#8899a6', 10, 400, 'center');

    text('+', 166, 136, COL.bright, 26, 600, 'center', 'sans-serif');

    box(190, 88, 150, 78, 'rgba(123,216,143,0.12)', 'rgba(123,216,143,0.5)');
    text('ymm4–ymm15', 265, 116, COL.c, 11.5, 700, 'center');
    text('new accumulators', 265, 136, '#8899a6', 10, 400, 'center');

    arrow(344, 127, 400, 127, ph > 0.45 ? COL.cur : 'rgba(255,213,79,0.35)', 2);
    dot(344 + 54 * Math.min(1, ph * 1.8), 127, 4, COL.cur);

    box(404, 88, 116, 78, ph > 0.45 ? 'rgba(123,216,143,0.25)' : 'rgba(123,216,143,0.1)', ph > 0.45 ? COL.c : 'rgba(123,216,143,0.4)', ph > 0.45 ? 2 : 1);
    text('C in memory', 462, 116, COL.c, 11.5, 700, 'center');
    text('updated', 462, 136, '#8899a6', 10, 400, 'center');

    const lines = [
      'vaddps (%[c], ...), ymm4, ymm4',
      'vmovups ymm4, (%[c], ...)'
    ];
    lines.forEach((s, i) => text(s, 20, 212 + i * 26, COL.cur, 11, 600));
    wrapText('Repeated for all 12 accumulators across 6 rows: vaddps loads C + accumulator, vmovups stores it back.', 20, 266, 500, 20, '#9fb0c0', 10.5);

    const notes = [
      'Deferred: C touched once per KC block, not per k',
      'Prefetch hid C latency behind the K-loop math',
      'Each row = two 32-byte vectors (cols 0–7, 8–15)'
    ];
    notes.forEach((s, i) => text(s, 20, 332 + i * 30, '#9fb0c0', 10.5));
  }

  function sceneSummary(t) {
    text('What one 6 × 16 microkernel tile costs', 20, 28, COL.bright, 14, 600, 'left', 'sans-serif');
    const cards = [
      ['96 outputs', '6 rows × 16 cols = 12 YMM accumulators'],
      ['12 FMAs / k', '2 broadcasts + 2 B loads + 12 FMAs'],
      ['48 FMAs / iteration', '4 unrolled k steps per loop iteration'],
      ['24 cycles / k', '2 FMAs per cycle → FMA-port bound']
    ];
    const pulse = Math.floor(t * 2) % 4;
    cards.forEach((c, i) => {
      const x = i % 2 === 0 ? 26 : 280;
      const y = i < 2 ? 64 : 204;
      const active = i === pulse;
      box(x, y, 234, 112, active ? 'rgba(255,213,79,0.1)' : 'rgba(123,216,143,0.07)', active ? COL.cur : 'rgba(123,216,143,0.35)', active ? 2 : 1);
      text(c[0], x + 14, y + 38, active ? COL.cur : COL.c, 12.5, 700, 'left', 'sans-serif');
      wrapText(c[1], x + 14, y + 64, 206, 18, '#b4c0cc', 10.5);
    });
    text('KC = 256 → 64 × 48 = 3,072 vector FMAs per tile', 20, 362, COL.cur, 11, 600);
    text('= 24,576 multiply-adds = 49,152 FLOPs per tile', 20, 390, '#9fb0c0', 11);
    text('Reaches ~95–98% of the clock-limited AVX2 peak.', 20, 426, '#8899a6', 10.5);
  }

  // ---------- Walkthrough steps ----------

  const STEPS = [
    {
      title: 'Why a 6 × 16 tile?',
      range: [24, 35],
      active: [28, 29, 30, 31],
      explain: 'The microkernel computes one 6-row × 16-column tile of C at a time: 96 floats. Each YMM register holds 8 floats, so 16 columns = 2 registers per row and 6 rows = 12 accumulator registers ymm4–ymm15. MR, NR, KC and NC are constants chosen for this CPU (48 KB L1d, 3 MB L2 per P-core).',
      draw: sceneTile
    },
    {
      title: 'Outer loops: block and pack',
      range: [232, 246],
      active: [236, 239, 242, 244, 246],
      explain: 'matmul walks C in 6 × 16 tiles. For each jc/pc block it packs a kc × nc panel of B once (packed_b, 2 MB → fits L2), then for each 6-row strip ir it packs a 6 × kc panel of A (packed_a, 6 KB → fits L1d) before handing off to the kernel.',
      draw: sceneBlocking
    },
    {
      title: 'Inner jr loop: one tile per call',
      range: [248, 257],
      active: [250, 254, 256],
      explain: 'For each 16-column strip of packed_b, microkernel_6x16 updates the 6 × 16 tile of C at cp. packed_b is indexed by jr * kc so each call reads its own packed B panel.',
      draw: sceneTiles
    },
    {
      title: 'Edge tiles: still call a full 6 × 16 kernel',
      range: [258, 270],
      active: [259, 261, 263, 264, 266, 269],
      explain: 'If the tile is partial (mr < 6 or nr < 16), the existing C rows are copied into edge_c, the kernel still runs on a full 6 × 16 tile, and the nr valid columns are copied back. This keeps the asm free of edge checks.',
      draw: sceneTiles
    },
    {
      title: 'Kernel setup: counters',
      range: [170, 175],
      active: [173, 174, 175],
      explain: 'kc is split into k_iter = kc / 4 full groups of four k-steps (the unrolled main loop) and k_left = kc % 4 leftover k-steps handled at the end. FirstK is true only for pc == 0, when C has no previous partial sum.',
      draw: sceneCounters
    },
    {
      title: 'Load first B pair and row pointers',
      range: [122, 126],
      active: [123, 124, 125, 126],
      explain: 'Before the loop, ymm0 and ymm1 are loaded with B’s first row for cols 0–7 and 8–15. rdx = c + 3·ldc is computed with two lea instructions so rows 3–5 can use the same base + index addressing as rows 0–2 (x86 addressing cannot add two scaled registers).',
      draw: sceneRows
    },
    {
      title: 'Prefetch the six C rows',
      range: [127, 132],
      active: [127, 128, 129, 130, 131, 132],
      explain: 'prefetcht0 touches all six rows of the C tile before the K loop starts, warming them into L1/L2 while the FMAs run. C is not touched again until the epilogue, hiding its L3/DRAM latency.',
      draw: scenePrefetch
    },
    {
      title: 'Zero the 12 accumulators',
      range: [133, 144],
      active: [133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144],
      explain: 'vxorps clears ymm4–ymm15. Each register is an 8-float block of the 6 × 16 C tile, so the entire K loop accumulates into registers only: there are no C loads or stores inside the loop.',
      draw: sceneZero
    },
    {
      title: 'Unrolled K loop: four FMA_STEPs',
      range: [145, 156],
      active: [149, 150, 151, 152, 153, 154, 155, 156],
      explain: 'k_iter counts groups of four k-steps. Each FMA_STEP advances A by 24 bytes (6 floats/k) and B by 64 bytes (16 floats/k); the B offset is one row ahead (lookahead). After four steps pa += 96 bytes, pb += 256 bytes, and ki is decremented until zero.',
      draw: sceneUnroll
    },
    {
      title: 'FMA_STEP rows 0–1: broadcast A and 4 FMAs',
      range: [101, 106],
      active: [101, 102, 103, 104, 105, 106],
      highlight: t => {
        const c = t % 5.2;
        if (c < 0.65) return [101];
        if (c < 1.3) return [102];
        if (c < 4.1) return [103 + Math.min(3, Math.floor((c - 1.3) / 0.7))];
        return [103, 104, 105, 106];
      },
      explain: 'vbroadcastss copies A[0,k] and A[1,k] into all 8 lanes of ymm2/ymm3. Four FMAs multiply each against B’s two halves (ymm0 = cols 0–7, ymm1 = cols 8–15), updating accumulators ymm4–ymm7 for rows 0–1: 32 outputs in 4 instructions.',
      draw: t => sceneFma(t, 0)
    },
    {
      title: 'FMA_STEP rows 2–3',
      range: [107, 112],
      active: [107, 108, 109, 110, 111, 112],
      highlight: t => {
        const c = t % 5.2;
        if (c < 0.65) return [107];
        if (c < 1.3) return [108];
        if (c < 4.1) return [109 + Math.min(3, Math.floor((c - 1.3) / 0.7))];
        return [109, 110, 111, 112];
      },
      explain: 'A[2,k] and A[3,k] are broadcast to ymm2/ymm3, then four FMAs update ymm8–ymm11 for rows 2–3. The same B vectors ymm0/ymm1 are reused, so no extra B loads are needed.',
      draw: t => sceneFma(t, 2)
    },
    {
      title: 'FMA_STEP rows 4–5',
      range: [113, 118],
      active: [113, 114, 115, 116, 117, 118],
      highlight: t => {
        const c = t % 5.2;
        if (c < 0.65) return [113];
        if (c < 1.3) return [114];
        if (c < 4.1) return [115 + Math.min(3, Math.floor((c - 1.3) / 0.7))];
        return [115, 116, 117, 118];
      },
      explain: 'A[4,k] and A[5,k] are broadcast to ymm2/ymm3, and four FMAs update ymm12–ymm15 for rows 4–5. All 12 accumulators (96 outputs) are now updated for this k value.',
      draw: t => sceneFma(t, 4)
    },
    {
      title: 'Lookahead B load',
      range: [119, 120],
      active: [119, 120],
      highlight: t => [((t % 2.4) < 1.2) ? 119 : 120],
      explain: 'At the end of each FMA_STEP, the next k’s B row is loaded into ymm0/ymm1 so the next step starts with B ready. On the final step BOFF=256 reads one row past the panel; packed_b’s +64 floats of padding make that safe.',
      draw: sceneLookahead
    },
    {
      title: 'Remainder k loop',
      range: [157, 166],
      active: [158, 161, 162, 163, 164, 165],
      explain: 'If kc % 4 != 0, the leftover k_left steps (0–3 of them) run one FMA_STEP at a time. Each iteration advances pa by 24 bytes and pb by 64 bytes. KC = 256 is divisible by 4, but a tail block with kc = min(KC, n - pc) might not be.',
      draw: sceneRemainder
    },
    {
      title: 'Epilogue: FirstK overwrites C',
      range: [175, 189],
      active: [178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189],
      explain: 'When pc == 0, C has no old value to keep. The 12 accumulators are stored directly into C with 12 vmovups stores (two 32-byte stores per row), overwriting it; there is no C read at all.',
      draw: sceneStore
    },
    {
      title: 'Epilogue: add C for rows 0–2',
      range: [196, 210],
      active: [199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210],
      explain: 'For later pc blocks, rows 0–2 are addressed from %[c] using %[ldc] scales 0, 1, 2. Each accumulator does vaddps (C + ymm) then vmovups back to C: two 32-byte vectors per row.',
      draw: t => sceneAccum(t, 'rows 0–2: base %[c] + ldc scale 0, 1, 2')
    },
    {
      title: 'Epilogue: add C for rows 3–5 via rdx',
      range: [211, 222],
      active: [211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222],
      explain: 'Rows 3–5 use rdx = c + 3·ldc with the same ldc scales 0, 1, 2. C is read and written once per KC block, never inside the K loop, and the prefetch at kernel start hid its latency.',
      draw: t => sceneAccum(t, 'rows 3–5: base %rdx = %[c] + 3·ldc, ldc scale 0, 1, 2')
    },
    {
      title: 'Summary: why this is fast',
      range: [149, 156],
      active: [149, 150, 151, 152],
      explain: 'Per k-step the tile does 12 vector FMAs = 96 scalar multiply-adds = 192 FLOPs. Four k per unrolled iteration = 48 vector FMAs; KC = 256 gives 64 iterations = 3,072 vector FMAs per 6 × 16 tile. At 2 FMAs/cycle, the 12 FMAs per k are 24 cycles, so the kernel is FMA-port bound, not load bound.',
      draw: sceneSummary
    }
  ];

  // ---------- Widgets ----------

  const STEP_MS = 9000;
  const widgets = [];

  function activeLines(step, t) {
    return step.highlight ? step.highlight(t) : step.active;
  }

  function initWidget(el) {
    const stepList = (el.dataset.steps || '').split(',').map(v => parseInt(v, 10)).filter(v => !Number.isNaN(v) && STEPS[v]);
    if (!stepList.length) return;
    const q = sel => el.querySelector(sel);
    const canvas = q('.mm-canvas');
    const codeEl = q('.mm-code-box');
    const codeLabel = q('.mm-code-label');
    const prevBtn = q('.mm-prev');
    const pauseBtn = q('.mm-pause');
    const nextBtn = q('.mm-next');
    const replayBtn = q('.mm-replay');
    const codeToggle = q('.mm-code-toggle');
    const stepLabel = q('.mm-step-label');
    const progressEl = q('.mm-progress-fill');
    const titleEl = q('.mm-title');
    const explainEl = q('.mm-explain');
    const layoutEl = q('.mm-layout');
    if (!canvas || !codeEl || !codeLabel || !prevBtn || !pauseBtn || !nextBtn || !replayBtn) return;
    if (stepList.length === 1) el.classList.add('mm-single');

    const w = {
      el, canvas, ctx: canvas.getContext('2d'), codeEl, codeLabel, prevBtn, pauseBtn, nextBtn, replayBtn,
      codeToggle, stepLabel, progressEl, titleEl, explainEl, layoutEl,
      stepList, pos: 0, t: 0, last: 0, paused: false, codeOpen: false,
      lineEls: new Map(), lastActiveKey: '', visible: true
    };

    w.buildCode = function(step) {
      w.codeEl.innerHTML = '';
      w.lineEls.clear();
      w.lastActiveKey = '';
      const [start, end] = step.range;
      w.codeLabel.textContent = `matmul.cpp · lines ${start}–${end}`;
      let minIndent = Infinity;
      for (let n = start; n <= end; n++) {
        const text = srcLine(n);
        if (!text.trim()) continue;
        const indent = text.match(/^ */)[0].length;
        if (indent < minIndent) minIndent = indent;
      }
      if (!Number.isFinite(minIndent)) minIndent = 0;
      for (let n = start; n <= end; n++) {
        const row = document.createElement('div');
        row.className = 'mm-line';
        row.dataset.line = String(n);
        const num = document.createElement('span');
        num.className = 'mm-num';
        num.textContent = String(n);
        const txt = document.createElement('span');
        txt.className = 'mm-src';
        txt.textContent = srcLine(n).slice(minIndent);
        row.appendChild(num);
        row.appendChild(txt);
        w.codeEl.appendChild(row);
        w.lineEls.set(n, row);
      }
      w.codeEl.scrollTop = 0;
    };

    w.render = function() {
      const step = STEPS[w.stepList[w.pos]];
      const cw = (typeof w.canvas.clientWidth === 'number' && w.canvas.clientWidth > 0) ? w.canvas.clientWidth : W;
      ctx = w.ctx;
      FONT_SCALE = Math.min(1.3, Math.max(1, 465 / cw));
      ctx.fillStyle = COL.bg;
      ctx.fillRect(0, 0, W, H);
      step.draw(w.t);
      const lines = activeLines(step, w.t);
      const key = lines.join(',');
      if (key !== w.lastActiveKey) {
        w.lastActiveKey = key;
        for (const row of w.lineEls.values()) row.classList.remove('mm-active');
        let first = null;
        for (const ln of lines) {
          const row = w.lineEls.get(ln);
          if (row) {
            row.classList.add('mm-active');
            if (!first) first = row;
          }
        }
        if (first && w.codeEl && typeof first.offsetTop === 'number' && typeof w.codeEl.clientHeight === 'number') {
          const rel = first.offsetTop - w.codeEl.offsetTop;
          if (rel < w.codeEl.scrollTop + 12) w.codeEl.scrollTop = Math.max(0, rel - 24);
          else if (rel + 30 > w.codeEl.scrollTop + w.codeEl.clientHeight) w.codeEl.scrollTop = Math.max(0, rel - w.codeEl.clientHeight + 60);
        }
      }
      if (w.progressEl && w.progressEl.style) {
        w.progressEl.style.width = `${Math.min(100, (w.t * 1000 / STEP_MS) * 100)}%`;
      }
    };

    w.syncCodeToggle = function() {
      if (w.layoutEl && typeof w.layoutEl.classList.toggle === 'function') {
        w.layoutEl.classList.toggle('mm-code-open', w.codeOpen);
      }
      if (w.codeToggle) w.codeToggle.textContent = w.codeOpen ? 'hide code' : 'show code';
    };

    w.setStep = function(i) {
      const len = w.stepList.length;
      w.pos = ((i % len) + len) % len;
      w.t = 0;
      w.last = 0;
      const step = STEPS[w.stepList[w.pos]];
      w.buildCode(step);
      if (w.stepLabel) w.stepLabel.textContent = len > 1 ? `step ${w.pos + 1} / ${len}` : '';
      if (w.titleEl) w.titleEl.textContent = step.title;
      if (w.explainEl) w.explainEl.textContent = step.explain;
      w.render();
    };

    w.prevBtn.addEventListener('click', () => w.setStep(w.pos - 1));
    w.nextBtn.addEventListener('click', () => w.setStep(w.pos + 1));
    w.replayBtn.addEventListener('click', () => w.setStep(w.pos));
    w.pauseBtn.addEventListener('click', () => {
      w.paused = !w.paused;
      w.pauseBtn.textContent = w.paused ? 'play' : 'pause';
    });
    if (w.codeToggle && w.layoutEl) {
      w.codeToggle.addEventListener('click', () => {
        w.codeOpen = !w.codeOpen;
        w.syncCodeToggle();
      });
    }

    let touchStartX = null;
    w.canvas.addEventListener('touchstart', e => {
      if (e.touches && e.touches.length) touchStartX = e.touches[0].clientX;
    }, { passive: true });
    w.canvas.addEventListener('touchend', e => {
      if (touchStartX === null) return;
      const touch = e.changedTouches && e.changedTouches[0];
      if (!touch) { touchStartX = null; return; }
      const dx = touch.clientX - touchStartX;
      touchStartX = null;
      if (Math.abs(dx) > 40) w.setStep(w.pos + (dx < 0 ? 1 : -1));
    }, { passive: true });

    if (typeof IntersectionObserver === 'function') {
      const io = new IntersectionObserver(entries => {
        for (const entry of entries) w.visible = entry.isIntersecting;
      }, { threshold: 0.05 });
      io.observe(el);
    }

    w.setStep(0);
    widgets.push(w);
  }

  const widgetEls = document.querySelectorAll('.mm-widget');
  for (const el of widgetEls) initWidget(el);

  function frame(ts) {
    for (const w of widgets) {
      if (!w.last) w.last = ts;
      const dtMs = Math.min(80, ts - w.last);
      w.last = ts;
      if (w.paused || !w.visible) continue;
      w.t += dtMs / 1000;
      if (w.stepList.length > 1 && w.t * 1000 >= STEP_MS) {
        w.setStep(w.pos + 1);
      } else {
        w.render();
      }
    }
    requestAnimationFrame(frame);
  }
  if (widgets.length) requestAnimationFrame(frame);

  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('resize', () => { for (const w of widgets) w.render(); });
  }
})();
</script>
