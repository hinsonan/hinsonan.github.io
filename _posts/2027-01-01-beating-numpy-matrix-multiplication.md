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
- Deferred matrix C accumulation and prefetch
- Aligned page buffers

<style>
.mm-widget, .mm-figure { max-width:1040px; margin:1rem auto; border:1px solid #444; border-radius:10px; padding:0.9rem; background:rgba(16,22,29,0.35); }
.mm-figure svg { width:100%; height:auto; display:block; border-radius:6px; background:#10161d; }
.mm-figure .mm-figure-controls { display:flex; align-items:center; gap:0.6rem; flex-wrap:wrap; margin-top:0.7rem; }
.mm-figure .mm-btn { padding:0.25rem 0.6rem; border:1px solid #4db0ff; border-radius:4px; background:transparent; color:#4db0ff; cursor:pointer; font-size:0.82rem; }
.mm-figure .mm-btn:hover { background:rgba(77,176,255,0.12); }
.mm-figure .mm-figure-code-label { color:#8899a6; font-size:0.8rem; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
.mm-figure .mm-code-box { display:none; margin-top:0.55rem; max-height:420px; overflow:auto; background:#0c1117; border:1px solid #2a3440; border-radius:6px; padding:0.5rem 0; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:10.5px; line-height:1.42; }
.mm-figure.mm-code-open .mm-code-box { display:block; }
.mm-figure .mm-line { display:flex; gap:0.55rem; padding:0 0.55rem; white-space:pre-wrap; border-left:3px solid transparent; color:#c9d4df; }
.mm-figure .mm-num { color:#4f5b68; text-align:right; min-width:2.4em; flex:0 0 auto; user-select:none; }
.mm-figure .mm-src { white-space:pre-wrap; overflow-wrap:anywhere; min-width:0; }
.mm-widget .mm-layout { display:grid; grid-template-columns:minmax(0, 1fr) minmax(0, 1fr); grid-template-areas:"code anim" "code controls"; column-gap:0.9rem; row-gap:0.7rem; align-items:start; }
.mm-widget .mm-code-col { grid-area:code; min-width:0; min-height:0; overflow:hidden; display:flex; flex-direction:column; align-self:stretch; }
.mm-widget .mm-anim-col { grid-area:anim; min-width:0; }
.mm-widget .mm-controls-col { grid-area:controls; min-width:0; }
.mm-widget .mm-pane-label { font-size:0.8rem; color:#8899a6; margin-bottom:0.4rem; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
.mm-widget .mm-code-box { position:relative; flex:1 1 0; min-height:264px; overflow:auto; background:#0c1117; border:1px solid #2a3440; border-radius:6px; padding:0.5rem 0; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:10.5px; line-height:1.42; }
.mm-widget .mm-line { display:flex; gap:0.55rem; padding:0 0.55rem; white-space:pre-wrap; border-left:3px solid transparent; color:#c9d4df; }
.mm-widget .mm-line.mm-active { background:rgba(255,213,79,0.14); border-left-color:#ffd54f; color:#f4f7fa; }
.mm-widget .mm-num { color:#4f5b68; text-align:right; min-width:2.4em; flex:0 0 auto; user-select:none; }
.mm-widget .mm-src { white-space:pre-wrap; overflow-wrap:anywhere; min-width:0; }
.mm-widget .mm-btn { padding:0.25rem 0.6rem; border:1px solid #4db0ff; border-radius:4px; background:transparent; color:#4db0ff; cursor:pointer; font-size:0.82rem; }
.mm-widget .mm-btn:hover { background:rgba(77,176,255,0.12); }
.mm-widget .mm-code-toggle { display:none; }
.mm-widget .mm-controls-row { display:flex; gap:0.5rem; flex-wrap:wrap; align-items:center; font-size:0.85rem; }
.mm-widget .mm-desc { margin-top:0.75rem; min-height:10rem; }
.mm-widget .mm-touch-hint { display:none; color:#8899a6; font-size:0.78rem; }
@media screen and (max-width: 720px) {
  .mm-widget, .mm-figure { padding:0.65rem; }
  .mm-widget .mm-layout { grid-template-columns:minmax(0, 1fr); grid-template-areas:"anim" "controls" "code"; row-gap:0.65rem; }
  .mm-widget .mm-code-col { display:none; }
  .mm-widget .mm-layout.mm-code-open .mm-code-col { display:flex; }
  .mm-widget .mm-code-box { flex:none; min-height:0; max-height:340px; }
  .mm-widget .mm-code-toggle { display:inline-block; }
  .mm-widget .mm-btn { min-height:38px; font-size:0.9rem; padding:0.35rem 0.75rem; }
  .mm-figure .mm-btn { min-height:38px; font-size:0.9rem; padding:0.35rem 0.75rem; }
  .mm-figure .mm-code-box { max-height:360px; }
  .mm-widget .mm-touch-hint { display:inline; }
}
</style>

### Tuning Microkernels

We need to take advantage of SIMD and FMA in order to reduce the number of instructions needed when multiplying matrices. A YMM register is 256 bits, and for my CPU there are 16 of them. If we place the values in these registers, we can do 8 multiply-adds in one instruction. That is 16 FLOPs per instruction. With 2 FMA units issuing 2 instructions per cycle, that amounts to 32 FLOPs per cycle on one core.

Two terms worth defining here: **SIMD** (Single Instruction, Multiple Data) means one CPU instruction applies the same operation to several values at once. **FMA** (Fused Multiply-Add) combines a multiplication and an addition into one instruction, computing `a * b + c` with a single rounding step.

Now NumPy and OpenBLAS does this as well but they have to support every hardware setup so they cannot do these specific microkernel adjustments.

<div class="mm-figure">
<svg viewBox="0 0 720 800" role="img" aria-label="A CPU core diagram showing the YMM register file inside the P-core above the cache hierarchy and beside two FMA units, plus a map of the 16 YMM registers used by the 6 by 16 microkernel"><rect width="720" height="800" fill="#10161d"/><text x="24" y="34" text-anchor="start" font-family="sans-serif" font-size="21" font-weight="700" fill="#e6edf3">Where the YMM registers live in the Core Ultra 9 285K</text><text x="24" y="58" text-anchor="start" font-family="sans-serif" font-size="13.5" font-weight="400" fill="#9fb0c0">Registers sit inside each P-core and hold the operands and results of SIMD and FMA instructions.</text><rect x="24" y="72" width="672" height="320" rx="10" fill="#4db0ff" fill-opacity="0.04" stroke="#4db0ff" stroke-opacity="0.45" stroke-width="1.5"/><text x="40" y="96" text-anchor="start" font-family="sans-serif" font-size="14" font-weight="700" fill="#4db0ff">P-core (Lion Cove)</text><text x="680" y="96" text-anchor="end" font-family="sans-serif" font-size="12.5" font-weight="400" fill="#8899a6">registers live inside the core</text><rect x="40" y="122" width="160" height="92" rx="6" fill="#4db0ff" fill-opacity="0.08" stroke="#4db0ff" stroke-opacity="0.55" stroke-width="1.5"/><text x="52" y="146" text-anchor="start" font-family="sans-serif" font-size="13.5" font-weight="700" fill="#4db0ff">load / store unit</text><text x="52" y="170" text-anchor="start" font-family="monospace" font-size="12" font-weight="400" fill="#c9d4df">vmovaps</text><text x="52" y="188" text-anchor="start" font-family="monospace" font-size="12" font-weight="400" fill="#c9d4df">vbroadcastss</text><text x="52" y="207" text-anchor="start" font-family="sans-serif" font-size="11" font-weight="400" fill="#8899a6">moves cache data</text><line x1="200" y1="170" x2="228" y2="170" stroke="#4db0ff" stroke-width="2" stroke-opacity="0.8"/><polygon points="228,170 221.7,173.0 221.7,167.0" fill="#4db0ff" fill-opacity="0.85"/><polygon points="200,170 206.3,167.0 206.3,173.0" fill="#4db0ff" fill-opacity="0.85"/><rect x="230" y="108" width="256" height="158" rx="6" fill="#7bd88f" fill-opacity="0.1" stroke="#7bd88f" stroke-opacity="0.7" stroke-width="2"/><text x="244" y="134" text-anchor="start" font-family="sans-serif" font-size="16" font-weight="700" fill="#7bd88f">YMM vector register file</text><text x="244" y="160" text-anchor="start" font-family="monospace" font-size="13.5" font-weight="400" fill="#e6edf3">16 registers × 256 bits (32 B)</text><text x="244" y="184" text-anchor="start" font-family="monospace" font-size="13.5" font-weight="400" fill="#e6edf3">8 float32 lanes per register</text><text x="244" y="208" text-anchor="start" font-family="sans-serif" font-size="13" font-weight="400" fill="#c9d4df">holds FMA operands + results</text><text x="244" y="232" text-anchor="start" font-family="sans-serif" font-size="12.5" font-weight="400" fill="#9fb0c0">512 B total: fastest storage</text><text x="244" y="252" text-anchor="start" font-family="sans-serif" font-size="12" font-weight="400" fill="#8899a6">read/written by instructions</text><rect x="520" y="120" width="160" height="52" rx="6" fill="#ffb74d" fill-opacity="0.08" stroke="#ffb74d" stroke-opacity="0.55" stroke-width="1.5"/><text x="534" y="142" text-anchor="start" font-family="sans-serif" font-size="13.5" font-weight="700" fill="#ffb74d">FMA unit 0</text><text x="534" y="160" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">8 float multiply-adds</text><line x1="488" y1="146" x2="518" y2="146" stroke="#7bd88f" stroke-width="2" stroke-opacity="0.8"/><polygon points="518,146 511.7,149.0 511.7,143.0" fill="#7bd88f" fill-opacity="0.85"/><polygon points="488,146 494.3,143.0 494.3,149.0" fill="#7bd88f" fill-opacity="0.85"/><rect x="520" y="184" width="160" height="52" rx="6" fill="#ffb74d" fill-opacity="0.08" stroke="#ffb74d" stroke-opacity="0.55" stroke-width="1.5"/><text x="534" y="206" text-anchor="start" font-family="sans-serif" font-size="13.5" font-weight="700" fill="#ffb74d">FMA unit 1</text><text x="534" y="224" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">8 float multiply-adds</text><line x1="488" y1="210" x2="518" y2="210" stroke="#7bd88f" stroke-width="2" stroke-opacity="0.8"/><polygon points="518,210 511.7,213.0 511.7,207.0" fill="#7bd88f" fill-opacity="0.85"/><polygon points="488,210 494.3,207.0 494.3,213.0" fill="#7bd88f" fill-opacity="0.85"/><text x="600" y="262" text-anchor="middle" font-family="sans-serif" font-size="12.5" font-weight="600" fill="#ffd54f">2 FMAs / cycle</text><rect x="40" y="288" width="190" height="48" rx="6" fill="#7bd88f" fill-opacity="0.07" stroke="#7bd88f" stroke-opacity="0.45" stroke-width="1.5"/><text x="52" y="310" text-anchor="start" font-family="sans-serif" font-size="13.5" font-weight="700" fill="#7bd88f">L1d cache</text><text x="52" y="328" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#9fb0c0">48 KB per P-core</text><rect x="250" y="288" width="210" height="48" rx="6" fill="#7bd88f" fill-opacity="0.07" stroke="#7bd88f" stroke-opacity="0.45" stroke-width="1.5"/><text x="262" y="310" text-anchor="start" font-family="sans-serif" font-size="13.5" font-weight="700" fill="#7bd88f">L2 cache</text><text x="262" y="328" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#9fb0c0">3 MB private per P-core</text><line x1="135" y1="216" x2="135" y2="286" stroke="#4db0ff" stroke-width="2" stroke-opacity="0.8"/><polygon points="135,286 132.0,279.7 138.0,279.7" fill="#4db0ff" fill-opacity="0.85"/><polygon points="135,216 138.0,222.3 132.0,222.3" fill="#4db0ff" fill-opacity="0.85"/><line x1="248" y1="312" x2="232" y2="312" stroke="#7bd88f" stroke-width="2" stroke-opacity="0.8"/><polygon points="232,312 238.3,309.0 238.3,315.0" fill="#7bd88f" fill-opacity="0.85"/><polygon points="248,312 241.7,315.0 241.7,309.0" fill="#7bd88f" fill-opacity="0.85"/><text x="488" y="312" text-anchor="start" font-family="sans-serif" font-size="12" font-weight="400" fill="#8899a6">registers: next to the FMA units</text><text x="488" y="332" text-anchor="start" font-family="sans-serif" font-size="12" font-weight="400" fill="#8899a6">caches: a step further away</text><rect x="24" y="410" width="330" height="42" rx="6" fill="#ffb74d" fill-opacity="0.07" stroke="#ffb74d" stroke-opacity="0.45" stroke-width="1.5"/><text x="38" y="437" text-anchor="start" font-family="sans-serif" font-size="13.5" font-weight="700" fill="#ffb74d">L3 shared cache · 36 MB</text><rect x="376" y="410" width="320" height="42" rx="6" fill="#b0bec5" fill-opacity="0.07" stroke="#b0bec5" stroke-opacity="0.45" stroke-width="1.5"/><text x="390" y="437" text-anchor="start" font-family="sans-serif" font-size="12.5" font-weight="400" fill="#c9d4df">RAM · A, B, C arrays (64 MB each at N = 4096)</text><line x1="355" y1="338" x2="355" y2="408" stroke="#ffb74d" stroke-width="2" stroke-opacity="0.8"/><polygon points="355,408 352.0,401.7 358.0,401.7" fill="#ffb74d" fill-opacity="0.85"/><polygon points="355,338 358.0,344.3 352.0,344.3" fill="#ffb74d" fill-opacity="0.85"/><line x1="354" y1="431" x2="374" y2="431" stroke="#b0bec5" stroke-width="2" stroke-opacity="0.8"/><polygon points="374,431 367.7,434.0 367.7,428.0" fill="#b0bec5" fill-opacity="0.85"/><polygon points="354,431 360.3,428.0 360.3,434.0" fill="#b0bec5" fill-opacity="0.85"/><text x="24" y="490" text-anchor="start" font-family="sans-serif" font-size="18" font-weight="700" fill="#e6edf3">The 16 YMM registers during one k step</text><text x="24" y="512" text-anchor="start" font-family="sans-serif" font-size="13.5" font-weight="400" fill="#9fb0c0">4 working registers hold inputs; 12 accumulators hold the 6 × 16 tile of C</text><rect x="24" y="526" width="159" height="46" rx="5" fill="#ffb74d" fill-opacity="0.09" stroke="#ffb74d" stroke-opacity="0.55" stroke-width="1.3"/><text x="34" y="546" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#ffb74d">ymm0</text><text x="34" y="563" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">B row k, cols 0–7</text><rect x="195" y="526" width="159" height="46" rx="5" fill="#ffb74d" fill-opacity="0.09" stroke="#ffb74d" stroke-opacity="0.55" stroke-width="1.3"/><text x="205" y="546" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#ffb74d">ymm1</text><text x="205" y="563" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">B row k, cols 8–15</text><rect x="366" y="526" width="159" height="46" rx="5" fill="#4db0ff" fill-opacity="0.09" stroke="#4db0ff" stroke-opacity="0.55" stroke-width="1.3"/><text x="376" y="546" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#4db0ff">ymm2</text><text x="376" y="563" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">A broadcast (temp)</text><rect x="537" y="526" width="159" height="46" rx="5" fill="#4db0ff" fill-opacity="0.09" stroke="#4db0ff" stroke-opacity="0.55" stroke-width="1.3"/><text x="547" y="546" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#4db0ff">ymm3</text><text x="547" y="563" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">A broadcast (temp)</text><rect x="24" y="580" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="34" y="600" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm4</text><text x="34" y="617" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 0, cols 0–7</text><rect x="195" y="580" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="205" y="600" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm5</text><text x="205" y="617" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 0, cols 8–15</text><rect x="366" y="580" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="376" y="600" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm6</text><text x="376" y="617" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 1, cols 0–7</text><rect x="537" y="580" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="547" y="600" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm7</text><text x="547" y="617" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 1, cols 8–15</text><rect x="24" y="634" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="34" y="654" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm8</text><text x="34" y="671" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 2, cols 0–7</text><rect x="195" y="634" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="205" y="654" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm9</text><text x="205" y="671" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 2, cols 8–15</text><rect x="366" y="634" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="376" y="654" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm10</text><text x="376" y="671" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 3, cols 0–7</text><rect x="537" y="634" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="547" y="654" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm11</text><text x="547" y="671" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 3, cols 8–15</text><rect x="24" y="688" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="34" y="708" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm12</text><text x="34" y="725" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 4, cols 0–7</text><rect x="195" y="688" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="205" y="708" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm13</text><text x="205" y="725" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 4, cols 8–15</text><rect x="366" y="688" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="376" y="708" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm14</text><text x="376" y="725" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 5, cols 0–7</text><rect x="537" y="688" width="159" height="46" rx="5" fill="#7bd88f" fill-opacity="0.09" stroke="#7bd88f" stroke-opacity="0.55" stroke-width="1.3"/><text x="547" y="708" text-anchor="start" font-family="monospace" font-size="15" font-weight="700" fill="#7bd88f">ymm15</text><text x="547" y="725" text-anchor="start" font-family="sans-serif" font-size="11.5" font-weight="400" fill="#c9d4df">C row 5, cols 8–15</text><text x="24" y="766" text-anchor="start" font-family="monospace" font-size="15" font-weight="600" fill="#ffd54f">12 accumulators × 8 floats = 96 floats = the 6 × 16 tile of C</text><text x="24" y="790" text-anchor="start" font-family="monospace" font-size="13.5" font-weight="400" fill="#9fb0c0">16 registers × 8 floats = 128 floats = 512 bytes total: no register spills</text></svg>
<div class="mm-figure-controls">
  <button class="mm-btn mm-figure-code-toggle" type="button" aria-expanded="false" aria-controls="microkernel-figure-code">show code</button>
  <span class="mm-figure-code-label">matmul.cpp · lines 100–275</span>
</div>
<div class="mm-code-box" id="microkernel-figure-code"></div>
</div>

### Blocking Loops and Packing

It's time to pack this crap into cache-friendly buffers. Naive matrix multiplication is memory bound. When `N=4096` each `float32` matrix is `64MB`. This is too large for my CPU's cache. My P-core has a L1 cache of `48KB` and `3MB` L2. The loops tile the data so it fits into our microkernel.

To take advantage of these cache sizes we use `jc` to select a panel of up to 2048 columns. `pc` selects up to 256 `k` values for that panel. It calls `pack_b` to fill `packed_b`, which means it copies into a separate buffer that is in the format for the microkernel to read. `packed_b` is at most 2MB which fits into our L2 cache.

`ir` selects six rows of A, `pack_a_panel` copies at most 6KB into `packed_a` so it fits into our L1 cache. Then `jr` walks the panel 16 columns at a time calling the microkernel. This packing makes the data aligned and helps reuse of the memory and cache.

<div class="mm-widget" data-steps="0,1">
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
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe to change step</span>
      </div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### Kernel setup: counters, pointers, prefetch, and zeroing

The microkernel needs some housekeeping before we start blazing through operations.

We have to stay in the cache at all cost. We cannot go to memory. we make `k_iter` and `k_left`. `k` is the inner index of the matrix multiply which is shared with our matrices A and B. in order to keep them in the registers and cache we divide them into 4 groups. All four can reuse `ymm0/ymm1` for matrix B and `ymm2/ymm3` for matrix A

Then we prefetch all 6 rows to fit into the L1/L2 cache. without this step we would have to read from L3 cache or read from RAM which would suck

The code is small so here is a snipper with comments explaining every line

```c++
"vmovaps (%[pb]), %%ymm0\n\t" \        // load B's first k row, cols 0..7, into ymm0
"vmovaps 32(%[pb]), %%ymm1\n\t" \      // load B's first k row, cols 8..15, into ymm1
"lea (%[ldc], %[ldc], 2), %%rax\n\t" \ // rax = ldc * 3 (three C row strides in bytes)
"lea (%[c], %%rax, 1), %%rdx\n\t" \    // rdx = c + 3 * ldc, so rdx points at C row 3
"prefetcht0 (%[c])\n\t" \              // prefetch C row 0 (base c, offset 0)
"prefetcht0 (%[c], %[ldc], 1)\n\t" \   // prefetch C row 1 (c + 1 * ldc)
"prefetcht0 (%[c], %[ldc], 2)\n\t" \   // prefetch C row 2 (c + 2 * ldc)
"prefetcht0 (%%rdx)\n\t" \             // prefetch C row 3 (base rdx, offset 0)
"prefetcht0 (%%rdx, %[ldc], 1)\n\t" \  // prefetch C row 4 (rdx + 1 * ldc)
"prefetcht0 (%%rdx, %[ldc], 2)\n\t" \  // prefetch C row 5 (rdx + 2 * ldc)
```

Then we zero out the registers because if we didn't we would have old data in there that FMA would compute alongside the new data. This also prevents an extra read of C in the case of the first block where there are no partial sums.

```
ymm4 still holds 7.0 from an old call
FMA: ymm4 = 2.0 * 3.0 + 7.0 = 13.0   // wrong

with vxorps first:
ymm4 = 0.0
FMA: ymm4 = 2.0 * 3.0 + 0.0 = 6.0    // right
```

On the first k-block we never load C at all, the finished registers just overwrite it.

<div class="mm-widget" data-steps="2,3,4">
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
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe to change step</span>
      </div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### The unrolled K loop and remainder

Four `FMA_STEP` calls are used at the proper offsets for matrix A (0/24/48/72 bytes) and matrix B (64/128/192/256 bytes). This is done so that we have
zero pointer math in the loop. We do not need to update `pa` and `pb` after every k operation. We use these compile time constants that lets our four steps all stay within the same `pa` and `pb` register.

<div class="mm-widget" data-steps="5,6">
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
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe to change step</span>
      </div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### FMA_STEP: twelve FMAs per k

Now we broadcast matrix A six values into the registers and multiply them against matrix B current row. We then add them into the 12 accumulators and take matrix B next rows and place them in `ymm0/ymm1`

<div class="mm-widget" data-steps="7,8">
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
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe to change step</span>
      </div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### Epilogue: writing or accumulating into C

The epilogue is a term for things that happen after the hot path. After the K loop the `ymm4` through `ymm15` hold the finished tile and now its time to send it back to matrix C.

<div class="mm-widget" data-steps="9,10">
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
        <button class="mm-btn mm-code-toggle" type="button">show code</button>
        <span class="mm-step-label" style="color:#ccd6e0;margin-left:0.2rem;font-family:monospace;"></span>
        <span class="mm-touch-hint">swipe to change step</span>
      </div>
      <div class="mm-desc">
        <div class="mm-title" style="color:#e6edf3;font-weight:700;font-size:1rem;margin-bottom:0.3rem;"></div>
        <div class="mm-explain" style="color:#b4c0cc;font-size:0.92rem;line-height:1.55;"></div>
      </div>
    </div>
  </div>
</div>

### Why this is fast

> _Your explanation here._

<div class="mm-figure">
<svg viewBox="0 0 540 256" role="img" aria-label="Twelve vector FMAs issued over six cycles on two FMA ports"><rect width="540" height="256" fill="#10161d"/><text x="20" y="30" font-family="sans-serif" font-size="18" font-weight="700" fill="#e6edf3">12 vector FMAs per k on 2 FMA ports = 6 cycles</text><text x="20" y="88" font-family="monospace" font-size="14" fill="#4db0ff">port 0</text><text x="20" y="140" font-family="monospace" font-size="14" fill="#7bd88f">port 1</text><text x="133" y="52" text-anchor="middle" font-family="monospace" font-size="14" fill="#8899a6">cycle 1</text><rect x="102" y="68" width="62" height="36" rx="4" fill="#4db0ff" fill-opacity="0.22" stroke="#4db0ff" stroke-width="1.5"/><text x="133" y="91" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm4</text><rect x="102" y="120" width="62" height="36" rx="4" fill="#7bd88f" fill-opacity="0.22" stroke="#7bd88f" stroke-width="1.5"/><text x="133" y="143" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm5</text><text x="203" y="52" text-anchor="middle" font-family="monospace" font-size="14" fill="#8899a6">cycle 2</text><rect x="172" y="68" width="62" height="36" rx="4" fill="#4db0ff" fill-opacity="0.22" stroke="#4db0ff" stroke-width="1.5"/><text x="203" y="91" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm6</text><rect x="172" y="120" width="62" height="36" rx="4" fill="#7bd88f" fill-opacity="0.22" stroke="#7bd88f" stroke-width="1.5"/><text x="203" y="143" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm7</text><text x="273" y="52" text-anchor="middle" font-family="monospace" font-size="14" fill="#8899a6">cycle 3</text><rect x="242" y="68" width="62" height="36" rx="4" fill="#4db0ff" fill-opacity="0.22" stroke="#4db0ff" stroke-width="1.5"/><text x="273" y="91" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm8</text><rect x="242" y="120" width="62" height="36" rx="4" fill="#7bd88f" fill-opacity="0.22" stroke="#7bd88f" stroke-width="1.5"/><text x="273" y="143" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm9</text><text x="343" y="52" text-anchor="middle" font-family="monospace" font-size="14" fill="#8899a6">cycle 4</text><rect x="312" y="68" width="62" height="36" rx="4" fill="#4db0ff" fill-opacity="0.22" stroke="#4db0ff" stroke-width="1.5"/><text x="343" y="91" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm10</text><rect x="312" y="120" width="62" height="36" rx="4" fill="#7bd88f" fill-opacity="0.22" stroke="#7bd88f" stroke-width="1.5"/><text x="343" y="143" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm11</text><text x="413" y="52" text-anchor="middle" font-family="monospace" font-size="14" fill="#8899a6">cycle 5</text><rect x="382" y="68" width="62" height="36" rx="4" fill="#4db0ff" fill-opacity="0.22" stroke="#4db0ff" stroke-width="1.5"/><text x="413" y="91" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm12</text><rect x="382" y="120" width="62" height="36" rx="4" fill="#7bd88f" fill-opacity="0.22" stroke="#7bd88f" stroke-width="1.5"/><text x="413" y="143" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm13</text><text x="483" y="52" text-anchor="middle" font-family="monospace" font-size="14" fill="#8899a6">cycle 6</text><rect x="452" y="68" width="62" height="36" rx="4" fill="#4db0ff" fill-opacity="0.22" stroke="#4db0ff" stroke-width="1.5"/><text x="483" y="91" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm14</text><rect x="452" y="120" width="62" height="36" rx="4" fill="#7bd88f" fill-opacity="0.22" stroke="#7bd88f" stroke-width="1.5"/><text x="483" y="143" text-anchor="middle" font-family="monospace" font-size="15" font-weight="700" fill="#e6edf3">ymm15</text><text x="20" y="204" font-family="monospace" font-size="15" fill="#c9d4df">12 vector FMAs per k = 192 FLOPs, issued in 6 cycles</text><text x="20" y="232" font-family="monospace" font-size="15" fill="#c9d4df">4 unrolled k steps = 48 FMAs = 24 cycles per iteration</text></svg>
</div>

<script>
(() => {
  const SRC_SEGMENTS = [[100, ["#define FMA_STEP(AOFF, BOFF) \\", "    \"vbroadcastss \" #AOFF \"+0(%[pa]), %%ymm2\\n\\t\" \\", "    \"vbroadcastss \" #AOFF \"+4(%[pa]), %%ymm3\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm2, %%ymm4\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm2, %%ymm5\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm3, %%ymm6\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm3, %%ymm7\\n\\t\" \\", "    \"vbroadcastss \" #AOFF \"+8(%[pa]), %%ymm2\\n\\t\" \\", "    \"vbroadcastss \" #AOFF \"+12(%[pa]), %%ymm3\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm2, %%ymm8\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm2, %%ymm9\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm3, %%ymm10\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm3, %%ymm11\\n\\t\" \\", "    \"vbroadcastss \" #AOFF \"+16(%[pa]), %%ymm2\\n\\t\" \\", "    \"vbroadcastss \" #AOFF \"+20(%[pa]), %%ymm3\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm2, %%ymm12\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm2, %%ymm13\\n\\t\" \\", "    \"vfmadd231ps %%ymm0, %%ymm3, %%ymm14\\n\\t\" \\", "    \"vfmadd231ps %%ymm1, %%ymm3, %%ymm15\\n\\t\" \\", "    \"vmovaps \" #BOFF \"(%[pb]), %%ymm0\\n\\t\" \\", "    \"vmovaps \" #BOFF \"+32(%[pb]), %%ymm1\\n\\t\"", "", "#define KERNEL_BODY \\", "    \"vmovaps (%[pb]), %%ymm0\\n\\t\" \\", "    \"vmovaps 32(%[pb]), %%ymm1\\n\\t\" \\", "    \"lea (%[ldc], %[ldc], 2), %%rax\\n\\t\" \\", "    \"lea (%[c], %%rax, 1), %%rdx\\n\\t\" \\", "    \"prefetcht0 (%[c])\\n\\t\" \\", "    \"prefetcht0 (%[c], %[ldc], 1)\\n\\t\" \\", "    \"prefetcht0 (%[c], %[ldc], 2)\\n\\t\" \\", "    \"prefetcht0 (%%rdx)\\n\\t\" \\", "    \"prefetcht0 (%%rdx, %[ldc], 1)\\n\\t\" \\", "    \"prefetcht0 (%%rdx, %[ldc], 2)\\n\\t\" \\", "    \"vxorps %%ymm4, %%ymm4, %%ymm4\\n\\t\" \\", "    \"vxorps %%ymm5, %%ymm5, %%ymm5\\n\\t\" \\", "    \"vxorps %%ymm6, %%ymm6, %%ymm6\\n\\t\" \\", "    \"vxorps %%ymm7, %%ymm7, %%ymm7\\n\\t\" \\", "    \"vxorps %%ymm8, %%ymm8, %%ymm8\\n\\t\" \\", "    \"vxorps %%ymm9, %%ymm9, %%ymm9\\n\\t\" \\", "    \"vxorps %%ymm10, %%ymm10, %%ymm10\\n\\t\" \\", "    \"vxorps %%ymm11, %%ymm11, %%ymm11\\n\\t\" \\", "    \"vxorps %%ymm12, %%ymm12, %%ymm12\\n\\t\" \\", "    \"vxorps %%ymm13, %%ymm13, %%ymm13\\n\\t\" \\", "    \"vxorps %%ymm14, %%ymm14, %%ymm14\\n\\t\" \\", "    \"vxorps %%ymm15, %%ymm15, %%ymm15\\n\\t\" \\", "    \"test %[ki], %[ki]\\n\\t\" \\", "    \"jz 2f\\n\\t\" \\", "    \".p2align 4\\n\\t\" \\", "    \"1:\\n\\t\" \\", "    FMA_STEP(0, 64) \\", "    FMA_STEP(24, 128) \\", "    FMA_STEP(48, 192) \\", "    FMA_STEP(72, 256) \\", "    \"add $96, %[pa]\\n\\t\" \\", "    \"add $256, %[pb]\\n\\t\" \\", "    \"dec %[ki]\\n\\t\" \\", "    \"jne 1b\\n\\t\" \\", "    \"2:\\n\\t\" \\", "    \"test %[kl], %[kl]\\n\\t\" \\", "    \"jz 4f\\n\\t\" \\", "    \"3:\\n\\t\" \\", "    FMA_STEP(0, 64) \\", "    \"add $24, %[pa]\\n\\t\" \\", "    \"add $64, %[pb]\\n\\t\" \\", "    \"dec %[kl]\\n\\t\" \\", "    \"jne 3b\\n\\t\" \\", "    \"4:\\n\\t\"", "", "// 6x16 AVX2+FMA microkernel: prefetches C before K loop and accumulates after K loop", "// so the FMA pipeline never stalls waiting on L3/DRAM loads of C.", "template <bool FirstK>", "static inline void microkernel_6x16(const float *pa, const float *pb,", "                                    float *c, std::size_t kc, std::size_t ldc_bytes) {", "    std::size_t k_iter = kc / 4;", "    std::size_t k_left = kc % 4;", "    if constexpr (FirstK) {", "        __asm__ __volatile__(", "            KERNEL_BODY", "            \"vmovups %%ymm4, (%[c])\\n\\t\"", "            \"vmovups %%ymm5, 32(%[c])\\n\\t\"", "            \"vmovups %%ymm6, (%[c], %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm7, 32(%[c], %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm8, (%[c], %[ldc], 2)\\n\\t\"", "            \"vmovups %%ymm9, 32(%[c], %[ldc], 2)\\n\\t\"", "            \"vmovups %%ymm10, (%%rdx)\\n\\t\"", "            \"vmovups %%ymm11, 32(%%rdx)\\n\\t\"", "            \"vmovups %%ymm12, (%%rdx, %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm13, 32(%%rdx, %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm14, (%%rdx, %[ldc], 2)\\n\\t\"", "            \"vmovups %%ymm15, 32(%%rdx, %[ldc], 2)\\n\\t\"", "            : [pa] \"+r\"(pa), [pb] \"+r\"(pb), [ki] \"+r\"(k_iter), [kl] \"+r\"(k_left)", "            : [c] \"r\"(c), [ldc] \"r\"(ldc_bytes)", "            : \"rax\", \"rdx\", \"cc\", \"memory\",", "              \"ymm0\", \"ymm1\", \"ymm2\", \"ymm3\", \"ymm4\", \"ymm5\", \"ymm6\", \"ymm7\",", "              \"ymm8\", \"ymm9\", \"ymm10\", \"ymm11\", \"ymm12\", \"ymm13\", \"ymm14\", \"ymm15\"", "        );", "    } else {", "        __asm__ __volatile__(", "            KERNEL_BODY", "            \"vaddps (%[c]), %%ymm4, %%ymm4\\n\\t\"", "            \"vaddps 32(%[c]), %%ymm5, %%ymm5\\n\\t\"", "            \"vmovups %%ymm4, (%[c])\\n\\t\"", "            \"vmovups %%ymm5, 32(%[c])\\n\\t\"", "            \"vaddps (%[c], %[ldc], 1), %%ymm6, %%ymm6\\n\\t\"", "            \"vaddps 32(%[c], %[ldc], 1), %%ymm7, %%ymm7\\n\\t\"", "            \"vmovups %%ymm6, (%[c], %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm7, 32(%[c], %[ldc], 1)\\n\\t\"", "            \"vaddps (%[c], %[ldc], 2), %%ymm8, %%ymm8\\n\\t\"", "            \"vaddps 32(%[c], %[ldc], 2), %%ymm9, %%ymm9\\n\\t\"", "            \"vmovups %%ymm8, (%[c], %[ldc], 2)\\n\\t\"", "            \"vmovups %%ymm9, 32(%[c], %[ldc], 2)\\n\\t\"", "            \"vaddps (%%rdx), %%ymm10, %%ymm10\\n\\t\"", "            \"vaddps 32(%%rdx), %%ymm11, %%ymm11\\n\\t\"", "            \"vmovups %%ymm10, (%%rdx)\\n\\t\"", "            \"vmovups %%ymm11, 32(%%rdx)\\n\\t\"", "            \"vaddps (%%rdx, %[ldc], 1), %%ymm12, %%ymm12\\n\\t\"", "            \"vaddps 32(%%rdx, %[ldc], 1), %%ymm13, %%ymm13\\n\\t\"", "            \"vmovups %%ymm12, (%%rdx, %[ldc], 1)\\n\\t\"", "            \"vmovups %%ymm13, 32(%%rdx, %[ldc], 1)\\n\\t\"", "            \"vaddps (%%rdx, %[ldc], 2), %%ymm14, %%ymm14\\n\\t\"", "            \"vaddps 32(%%rdx, %[ldc], 2), %%ymm15, %%ymm15\\n\\t\"", "            \"vmovups %%ymm14, (%%rdx, %[ldc], 2)\\n\\t\"", "            \"vmovups %%ymm15, 32(%%rdx, %[ldc], 2)\\n\\t\"", "            : [pa] \"+r\"(pa), [pb] \"+r\"(pb), [ki] \"+r\"(k_iter), [kl] \"+r\"(k_left)", "            : [c] \"r\"(c), [ldc] \"r\"(ldc_bytes)", "            : \"rax\", \"rdx\", \"cc\", \"memory\",", "              \"ymm0\", \"ymm1\", \"ymm2\", \"ymm3\", \"ymm4\", \"ymm5\", \"ymm6\", \"ymm7\",", "              \"ymm8\", \"ymm9\", \"ymm10\", \"ymm11\", \"ymm12\", \"ymm13\", \"ymm14\", \"ymm15\"", "        );", "    }", "}", "", "void matmul(const float *a, const float *b, float *c, std::size_t n) {", "    alignas(64) float edge_c[MR * NR];", "    const std::size_t ldc_bytes = n * sizeof(float);", "", "    for (std::size_t jc = 0; jc < n; jc += NC) {", "        const std::size_t nc = std::min(NC, n - jc);", "", "        for (std::size_t pc = 0; pc < n; pc += KC) {", "            const std::size_t kc = std::min(KC, n - pc);", "            const bool first_k = (pc == 0);", "            pack_b(&b[pc * n + jc], packed_b, kc, nc, n);", "", "            for (std::size_t ir = 0; ir < n; ir += MR) {", "                const std::size_t mr = std::min(MR, n - ir);", "                pack_a_panel(&a[ir * n + pc], packed_a, mr, kc, n);", "", "                for (std::size_t jr = 0; jr < nc; jr += NR) {", "                    const std::size_t nr = std::min(NR, nc - jr);", "                    float *cp = &c[ir * n + jc + jr];", "", "                    if (mr == MR && nr == NR) {", "                        if (first_k) {", "                            microkernel_6x16<true>(packed_a, &packed_b[jr * kc], cp, kc, ldc_bytes);", "                        } else {", "                            microkernel_6x16<false>(packed_a, &packed_b[jr * kc], cp, kc, ldc_bytes);", "                        }", "                    } else {", "                        if (!first_k) {", "                            for (std::size_t r = 0; r < mr; ++r)", "                                std::copy_n(cp + r * n, nr, edge_c + r * NR);", "                        }", "                        if (first_k) {", "                            microkernel_6x16<true>(packed_a, &packed_b[jr * kc], edge_c, kc, NR * sizeof(float));", "                        } else {", "                            microkernel_6x16<false>(packed_a, &packed_b[jr * kc], edge_c, kc, NR * sizeof(float));", "                        }", "                        for (std::size_t r = 0; r < mr; ++r)", "                            std::copy_n(edge_c + r * NR, nr, cp + r * n);", "                    }", "                }", "            }", "        }", "    }", "}"]]];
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

  // ---------- Scenes ----------

  function sceneBlocking(t) {
    const cycleLen = 10;
    const phaseLen = cycleLen / 4;
    const cycle = Math.floor(t / cycleLen);
    const phase = Math.floor((t % cycleLen) / phaseLen);
    const local = (t % phaseLen) / phaseLen;
    const jc = cycle % 2;
    const ir = Math.floor(cycle / 2) % 8;
    const panelCols = 6;
    const panelStart = jc * panelCols;
    const tileCol = phase === 3 ? Math.min(panelCols - 1, Math.floor(local * panelCols)) : 0;

    text('Blocking loops and packing', 20, 26, COL.bright, 12, 600, 'left', 'sans-serif');

    const chips = [
      ['jc', 'NC = 2048'],
      ['pc', 'KC = 256'],
      ['ir', 'MR = 6'],
      ['jr', 'NR = 16']
    ];
    for (let i = 0; i < 4; i++) {
      const x = 25 + i * 126;
      const act = i === phase;
      box(x, 42, 112, 44, act ? 'rgba(255,213,79,0.18)' : 'rgba(210,210,210,0.04)', act ? COL.cur : 'rgba(210,210,210,0.2)', act ? 2 : 1);
      text(chips[i][0], x + 56, 62, act ? COL.cur : '#c9d4df', 12, 700, 'center');
      text(chips[i][1], x + 56, 78, act ? '#ffd54f' : '#8899a6', 9.5, 400, 'center');
      if (i < 3) arrow(x + 114, 64, x + 124, 64, 'rgba(210,210,210,0.35)', 1.5);
    }

    const bAct = phase === 1 || phase === 3;
    const aAct = phase === 2 || phase === 3;
    const kAct = phase === 3;

    box(20, 100, 240, 94, bAct ? 'rgba(255,183,77,0.15)' : 'rgba(255,183,77,0.05)', bAct ? COL.b : 'rgba(255,183,77,0.42)', bAct ? 2.2 : 1);
    text('packed_b · B panel', 32, 124, COL.b, 12.5, 700);
    text('kc × nc ≤ 256 × 2048', 32, 147, '#c9d4df', 10);
    text('2 MB · fits 3 MB L2', 32, 166, '#9fb0c0', 9.5);
    text('reused for every ir', 32, 184, bAct ? COL.cur : '#8899a6', 9.5, bAct ? 600 : 400);

    box(280, 100, 240, 94, aAct ? 'rgba(77,176,255,0.15)' : 'rgba(77,176,255,0.05)', aAct ? COL.a : 'rgba(77,176,255,0.42)', aAct ? 2.2 : 1);
    text('packed_a · A strip', 292, 124, COL.a, 12.5, 700);
    text('mr × kc ≤ 6 × 256', 292, 147, '#c9d4df', 10);
    text('6 KB · fits 48 KB L1d', 292, 166, '#9fb0c0', 9.5);
    text('reused for every jr', 292, 184, aAct ? COL.cur : '#8899a6', 9.5, aAct ? 600 : 400);

    box(150, 214, 240, 68, kAct ? 'rgba(123,216,143,0.16)' : 'rgba(123,216,143,0.05)', kAct ? COL.c : 'rgba(123,216,143,0.42)', kAct ? 2.2 : 1);
    text('microkernel_6x16', 270, 239, kAct ? COL.c : '#9fb0c0', 12.5, 700, 'center');
    text('updates one 6 × 16 tile of C', 270, 259, kAct ? '#e6edf3' : '#8899a6', 9.5, 400, 'center');

    const cellW = 20, cellH = 17, panelGap = 6;
    const gx = 147, gy = 328;
    const panelX = c => gx + c * cellW + (c >= 6 ? panelGap : 0);

    arrow(140, 195, 220, 212, bAct ? COL.b : 'rgba(255,183,77,0.28)', bAct ? 2 : 1.2);
    arrow(400, 195, 320, 212, aAct ? COL.a : 'rgba(77,176,255,0.28)', aAct ? 2 : 1.2);
    if (kAct) {
      const tileX = panelX(panelStart + tileCol) + cellW / 2;
      arrow(270, 283, tileX, 322, COL.cur, 2);
    }
    box(panelX(panelStart) - 2, gy - 2, panelCols * cellW + 4, 8 * cellH + 4, 'rgba(123,216,143,0.04)', 'rgba(123,216,143,0.65)', 1.4);

    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 12; c++) {
        const x = panelX(c) + 1;
        const y = gy + r * cellH + 1;
        const inPanel = c >= panelStart && c < panelStart + panelCols;
        const inRow = r === ir && inPanel;
        const isTile = kAct && inRow && c === panelStart + tileCol;
        let fill = 'rgba(123,216,143,0.04)';
        let stroke = 'rgba(123,216,143,0.16)';
        if (inPanel) { fill = 'rgba(123,216,143,0.17)'; stroke = 'rgba(123,216,143,0.55)'; }
        if (inRow && phase >= 2) { fill = 'rgba(123,216,143,0.45)'; stroke = 'rgba(189,240,204,0.95)'; }
        if (isTile) { fill = 'rgba(255,213,79,0.92)'; stroke = COL.cur; }
        ctx.fillStyle = fill;
        ctx.fillRect(x, y, cellW - 2, cellH - 2);
        ctx.strokeStyle = stroke;
        ctx.lineWidth = isTile ? 2 : 1;
        ctx.strokeRect(x + 0.5, y + 0.5, cellW - 3, cellH - 3);
      }
    }

    text('C (schematic)', 402, 340, COL.c, 11, 700, 'left', 'sans-serif');
    text('one cell =', 402, 358, '#9fb0c0', 9.5, 400, 'left', 'sans-serif');
    text('6 × 16 tile', 402, 373, '#9fb0c0', 9.5, 400, 'left', 'sans-serif');
    text('N = 4096:', 402, 394, '#9fb0c0', 9.5, 400, 'left', 'sans-serif');
    text('2 NC panels', 402, 409, '#9fb0c0', 9.5, 400, 'left', 'sans-serif');

    const status = [
      'jc picks an NC = 2048 column panel of C',
      'pc picks a KC = 256 k-block; pack_b packs the B panel',
      'ir picks a 6-row strip; pack_a packs its A strip',
      'jr walks the 6 × 16 tiles; microkernel updates each'
    ][phase];
    text(status, 20, 488, phase === 3 ? COL.cur : '#c9d4df', 10, 500, 'left', 'sans-serif');
  }

  function sceneEdge(t) {
    const ph = (t * 0.55) % 1;
    text('Full tiles vs edge tiles', 20, 26, COL.bright, 12, 600, 'left', 'sans-serif');

    text('full tile  (mr = 6, nr = 16)', 20, 108, '#9fb0c0', 10.5);
    const full = [[36, 120, 'C 6×16'], [210, 120, 'microkernel'], [384, 120, 'C 6×16']];
    for (const [x, w, label] of full) {
      box(x, 122, w, 58, 'rgba(123,216,143,0.1)', 'rgba(123,216,143,0.45)');
      text(label, x + w / 2, 156, label === 'microkernel' ? COL.c : '#c9d4df', 10.5, 600, 'center');
    }
    arrow(156, 151, 208, 151, COL.cur, 2);
    dot(156 + 52 * ph, 151, 3.5, COL.cur);
    arrow(330, 151, 382, 151, COL.cur, 2);
    dot(330 + 52 * ph, 151, 3.5, COL.cur);

    text('edge tile  (mr < 6 or nr < 16)', 20, 258, '#b58b52', 10.5);
    const edge = [[20, 84, 'C edge', COL.b], [122, 84, 'edge_c', COL.b], [224, 84, 'kernel', COL.c], [326, 84, 'edge_c', COL.b], [428, 84, 'C edge', COL.b]];
    for (const [x, w, label, color] of edge) {
      box(x, 272, w, 58, color === COL.c ? 'rgba(123,216,143,0.1)' : 'rgba(255,183,77,0.1)', color === COL.c ? 'rgba(123,216,143,0.45)' : 'rgba(255,183,77,0.45)');
      text(label, x + w / 2, 306, color === COL.c ? COL.c : '#e3b77a', 10.5, 600, 'center');
    }
    for (const x of [104, 206, 308, 410]) {
      arrow(x, 301, x + 18, 301, 'rgba(255,213,79,0.7)', 1.5);
      dot(x + 18 * ph, 301, 3, COL.cur);
    }
    text('copy in only when pc > 0', 20, 352, '#8899a6', 9.5, 400, 'left', 'sans-serif');
    text('copy the valid mr × nr columns back', 20, 372, '#8899a6', 9.5, 400, 'left', 'sans-serif');

    text('edge_c is always a full 6 × 16 scratch tile', 20, 410, '#9fb0c0', 10.5);
    text('so the kernel needs no bounds checks', 20, 434, '#9fb0c0', 10.5);
  }

  function sceneCounters(t) {
    text('Splitting kc into groups of 4 and a remainder', 20, 26, COL.bright, 12, 600, 'left', 'sans-serif');
    const barX = 30, barY = 80, barW = 330, barH = 48, blocks = 8;
    const active = Math.floor(t * 0.9) % blocks;
    const bw = barW / blocks;
    for (let i = 0; i < blocks; i++) {
      ctx.fillStyle = i === active ? COL.cur : (i % 2 === 0 ? 'rgba(77,176,255,0.55)' : 'rgba(77,176,255,0.35)');
      ctx.fillRect(barX + i * bw + 0.5, barY, bw - 1, barH);
    }
    ctx.strokeStyle = 'rgba(210,210,210,0.35)';
    ctx.lineWidth = 1;
    ctx.strokeRect(barX + 0.5, barY + 0.5, barW - 1, barH - 1);
    text('1 block = 4 k-steps (4 FMA_STEP calls)', 30, 152, '#9fb0c0', 10);
    box(380, 80, 130, 48, 'rgba(77,176,255,0.1)', 'rgba(77,176,255,0.4)');
    text('× 64 groups', 445, 110, COL.a, 11.5, 700, 'center');
    text('k_iter = kc / 4 = 64 for KC = 256', 30, 186, '#c9d4df', 10.5);

    box(30, 222, 226, 108, 'rgba(123,216,143,0.08)', 'rgba(123,216,143,0.4)');
    text('k_left = kc % 4', 44, 250, COL.c, 12, 700);
    text('= 0 for KC = 256', 44, 278, '#c9d4df', 11);
    text('leftover k one at a time', 44, 304, '#8899a6', 9.5);

    box(280, 222, 226, 108, 'rgba(255,183,77,0.08)', 'rgba(255,183,77,0.4)');
    text('FirstK = (pc == 0)', 294, 250, COL.b, 12, 700);
    text('true: overwrite C', 294, 278, '#c9d4df', 11);
    text('false: add into C', 294, 304, '#8899a6', 10);
  }

  function sceneSetup(t) {
    const cyc = t % 7;
    const phase = cyc < 1.4 ? 0 : cyc < 2.4 ? 1 : 2;
    text('Pointers and prefetch before the K loop', 20, 24, COL.bright, 12, 600, 'left', 'sans-serif');

    const bAct = phase === 0;
    text('first B row', 20, 56, bAct ? COL.b : '#b58b52', 10.5, 600);
    for (let c = 0; c < 16; c++) {
      const half = c >= 8 ? 1 : 0;
      ctx.fillStyle = half === 0 ? 'rgba(255,183,77,0.55)' : 'rgba(255,183,77,0.35)';
      ctx.fillRect(150 + c * 14 + (c >= 8 ? 4 : 0), 38, 12, 22);
    }
    text('→ ymm0 / ymm1', 388, 56, bAct ? COL.b : '#8899a6', 10.5);
    text('rows 0–2', 20, 96, COL.a, 9.5, 600);
    text('rows 3–5', 20, 246, COL.b, 9.5, 600);

    for (let r = 0; r < 6; r++) {
      const y = 104 + r * 50;
      const inRdx = r >= 3;
      const bright = phase === 1 && inRdx;
      box(100, y, 238, 34, inRdx ? 'rgba(255,183,77,0.08)' : 'rgba(77,176,255,0.08)', bright ? COL.cur : (inRdx ? 'rgba(255,183,77,0.4)' : 'rgba(77,176,255,0.4)'), bright ? 2 : 1);
      text(`row ${r}`, 24, y + 22, inRdx ? COL.b : COL.a, 10.5, 700);
      text(inRdx ? `rdx + ${r - 3}·ldc` : `c + ${r}·ldc`, 114, y + 22, '#dbe5ef', 10.5, 600);
      arrow(338, y + 17, 382, y + 17, phase === 2 ? 'rgba(255,213,79,0.55)' : 'rgba(255,213,79,0.22)', 1.5);
      const ph = (t * 0.55 + r * 0.12) % 1;
      dot(338 + 44 * ph, y + 17, 3.2, phase === 2 ? COL.cur : 'rgba(255,213,79,0.5)');
    }

    box(386, 112, 132, 270, 'rgba(77,176,255,0.07)', 'rgba(77,176,255,0.4)');
    text('prefetcht0', 452, 240, COL.a, 11.5, 700, 'center');
    text('six C rows', 452, 266, '#c9d4df', 10.5, 400, 'center');
    text('into L1 / L2', 452, 292, '#9fb0c0', 10, 400, 'center');
    text('rdx = c + 3·ldc', 30, 428, phase === 1 ? COL.cur : '#9fb0c0', 10.5, 600);
    text('rows 3–5 reuse the same ldc scales', 30, 454, '#8899a6', 10);
  }

  function sceneZero(t) {
    const activeIdx = Math.floor(t * 2) % 12;
    text('Zero the 12 accumulators', 20, 24, COL.bright, 12, 600, 'left', 'sans-serif');
    drawCTile(TX, 76, (r, half, idx) => idx === activeIdx ? 'rgba(255,213,79,0.32)' : 'rgba(123,216,143,0.14)', activeIdx);
    box(56, 292, 428, 52, 'rgba(255,255,255,0.03)', 'rgba(210,210,210,0.16)');
    text(`vxorps ymm${4 + activeIdx}, ymm${4 + activeIdx}, ymm${4 + activeIdx}`, 74, 324, COL.cur, 12, 600);
    text('clears an 8-float block of the C tile to 0.0f', 74, 374, '#9fb0c0', 10.5);
  }

  function sceneUnroll(t) {
    const c = t % 5.6;
    const bump = c >= 4.8;
    const active = bump ? -1 : Math.floor(c / 1.2);
    const offsets = [[0, 64], [24, 128], [48, 192], [72, 256]];
    text('Four FMA_STEP calls per loop iteration', 20, 24, COL.bright, 12, 600, 'left', 'sans-serif');

    text('packed_a (24 B)', 20, 60, COL.a, 10, 700);
    text('packed_b (64 B)', 178, 60, COL.b, 10, 700);
    text('FMA calls', 336, 60, COL.cur, 10, 700);

    for (let i = 0; i < 4; i++) {
      const y = 80 + i * 36;
      const act = i === active;
      const bumpAct = bump;
      box(20, y, 140, 28, act ? 'rgba(77,176,255,0.28)' : 'rgba(77,176,255,0.08)', act ? COL.a : 'rgba(77,176,255,0.35)', act ? 2 : 1);
      text(`+${offsets[i][0]}..+${offsets[i][0] + 23} k+${i}`, 28, y + 19, act ? COL.bright : '#b8c6d4', 9.5);
      box(178, y, 140, 28, act ? 'rgba(255,183,77,0.28)' : 'rgba(255,183,77,0.08)', act ? COL.b : 'rgba(255,183,77,0.35)', act ? 2 : 1);
      text(`BOFF ${offsets[i][1]}`, 188, y + 19, act ? COL.bright : '#b8c6d4', 10);
      box(336, y, 184, 28, bumpAct ? 'rgba(255,213,79,0.18)' : (act ? 'rgba(255,213,79,0.2)' : 'rgba(210,210,210,0.03)'), bumpAct ? COL.cur : (act ? COL.cur : 'rgba(210,210,210,0.16)'), bumpAct || act ? 2 : 1);
      text(`FMA_STEP(${offsets[i][0]}, ${offsets[i][1]})`, 346, y + 19, bumpAct || act ? COL.cur : '#9aa7b4', 9.5, act ? 700 : 400);
    }
    box(178, 228, 140, 26, 'rgba(255,183,77,0.05)', 'rgba(255,183,77,0.25)');
    text('BOFF 256 = padding', 188, 244, '#a58a66', 8);

    text('after 4 steps: pa += 96 B · pb += 256 B', 20, 302, bump ? COL.cur : '#c9d4df', 10.5, 600);
    text('ki = kc / 4 = 64 for KC = 256', 20, 332, '#8899a6', 10.5);
  }

  function sceneRemainder(t) {
    const active = Math.floor(t * 1.1) % 3;
    text('Leftover k steps run one FMA_STEP at a time', 20, 24, COL.bright, 12, 600, 'left', 'sans-serif');

    box(28, 88, 292, 52, 'rgba(77,176,255,0.12)', 'rgba(77,176,255,0.4)');
    text('k_iter: 64 groups of 4 k', 38, 108, COL.a, 10.5, 600);
    for (let i = 0; i < 4; i++) {
      ctx.fillStyle = 'rgba(77,176,255,0.25)';
      ctx.fillRect(38 + i * 66, 118, 60, 14);
    }

    text('k_left  (kc % 4)', 352, 74, COL.cur, 10.5, 600);
    for (let i = 0; i < 3; i++) {
      const x = 356 + i * 56;
      box(x, 88, 48, 52, i === active ? 'rgba(255,213,79,0.28)' : 'rgba(255,213,79,0.06)', i === active ? COL.cur : 'rgba(255,213,79,0.35)', i === active ? 2 : 1);
      text(`k${i}`, x + 24, 120, i === active ? COL.cur : '#b8a27e', 10.5, 600, 'center');
    }

    text('one FMA_STEP each', 28, 186, '#c9d4df', 10.5, 600);
    text('pa += 24 B · pb += 64 B', 28, 214, '#9fb0c0', 10.5);
    text('KC = 256 leaves 0; a tail block can leave 1–3', 28, 278, '#8899a6', 10);
  }

  function sceneFmaAll(t) {
    const PAIR = 4.2, BCAST_END = 1.0, FMA_END = 3.6, SLOT = 0.65;
    const tm = t % (PAIR * 3);
    const group = Math.min(2, Math.floor(tm / PAIR));
    const baseRow = group * 2;
    const c = tm - group * PAIR;
    const bcastRow = c < BCAST_END ? (c < 0.5 ? baseRow : baseRow + 1) : -1;
    let activeRow = bcastRow, activeBhalf = -1, activeReg = -1, activeSlot = -1;
    if (c >= BCAST_END && c < FMA_END) {
      activeSlot = Math.min(3, Math.floor((c - BCAST_END) / SLOT));
      activeReg = group * 4 + activeSlot;
      activeRow = baseRow + (activeSlot >= 2 ? 1 : 0);
      activeBhalf = activeSlot % 2;
    }
    const doneSlots = c < BCAST_END ? 0 : (c >= FMA_END ? 4 : Math.min(4, Math.floor((c - BCAST_END) / SLOT)));

    text('FMA_STEP: twelve FMAs per k', 20, 24, COL.bright, 12, 600, 'left', 'sans-serif');
    text(`rows ${baseRow}–${baseRow + 1} (${group + 1}/3)`, 520, 24, '#8899a6', 10.5, 500, 'right', 'sans-serif');

    const aReg2Active = (bcastRow === baseRow) || (c >= BCAST_END && c < FMA_END && activeSlot < 2);
    const aReg3Active = (bcastRow === baseRow + 1) || (c >= BCAST_END && c < FMA_END && activeSlot >= 2);
    drawRegBox(19, 38, 118, 46, 'ymm0', 'B cols 0–7', COL.b, activeBhalf === 0);
    drawRegBox(149, 38, 118, 46, 'ymm1', 'B cols 8–15', COL.b, activeBhalf === 1);
    drawRegBox(279, 38, 118, 46, 'ymm2', `A[${baseRow}, k]`, COL.a, aReg2Active);
    drawRegBox(409, 38, 118, 46, 'ymm3', `A[${baseRow + 1}, k]`, COL.a, aReg3Active);

    text('B row k', TX, 108, '#b58b52', 10.5, 500);
    for (let col = 0; col < 16; col++) {
      const half = col >= 8 ? 1 : 0;
      let fill = 'rgba(255,183,77,0.22)';
      if (activeBhalf === half) fill = COL.b;
      else if (activeBhalf !== -1) fill = 'rgba(255,183,77,0.2)';
      ctx.fillStyle = fill;
      ctx.fillRect(TX + col * CP + (col >= 8 ? HG : 0), 116, 22, 24);
    }

    text('A[:, k]', 50, 160, '#6f9fc4', 10.5, 500);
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
      const groupBase = group * 4;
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
      const reg = bcastRow === baseRow ? 2 : 3;
      asm = `vbroadcastss A[${bcastRow}, k], ymm${reg}`;
      desc = `all 8 lanes = A[${bcastRow}, k]`;
    } else if (c < FMA_END) {
      const dst = 4 + activeReg;
      const bReg = activeBhalf === 0 ? 0 : 1;
      const aReg = activeSlot >= 2 ? 3 : 2;
      const row = baseRow + (activeSlot >= 2 ? 1 : 0);
      const cols = activeBhalf === 0 ? '0–7' : '8–15';
      asm = `vfmadd231ps ymm${bReg}, ymm${aReg}, ymm${dst}`;
      desc = `ymm${dst} += ymm${bReg} × ymm${aReg} → C row ${row}, cols ${cols}`;
    } else {
      asm = 'FMA_STEP rows done';
      desc = `4 FMAs = 32 outputs for rows ${baseRow}–${baseRow + 1}`;
    }
    box(20, 338, 500, 54, 'rgba(255,255,255,0.03)', 'rgba(210,210,210,0.16)');
    text(asm, 32, 360, COL.cur, 12.5, 600);
    text(desc, 32, 381, '#aab4bf', 10.5, 400, 'left', 'sans-serif');
  }

  function sceneLookahead(t) {
    const half = (t % 2.4) < 1.2 ? 0 : 1;
    text('Lookahead loads the next k’s B row', 20, 24, COL.bright, 12, 600, 'left', 'sans-serif');
    const rows = [
      ['B row k  (already in ymm0/ymm1)', 'rgba(255,183,77,0.22)', 72, 'rgba(255,183,77,0.5)', 1],
      ['B row k+1  (loaded by lookahead)', 'rgba(255,183,77,0.55)', 120, 'rgba(255,183,77,0.5)', 2],
      ['+64 floats padding (past the panel)', 'rgba(255,213,79,0.12)', 168, 'rgba(255,213,79,0.55)', 1]
    ];
    for (const r of rows) {
      box(50, r[2], 440, 34, r[1], r[3], r[4]);
      text(r[0], 64, r[2] + 22, r[4] === 2 ? COL.bright : '#b8a27e', 10.5, r[4] === 2 ? 600 : 400);
    }

    const ph = (t * 0.8) % 1;
    arrow(190, 154, 195, 272, half === 0 ? COL.cur : 'rgba(255,213,79,0.35)', half === 0 ? 2 : 1);
    dot(190 + 5 * ph, 154 + 118 * ph, 3.5, COL.cur);
    arrow(350, 154, 345, 272, half === 1 ? COL.cur : 'rgba(255,213,79,0.35)', half === 1 ? 2 : 1);
    dot(350 - 5 * ph, 154 + 118 * ph, 3.5, COL.cur);

    drawRegBox(120, 274, 150, 50, 'ymm0', 'next B 0–7', COL.b, half === 0);
    drawRegBox(270, 274, 150, 50, 'ymm1', 'next B 8–15', COL.b, half === 1);

    text('BOFF = 256 reads one row past packed_b', 20, 384, '#9fb0c0', 10.5);
    text('+64 floats of padding make that safe', 20, 410, '#9fb0c0', 10.5);
  }

  function sceneStore(t) {
    const row = Math.floor(t * 1.1) % 6;
    text('FirstK: overwrite C with 12 stores', 20, 24, COL.bright, 12, 600, 'left', 'sans-serif');
    for (let r = 0; r < 6; r++) {
      const y = 70 + r * 58;
      const active = r === row;
      for (let half = 0; half < 2; half++) {
        const x = 30 + half * 108;
        box(x, y, 102, 38, active ? 'rgba(255,213,79,0.2)' : 'rgba(123,216,143,0.14)', active ? COL.cur : 'rgba(123,216,143,0.4)', active ? 2 : 1);
        text(`ymm${4 + r * 2 + half}`, x + 51, y + 24, active ? COL.cur : '#bfe3cd', 10, 700, 'center');
      }
      arrow(244, y + 19, 306, y + 19, active ? COL.cur : 'rgba(123,216,143,0.35)', active ? 2.5 : 1);
      box(312, y, 200, 38, active ? 'rgba(123,216,143,0.22)' : 'rgba(123,216,143,0.08)', active ? COL.cur : 'rgba(123,216,143,0.35)', active ? 2 : 1);
      text(`C row ${r}  ←  2 × 32 B`, 322, y + 24, active ? COL.bright : '#a9c9b3', 10, active ? 600 : 400);
      if (active) dot(244 + 62 * ((t * 1.1) % 1), y + 19, 4, COL.cur);
    }
    text('no C read: the 12 stores overwrite the old tile', 20, 446, '#9fb0c0', 10.5);
  }

  function sceneAccum(t) {
    text('pc > 0: add accumulators into C', 20, 24, COL.bright, 12, 600, 'left', 'sans-serif');
    const ph = (t * 0.9) % 1;
    box(24, 84, 118, 78, 'rgba(255,183,77,0.1)', 'rgba(255,183,77,0.5)');
    text('C in memory', 83, 116, COL.b, 11, 700, 'center');
    text('old partial', 83, 138, '#8899a6', 9.5, 400, 'center');

    text('+', 166, 132, COL.bright, 24, 600, 'center', 'sans-serif');

    box(190, 84, 150, 78, 'rgba(123,216,143,0.12)', 'rgba(123,216,143,0.5)');
    text('ymm4–ymm15', 265, 116, COL.c, 11, 700, 'center');
    text('accumulators', 265, 138, '#8899a6', 9.5, 400, 'center');

    arrow(344, 123, 400, 123, ph > 0.45 ? COL.cur : 'rgba(255,213,79,0.35)', 2);
    dot(344 + 54 * Math.min(1, ph * 1.8), 123, 4, COL.cur);

    box(404, 84, 116, 78, ph > 0.45 ? 'rgba(123,216,143,0.25)' : 'rgba(123,216,143,0.1)', ph > 0.45 ? COL.c : 'rgba(123,216,143,0.4)', ph > 0.45 ? 2 : 1);
    text('C in memory', 462, 116, COL.c, 11, 700, 'center');
    text('updated', 462, 138, '#8899a6', 9.5, 400, 'center');

    text('vaddps: add C to ymm · vmovups: write back', 20, 206, COL.cur, 10.5, 600);

    box(24, 246, 242, 104, 'rgba(77,176,255,0.08)', 'rgba(77,176,255,0.4)');
    text('rows 0–2', 38, 278, COL.a, 12, 700);
    text('base %[c]', 38, 306, '#c9d4df', 10.5);
    text('ldc scale 0, 1, 2', 38, 330, '#9fb0c0', 10);

    box(274, 246, 242, 104, 'rgba(255,183,77,0.08)', 'rgba(255,183,77,0.4)');
    text('rows 3–5', 288, 278, COL.b, 12, 700);
    text('base %rdx = c + 3·ldc', 288, 306, '#c9d4df', 10.5);
    text('ldc scale 0, 1, 2', 288, 330, '#9fb0c0', 10);
  }

  // ---------- Walkthrough steps ----------

  const STEPS = [
    {
      title: 'Blocking and packing',
      range: [236, 256],
      highlight: t => {
        const phase = Math.floor((t % 10) / 2.5);
        if (phase === 0) return [236, 237];
        if (phase === 1) return [239, 240, 241, 242];
        if (phase === 2) return [244, 245, 246];
        return [248, 250, 254, 256];
      },
      dur: 10000,
      explain: 'jc picks an NC = 2048 column panel and pc a KC = 256 k-block; pack_b packs that B panel once into 2 MB in L2. Each ir step packs one 6-row A strip into 6 KB in L1d for every jr call across the panel.',
      draw: sceneBlocking
    },
    {
      title: 'Edge tiles copy through edge_c',
      range: [258, 270],
      active: [259, 261, 263, 264, 266, 269],
      dur: 7000,
      explain: 'Full 6 × 16 tiles write C directly. Partial tiles stage through edge_c, a full 6 × 16 scratch tile: copy C in only when pc > 0, run the same kernel, then copy the valid mr × nr columns back. That keeps bounds checks out of the assembly.',
      draw: sceneEdge
    },
    {
      title: 'k_iter and k_left',
      range: [170, 175],
      active: [173, 174, 175],
      dur: 6500,
      explain: 'kc splits into k_iter = kc / 4 full groups of four k steps and k_left = kc % 4 leftovers. FirstK is true only for pc == 0, when C has no previous partial sum.',
      draw: sceneCounters
    },
    {
      title: 'Row pointers and C prefetch',
      range: [122, 132],
      highlight: t => {
        const c = t % 7;
        if (c < 1.4) return [123, 124];
        if (c < 2.4) return [125, 126];
        return [127, 128, 129, 130, 131, 132];
      },
      dur: 7000,
      explain: 'KERNEL_BODY loads B’s first row into ymm0 and ymm1, computes rdx = c + 3·ldc so rows 3–5 reuse rows 0–2 addressing, and prefetches all six C rows.',
      draw: sceneSetup
    },
    {
      title: 'Zero the accumulators',
      range: [133, 144],
      highlight: t => [133 + (Math.floor(t * 2) % 12)],
      dur: 6500,
      explain: 'vxorps clears ymm4 through ymm15. Each register is an 8-float block of the 6 × 16 C tile, so the K loop accumulates in registers only.',
      draw: sceneZero
    },
    {
      title: 'Four FMA_STEP calls, then advance',
      range: [149, 156],
      highlight: t => {
        const c = t % 5.6;
        if (c < 4.8) return [149 + Math.floor(c / 1.2)];
        return [153, 154, 155, 156];
      },
      dur: 6000,
      explain: 'Four FMA_STEP calls handle four k steps using A offsets 0, 24, 48, 72 and lookahead B offsets 64, 128, 192, 256. After the four calls pa += 96 B, pb += 256 B, and ki is decremented.',
      draw: sceneUnroll
    },
    {
      title: 'Remainder k loop',
      range: [158, 165],
      active: [158, 161, 162, 163, 164, 165],
      dur: 6500,
      explain: 'When kc % 4 is nonzero, the leftover 0–3 k steps run one FMA_STEP at a time, advancing pa by 24 bytes and pb by 64 bytes per step.',
      draw: sceneRemainder
    },
    {
      title: 'FMA_STEP: twelve FMAs per k',
      range: [101, 118],
      highlight: t => {
        const PAIR = 4.2, BCAST_END = 1.0, FMA_END = 3.6, SLOT = 0.65;
        const tm = t % (PAIR * 3);
        const g = Math.min(2, Math.floor(tm / PAIR));
        const c = tm - g * PAIR;
        const off = 101 + g * 6;
        if (c < 0.5) return [off];
        if (c < BCAST_END) return [off + 1];
        if (c < FMA_END) return [off + 2 + Math.min(3, Math.floor((c - BCAST_END) / SLOT))];
        return [off + 2, off + 3, off + 4, off + 5];
      },
      dur: 13000,
      explain: 'Each FMA_STEP broadcasts A into ymm2/ymm3 and runs 12 vfmadd231ps total: 4 for each row pair (0–1, 2–3, 4–5), updating ymm4–ymm15 across all 16 columns.',
      draw: sceneFmaAll
    },
    {
      title: 'Lookahead B load',
      range: [119, 120],
      highlight: t => [((t % 2.4) < 1.2) ? 119 : 120],
      dur: 6000,
      explain: 'Each FMA_STEP ends by loading the next k’s B row into ymm0 and ymm1. On the last step BOFF = 256 reads one row past packed_b; its +64 floats of padding make that safe.',
      draw: sceneLookahead
    },
    {
      title: 'FirstK: overwrite C',
      range: [175, 189],
      active: [178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189],
      dur: 7000,
      explain: 'When pc == 0, C has no old value to keep. Twelve vmovups stores (two 32-byte stores per row) overwrite C directly with the accumulators, with no C read.',
      draw: sceneStore
    },
    {
      title: 'pc > 0: add accumulators into C',
      range: [199, 222],
      highlight: t => {
        const row = Math.floor(t * 1.1) % 6;
        const base = 199 + row * 4;
        return [base, base + 1, base + 2, base + 3];
      },
      dur: 6000,
      explain: 'Rows 0–2 use base %[c] and rows 3–5 use base %rdx = c + 3·ldc, both with ldc scales 0, 1, 2. Each accumulator does vaddps then vmovups back; C is touched once per KC block.',
      draw: sceneAccum
    }
  ];

  // ---------- Widgets ----------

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
    const codeToggle = q('.mm-code-toggle');
    const stepLabel = q('.mm-step-label');
    const titleEl = q('.mm-title');
    const explainEl = q('.mm-explain');
    const layoutEl = q('.mm-layout');
    if (!canvas || !codeEl || !codeLabel || !prevBtn || !pauseBtn || !nextBtn) return;

    const w = {
      el, canvas, ctx: canvas.getContext('2d'), codeEl, codeLabel, prevBtn, pauseBtn, nextBtn,
      codeToggle, stepLabel, titleEl, explainEl, layoutEl,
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
    w.pauseBtn.addEventListener('click', () => {
      w.paused = !w.paused;
      w.pauseBtn.textContent = w.paused ? 'play' : 'pause';
    });
    if (w.codeToggle && w.layoutEl) {
      w.codeToggle.addEventListener('click', () => {
        w.codeOpen = !w.codeOpen;
        if (typeof w.layoutEl.classList.toggle === 'function') {
          w.layoutEl.classList.toggle('mm-code-open', w.codeOpen);
        }
        w.codeToggle.textContent = w.codeOpen ? 'hide code' : 'show code';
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

  const figureCodeBox = document.getElementById('microkernel-figure-code');
  const figureCodeToggle = document.querySelector('.mm-figure-code-toggle');
  if (figureCodeBox && figureCodeToggle) {
    for (const n of Array.from(SRC.keys()).sort((a, b) => a - b)) {
      const row = document.createElement('div');
      row.className = 'mm-line';
      row.dataset.line = String(n);
      const num = document.createElement('span');
      num.className = 'mm-num';
      num.textContent = String(n);
      const txt = document.createElement('span');
      txt.className = 'mm-src';
      txt.textContent = srcLine(n);
      row.appendChild(num);
      row.appendChild(txt);
      figureCodeBox.appendChild(row);
    }
    const figureEl = figureCodeToggle.closest('.mm-figure');
    figureCodeToggle.addEventListener('click', () => {
      const open = figureEl.classList.toggle('mm-code-open');
      figureCodeToggle.textContent = open ? 'hide code' : 'show code';
      figureCodeToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  }

  function frame(ts) {
    for (const w of widgets) {
      if (!w.last) w.last = ts;
      const dtMs = Math.min(80, ts - w.last);
      w.last = ts;
      if (w.paused || !w.visible) continue;
      w.t += dtMs / 1000;
      const step = STEPS[w.stepList[w.pos]];
      const dur = step.dur || 7000;
      if (w.t * 1000 >= dur) {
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
