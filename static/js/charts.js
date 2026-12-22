/**
 * charts.js
 * Lightweight, self-contained HTML5 Canvas charts for EduPredict.
 * Requires no external CDN so charts work reliably offline.
 */

const LEVEL_COLORS = {
  "Needs Improvement": "#dc2626",
  "Average": "#d97706",
  "Good": "#2563eb",
  "Excellent": "#059669",
};

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(rect.width, 280);
  const height = Math.max(rect.height, 220);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

function drawBarChart(canvasId, distribution) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !distribution) return;

  const { ctx, width, height } = setupCanvas(canvas);
  const labels = ["Needs Improvement", "Average", "Good", "Excellent"];
  const shortLabels = ["Needs Imp.", "Average", "Good", "Excellent"];
  const values = labels.map((l) => Number(distribution[l] || 0));
  const maxVal = Math.max(...values, 1);
  const stepSize = Math.max(1, Math.ceil(maxVal / 4));
  const yMax = stepSize * 4;
  const tickCount = Math.min(4, Math.ceil(maxVal / stepSize));
  const scaledMax = tickCount * stepSize;

  const pad = { top: 28, right: 20, bottom: 44, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  // Gridlines (clean unique integers)
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b";
  ctx.font = "11px -apple-system, Segoe UI, Arial, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  for (let i = 0; i <= tickCount; i++) {
    const val = i * stepSize;
    const y = pad.top + plotH - (val / scaledMax) * plotH;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(String(val), pad.left - 8, y);
  }

  // Bars
  const slotW = plotW / labels.length;
  const barW = Math.min(58, slotW * 0.56);

  labels.forEach((label, i) => {
    const val = values[i];
    const barH = (val / scaledMax) * plotH;
    const x = pad.left + i * slotW + (slotW - barW) / 2;
    const y = pad.top + plotH - barH;

    ctx.fillStyle = LEVEL_COLORS[label];
    ctx.beginPath();
    const r = 6;
    if (barH > r) {
      ctx.moveTo(x + r, y);
      ctx.lineTo(x + barW - r, y);
      ctx.quadraticCurveTo(x + barW, y, x + barW, y + r);
      ctx.lineTo(x + barW, pad.top + plotH);
      ctx.lineTo(x, pad.top + plotH);
      ctx.lineTo(x, y + r);
      ctx.quadraticCurveTo(x, y, x + r, y);
    } else {
      ctx.rect(x, y, barW, Math.max(barH, 2));
    }
    ctx.fill();

    // Value label on top
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 12px -apple-system, Segoe UI, Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(String(val), x + barW / 2, y - 5);

    // X label
    ctx.fillStyle = "#475569";
    ctx.font = "11px -apple-system, Segoe UI, Arial, sans-serif";
    ctx.textBaseline = "top";
    ctx.fillText(shortLabels[i], x + barW / 2, pad.top + plotH + 10);
  });
}

function drawScatterChart(canvasId, points) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !points || !points.length) return;

  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 20, right: 20, bottom: 44, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xMin = 0;
  const xMax = Math.max(36, Math.ceil(Math.max(...points.map((p) => p.study_hours)) / 5) * 5);
  const yMin = 0;
  const yMax = 100;

  // Gridlines
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b";
  ctx.font = "11px -apple-system, Segoe UI, Arial, sans-serif";

  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let yVal = 0; yVal <= 100; yVal += 25) {
    const y = pad.top + plotH - ((yVal - yMin) / (yMax - yMin)) * plotH;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(String(yVal), pad.left - 8, y);
  }

  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let xVal = 0; xVal <= xMax; xVal += Math.round(xMax / 4)) {
    const x = pad.left + ((xVal - xMin) / (xMax - xMin)) * plotW;
    ctx.fillText(`${xVal}h`, x, pad.top + plotH + 8);
  }

  // Axis titles
  ctx.fillStyle = "#475569";
  ctx.font = "600 11px -apple-system, Segoe UI, Arial, sans-serif";
  ctx.fillText("Weekly Study Hours", pad.left + plotW / 2, height - 15);

  // Simple linear trend line
  const n = points.length;
  const sumX = points.reduce((s, p) => s + p.study_hours, 0);
  const sumY = points.reduce((s, p) => s + p.final_marks, 0);
  const sumXY = points.reduce((s, p) => s + p.study_hours * p.final_marks, 0);
  const sumX2 = points.reduce((s, p) => s + p.study_hours * p.study_hours, 0);
  const denom = n * sumX2 - sumX * sumX;
  if (denom !== 0) {
    const slope = (n * sumXY - sumX * sumY) / denom;
    const intercept = (sumY - slope * sumX) / n;
    const y1 = Math.max(0, Math.min(100, intercept + slope * xMin));
    const y2 = Math.max(0, Math.min(100, intercept + slope * xMax));
    ctx.strokeStyle = "#4f46e5";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top + plotH - (y1 / 100) * plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH - (y2 / 100) * plotH);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Points
  points.forEach((pt) => {
    const x = pad.left + ((pt.study_hours - xMin) / (xMax - xMin)) * plotW;
    const y = pad.top + plotH - ((pt.final_marks - yMin) / (yMax - yMin)) * plotH;
    ctx.beginPath();
    ctx.arc(x, y, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = LEVEL_COLORS[pt.level] || "#4f46e5";
    ctx.globalAlpha = 0.78;
    ctx.fill();
  });
  ctx.globalAlpha = 1;
}

function drawHorizontalImpactChart(canvasId, impacts) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !impacts || !impacts.length) return;

  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 16, right: 48, bottom: 26, left: 165 };
  const plotW = Math.max(width - pad.left - pad.right, 80);
  const plotH = height - pad.top - pad.bottom;

  const maxVal = Math.max(...impacts.map((d) => d.abs_impact), 0.1);
  const rowH = plotH / impacts.length;
  const barH = Math.min(18, rowH * 0.62);

  impacts.forEach((item, i) => {
    const centerY = pad.top + i * rowH + rowH / 2;
    const barW = (item.abs_impact / maxVal) * plotW;

    // Label
    ctx.fillStyle = "#334155";
    ctx.font = "11px -apple-system, Segoe UI, Arial, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(item.label, pad.left - 10, centerY);

    // Track
    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(pad.left, centerY - barH / 2, plotW, barH);

    // Bar
    ctx.fillStyle = item.coefficient >= 0 ? "#4f46e5" : "#dc2626";
    ctx.fillRect(pad.left, centerY - barH / 2, barW, barH);

    // Value
    ctx.fillStyle = "#0f172a";
    ctx.font = "600 11px -apple-system, Segoe UI, Arial, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`+${item.abs_impact.toFixed(2)}`, pad.left + barW + 6, centerY);
  });

  ctx.fillStyle = "#64748b";
  ctx.font = "11px -apple-system, Segoe UI, Arial, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Standardized Regression Coefficient Magnitude", pad.left + plotW / 2, height - 10);
}
