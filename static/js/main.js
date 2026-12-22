/**
 * main.js
 * Initializes dashboard/batch charts and adds lightweight drag-and-drop polish.
 */

function renderAllCharts() {
  const dataEl = document.getElementById("edupredict-chart-data");
  if (!dataEl) return;

  let payload = {};
  try {
    payload = JSON.parse(dataEl.textContent || "{}");
  } catch (err) {
    console.warn("Could not parse chart data:", err);
    return;
  }

  if (payload.distribution) {
    drawBarChart("distributionChart", payload.distribution);
    drawBarChart("batchDistributionChart", payload.distribution);
  }
  if (payload.scatter_sample) {
    drawScatterChart("scatterChart", payload.scatter_sample);
  }
  if (payload.feature_impacts) {
    drawHorizontalImpactChart("featureImpactChart", payload.feature_impacts);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  renderAllCharts();

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(renderAllCharts, 120);
  });

  // Drag & drop highlight on batch upload box
  const dropZone = document.getElementById("uploadBox");
  const fileInput = document.getElementById("batchFileInput");
  if (dropZone && fileInput) {
    ["dragenter", "dragover"].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.remove("drag-over");
      });
    });
    dropZone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files.length > 0) {
        fileInput.files = e.dataTransfer.files;
      }
    });
  }
});
