// Plain vanilla JS - no build step, no node_modules, no bundler. Open this
// file via a tiny static server (see README) and it talks directly to the
// FastAPI backend over fetch(). This keeps total RAM/CPU footprint on the
// frontend side effectively zero, which matters when the backend alone is
// already running a CNN inference loop on the same machine.

const API_BASE = "";

const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");
const dropzoneText = document.getElementById("dropzone-text");
const preview = document.getElementById("preview");
const analyzeBtn = document.getElementById("analyze-btn");
const statusEl = document.getElementById("status");
const resultsSection = document.getElementById("results");

const heatmapImg = document.getElementById("heatmap-img");
const regionText = document.getElementById("region-text");
const pathologyList = document.getElementById("pathology-list");
const uncertaintyFill = document.getElementById("uncertainty-fill");
const uncertaintyText = document.getElementById("uncertainty-text");
const deferBanner = document.getElementById("defer-banner");
const reportText = document.getElementById("report-text");

let selectedFile = null;

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  selectedFile = file;
  dropzoneText.textContent = file.name;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  analyzeBtn.disabled = false;
  statusEl.textContent = "";
  resultsSection.hidden = true;
});

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  analyzeBtn.disabled = true;
  statusEl.textContent = "Running inference on CPU — this can take a few seconds...";
  resultsSection.hidden = true;

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const res = await fetch(`${API_BASE}/api/analyze`, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Request failed with status ${res.status}`);
    }

    const data = await res.json();
    renderResults(data);
    statusEl.textContent = "";
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}. Is the backend running at ${API_BASE}?`;
  } finally {
    analyzeBtn.disabled = false;
  }
});

function renderResults(data) {
  heatmapImg.src = `data:image/png;base64,${data.heatmap_overlay_png_base64}`;
  regionText.textContent = `Model attention concentrated in: ${data.region_description}`;

  pathologyList.innerHTML = "";
  data.pathologies.slice(0, 8).forEach((p) => {
    const row = document.createElement("div");
    row.className = "pathology-row";
    row.innerHTML = `
      <span class="label">${p.label}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${(p.probability * 100).toFixed(0)}%"></span></span>
      <span class="pct">${(p.probability * 100).toFixed(0)}%</span>
    `;
    pathologyList.appendChild(row);
  });

  const entropyPct = Math.min(100, (data.predictive_entropy / 0.3) * 100);
  uncertaintyFill.style.width = `${entropyPct}%`;
  uncertaintyText.textContent =
    `Predictive entropy: ${data.predictive_entropy.toFixed(3)} ` +
    `(averaged over ${data.mc_dropout_passes} stochastic forward passes)`;
  deferBanner.hidden = !data.high_uncertainty;

  reportText.textContent = data.report_text;

  resultsSection.hidden = false;
}
