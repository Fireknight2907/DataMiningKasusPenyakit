/* Script sederhana untuk komunikasi dengan backend Flask (/api/analyze) dan grafik Plotly */

let stateData = null;
let currentDataView = "raw";

const PLOT_CFG = { responsive: true, displaylogo: false };

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setStatus(text, isError = false) {
  const el = document.getElementById("statusMsg");
  if (!text) {
    el.classList.add("hidden");
    el.classList.remove("error");
    return;
  }
  el.textContent = text;
  el.classList.remove("hidden");
  el.classList.toggle("error", isError);
}

function resizeVisibleCharts() {
  const panel = document.querySelector(".tab-panel.active");
  if (!panel || typeof Plotly === "undefined") return;
  panel.querySelectorAll(".chart-box").forEach((el) => {
    if (el.data) Plotly.Plots.resize(el);
  });
}

async function runAnalysis() {
  const btn = document.getElementById("runBtn");
  btn.disabled = true;
  setStatus("Sedang memproses K-Means & Hierarchical di Python...");

  try {
    const formData = new FormData();
    formData.append("imputation", document.getElementById("imputationSelect").value);
    formData.append("scaler", document.getElementById("scalerSelect").value);
    formData.append("k", document.getElementById("kSelect").value);

    const fileInput = document.getElementById("fileInput");
    if (fileInput.files.length > 0) {
      formData.append("file", fileInput.files[0]);
    }

    const res = await fetch("/api/analyze", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok || data.status !== "ok") {
      throw new Error(data.message || "Gagal memproses data.");
    }

    stateData = data;
    setStatus("");
    renderAll(data);
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

function renderAll(data) {
  renderDataTab(data);
  renderElbowTab(data);
  renderKmeansTab(data);
  renderCompareTab(data);
  setTimeout(resizeVisibleCharts, 40);
}

/* TAB 1: DATA & PRA-PEMROSESAN */
function renderDataTab(data) {
  const { meta, summary } = data;
  document.getElementById("dataKpis").innerHTML = `
    <div class="stat-card"><div class="stat-label">Dataset</div><div class="stat-value" style="font-size:1.05rem;">${esc(meta.dataset_name)}</div></div>
    <div class="stat-card"><div class="stat-label">Jumlah Provinsi</div><div class="stat-value">${meta.n_provinces}</div></div>
    <div class="stat-card"><div class="stat-label">Missing Value ('—')</div><div class="stat-value">${meta.total_missing}</div></div>
    <div class="stat-card"><div class="stat-label">Pra-pemrosesan</div><div class="stat-value" style="font-size:1rem;">${esc(meta.imputation_method)} + ${esc(meta.scaler_method)}</div></div>
  `;

  const sumRows = summary
    .map(
      (s, i) => `
      <tr>
        <td class="num">${i + 1}</td>
        <td><strong>${esc(s.attribute)}</strong></td>
        <td class="num">${s.missing}</td>
        <td class="num">${s.outliers}</td>
        <td class="num">${s.missing > 0 ? s.fill_value.toFixed(2) : "—"}</td>
      </tr>`
    )
    .join("");

  document.getElementById("summaryTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>No</th>
          <th>Nama Atribut</th>
          <th>Missing Value</th>
          <th>Outlier (IQR)</th>
          <th>Nilai Imputasi (${esc(meta.imputation_method)})</th>
        </tr>
      </thead>
      <tbody>${sumRows}</tbody>
    </table>
  `;

  renderMainDataTable();
}

function renderMainDataTable() {
  if (!stateData) return;
  const { meta, raw_rows, provinces } = stateData;
  const noteEl = document.getElementById("dataViewNote");
  const headCols = meta.short_labels.map((lbl) => `<th>${esc(lbl)}</th>`).join("");
  let body = "";

  if (currentDataView === "raw") {
    noteEl.textContent = "Menampilkan data asli BPS 2025 sebelum pra-pemrosesan (simbol '—' menandakan data kosong).";
    body = raw_rows
      .map((r, i) => {
        const vals = meta.feature_cols.map((c) => `<td class="num">${esc(r[c] || "—")}</td>`).join("");
        return `<tr><td class="num">${i + 1}</td><td><strong>${esc(r[meta.province_col])}</strong></td>${vals}</tr>`;
      })
      .join("");
  } else if (currentDataView === "imputed") {
    noteEl.textContent = `Data setelah imputasi ${meta.imputation_method}. Sel berwarna kuning adalah nilai kosong ('—') yang telah diisi.`;
    body = provinces
      .map((p, i) => {
        const vals = p.values
          .map((v, j) => `<td class="num ${p.was_missing[j] ? "imputed" : ""}">${v.toFixed(2)}</td>`)
          .join("");
        return `<tr><td class="num">${i + 1}</td><td><strong>${esc(p.province)}</strong></td>${vals}</tr>`;
      })
      .join("");
  } else {
    noteEl.textContent = `Data setelah normalisasi menggunakan ${meta.scaler_method} (siap dihitung jarak Euclidean oleh K-Means).`;
    body = provinces
      .map((p, i) => {
        const vals = p.scaled.map((v) => `<td class="num">${v.toFixed(4)}</td>`).join("");
        return `<tr><td class="num">${i + 1}</td><td><strong>${esc(p.province)}</strong></td>${vals}</tr>`;
      })
      .join("");
  }

  document.getElementById("mainDataTableWrap").innerHTML = `
    <table>
      <thead><tr><th>No</th><th>${esc(meta.province_col)}</th>${headCols}</tr></thead>
      <tbody>${body}</tbody>
    </table>
  `;
}

/* TAB 2: METODE ELBOW */
function renderElbowTab(data) {
  const { meta, elbow } = data;

  Plotly.newPlot(
    "elbowChart",
    [
      {
        type: "scatter",
        mode: "lines+markers+text",
        x: elbow.map((e) => e.k),
        y: elbow.map((e) => e.inertia),
        text: elbow.map((e) => e.inertia.toFixed(1)),
        textposition: "top center",
        line: { color: "#2563EB", width: 2.5 },
        marker: { size: 8, color: "#1D4ED8" },
      },
    ],
    {
      margin: { l: 55, r: 20, t: 20, b: 45 },
      xaxis: { title: "Jumlah Cluster (k)", dtick: 1 },
      yaxis: { title: "Inertia (WCSS)" },
      shapes: [
        {
          type: "line",
          x0: meta.k,
          x1: meta.k,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#DC2626", width: 1.8, dash: "dash" },
        },
      ],
    },
    PLOT_CFG
  );

  const rows = elbow
    .map(
      (e) => `
      <tr style="${e.k === meta.k ? "background:#eff6ff;font-weight:700;" : ""}">
        <td class="num">k = ${e.k}${e.k === meta.k ? " (Dipilih)" : ""}</td>
        <td class="num">${e.inertia.toFixed(2)}</td>
        <td class="num">${e.silhouette.toFixed(4)}</td>
        <td class="num">${e.time_ms.toFixed(3)} ms</td>
      </tr>`
    )
    .join("");

  document.getElementById("elbowTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Jumlah Cluster (k)</th>
          <th>Inertia (WCSS)</th>
          <th>Silhouette Score</th>
          <th>Processing Time</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

/* TAB 3: HASIL K-MEANS */
function renderKmeansTab(data) {
  const { meta, kmeans, provinces } = data;

  document.getElementById("kmeansKpis").innerHTML = `
    <div class="stat-card"><div class="stat-label">Jumlah Cluster (k)</div><div class="stat-value">${kmeans.k} Cluster</div></div>
    <div class="stat-card"><div class="stat-label">Silhouette Score</div><div class="stat-value">${kmeans.silhouette.toFixed(4)}</div></div>
    <div class="stat-card"><div class="stat-label">Inertia (WCSS)</div><div class="stat-value">${kmeans.inertia.toFixed(2)}</div></div>
    <div class="stat-card"><div class="stat-label">Processing Time</div><div class="stat-value">${kmeans.time_ms.toFixed(3)} ms</div></div>
  `;

  // Scatter Plot PCA 2D sederhana + Centroid
  const traces = [];
  for (let cid = 1; cid <= kmeans.k; cid++) {
    const pts = provinces.filter((p) => p.kmeans_cluster === cid);
    traces.push({
      type: "scatter",
      mode: "markers+text",
      name: `Cluster ${cid} (${pts.length})`,
      x: pts.map((p) => p.pca_x),
      y: pts.map((p) => p.pca_y),
      text: pts.map((p) => p.province),
      textposition: "top center",
      textfont: { size: 9 },
      marker: { size: 10, color: pts[0]?.kmeans_color || "#2563EB" },
    });
  }

  traces.push({
    type: "scatter",
    mode: "markers+text",
    name: "Centroid",
    x: kmeans.centroids_2d.map((c) => c.x),
    y: kmeans.centroids_2d.map((c) => c.y),
    text: kmeans.centroids_2d.map((c) => c.label),
    textposition: "bottom center",
    marker: {
      symbol: "star",
      size: 16,
      color: kmeans.centroids_2d.map((c) => c.color),
      line: { color: "#0f172a", width: 1.5 },
    },
  });

  Plotly.newPlot(
    "pcaChart",
    traces,
    {
      margin: { l: 55, r: 20, t: 15, b: 55 },
      xaxis: { title: `PC1 (${kmeans.pca_variance_pct[0]}% varians)` },
      yaxis: { title: `PC2 (${kmeans.pca_variance_pct[1]}% varians)` },
      legend: { orientation: "h", y: -0.2, x: 0.5, xanchor: "center" },
    },
    PLOT_CFG
  );

  // Tabel rata-rata tiap cluster
  const headCols = meta.short_labels.map((l) => `<th>${esc(l)}</th>`).join("");
  const meanRows = kmeans.cluster_means
    .map((cm) => {
      const cells = cm.means.map((v) => `<td class="num">${v.toFixed(2)}</td>`).join("");
      return `
        <tr>
          <td><span class="tag" style="background:${cm.color};">${esc(cm.cluster)}</span></td>
          <td class="num">${cm.count} provinsi</td>
          ${cells}
        </tr>`;
    })
    .join("");

  document.getElementById("clusterMeansWrap").innerHTML = `
    <table>
      <thead><tr><th>Cluster</th><th>Anggota</th>${headCols}</tr></thead>
      <tbody>${meanRows}</tbody>
    </table>
  `;

  // Tabel 38 provinsi
  const sorted = [...provinces].sort((a, b) =>
    a.kmeans_cluster !== b.kmeans_cluster
      ? a.kmeans_cluster - b.kmeans_cluster
      : a.province.localeCompare(b.province)
  );
  const provRows = sorted
    .map((p, i) => {
      const cells = p.values.map((v) => `<td class="num">${v.toFixed(2)}</td>`).join("");
      return `
        <tr>
          <td class="num">${i + 1}</td>
          <td><strong>${esc(p.province)}</strong></td>
          <td><span class="tag" style="background:${p.kmeans_color};">Cluster ${p.kmeans_cluster}</span></td>
          ${cells}
        </tr>`;
    })
    .join("");

  document.getElementById("kmeansTableWrap").innerHTML = `
    <table>
      <thead><tr><th>No</th><th>${esc(meta.province_col)}</th><th>Cluster</th>${headCols}</tr></thead>
      <tbody>${provRows}</tbody>
    </table>
  `;
}

/* TAB 4: PEMBANDING HIERARCHICAL */
function renderCompareTab(data) {
  const { meta, kmeans, hierarchical, provinces } = data;

  document.getElementById("compareTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Metode</th>
          <th>Parameter</th>
          <th>Silhouette Score</th>
          <th>Processing Time</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>K-Means (Usulan)</strong></td>
          <td>k = ${kmeans.k}, Euclidean Centroid (${kmeans.n_iter} iterasi)</td>
          <td class="num"><strong>${kmeans.silhouette.toFixed(4)}</strong></td>
          <td class="num"><strong>${kmeans.time_ms.toFixed(3)} ms</strong></td>
        </tr>
        <tr>
          <td><strong>Hierarchical Agglomerative (Pembanding)</strong></td>
          <td>k = ${hierarchical.k}, Euclidean Distance, Ward Linkage</td>
          <td class="num"><strong>${hierarchical.silhouette.toFixed(4)}</strong></td>
          <td class="num"><strong>${hierarchical.time_ms.toFixed(3)} ms</strong></td>
        </tr>
      </tbody>
    </table>
  `;

  const labels = ["K-Means", "Hierarchical (Ward)"];
  const colors = ["#2563EB", "#7C3AED"];

  Plotly.newPlot(
    "compSilChart",
    [
      {
        type: "bar",
        x: labels,
        y: [kmeans.silhouette, hierarchical.silhouette],
        text: [kmeans.silhouette.toFixed(4), hierarchical.silhouette.toFixed(4)],
        textposition: "outside",
        marker: { color: colors },
        width: 0.45,
      },
    ],
    {
      margin: { l: 50, r: 15, t: 25, b: 35 },
      yaxis: { title: "Silhouette Score", range: [0, Math.min(1.05, Math.max(kmeans.silhouette, hierarchical.silhouette) + 0.16)] },
    },
    PLOT_CFG
  );

  const maxT = Math.max(kmeans.time_ms, hierarchical.time_ms);
  Plotly.newPlot(
    "compTimeChart",
    [
      {
        type: "bar",
        x: labels,
        y: [kmeans.time_ms, hierarchical.time_ms],
        text: [`${kmeans.time_ms.toFixed(3)} ms`, `${hierarchical.time_ms.toFixed(3)} ms`],
        textposition: "outside",
        marker: { color: colors },
        width: 0.45,
      },
    ],
    {
      margin: { l: 50, r: 15, t: 25, b: 35 },
      yaxis: { title: "Waktu (ms)", range: [0, maxT * 1.3 + 0.5] },
    },
    PLOT_CFG
  );

  const sbsRows = provinces
    .map(
      (p, i) => `
      <tr>
        <td class="num">${i + 1}</td>
        <td><strong>${esc(p.province)}</strong></td>
        <td><span class="tag" style="background:${p.kmeans_color};">Cluster ${p.kmeans_cluster}</span></td>
        <td><span class="tag" style="background:${p.hier_color};">Cluster ${p.hier_cluster}</span></td>
      </tr>`
    )
    .join("");

  document.getElementById("sideBySideWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>No</th>
          <th>${esc(meta.province_col)}</th>
          <th>Cluster K-Means</th>
          <th>Cluster Hierarchical (Ward)</th>
        </tr>
      </thead>
      <tbody>${sbsRows}</tbody>
    </table>
  `;
}

function exportCsv() {
  if (!stateData) return;
  const { meta, provinces } = stateData;
  const headers = [meta.province_col, "Cluster_KMeans", "Cluster_Hierarchical", ...meta.feature_cols];
  const escCsv = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  const lines = [headers.map(escCsv).join(",")];

  [...provinces]
    .sort((a, b) => a.kmeans_cluster - b.kmeans_cluster || a.province.localeCompare(b.province))
    .forEach((p) => {
      lines.push([p.province, `Cluster ${p.kmeans_cluster}`, `Cluster ${p.hier_cluster}`, ...p.values].map(escCsv).join(","));
    });

  const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `hasil_kmeans_k${meta.k}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
      setTimeout(resizeVisibleCharts, 30);
    });
  });

  document.querySelectorAll(".mini-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mini-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentDataView = btn.dataset.view;
      renderMainDataTable();
    });
  });

  document.getElementById("runBtn").addEventListener("click", runAnalysis);
  document.getElementById("imputationSelect").addEventListener("change", runAnalysis);
  document.getElementById("scalerSelect").addEventListener("change", runAnalysis);
  document.getElementById("kSelect").addEventListener("change", runAnalysis);
  document.getElementById("fileInput").addEventListener("change", runAnalysis);
  document.getElementById("exportCsvBtn").addEventListener("click", exportCsv);

  window.addEventListener("resize", () => setTimeout(resizeVisibleCharts, 100));
  runAnalysis();
});
