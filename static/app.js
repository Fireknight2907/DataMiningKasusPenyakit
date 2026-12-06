/* Frontend interaktif untuk Dashboard Clustering Penyakit Provinsi (BPS 2025) */

let currentData = null;

const PLOTLY_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ["lasso2d", "select2d"],
};

const FONT_FAMILY = "Plus Jakarta Sans, Segoe UI, sans-serif";

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtNum(val, digits = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function setLoading(isLoading) {
  const bar = document.getElementById("loadingBar");
  const btn = document.getElementById("runBtn");
  bar.classList.toggle("hidden", !isLoading);
  btn.disabled = isLoading;
  btn.textContent = isLoading ? "⏳ Memproses..." : "▶ Jalankan Analisis Python";
}

function showError(msg) {
  const box = document.getElementById("errorAlert");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = `Terjadi kesalahan: ${msg}`;
  box.classList.remove("hidden");
}

function resizeChartsInActiveTab() {
  const activePanel = document.querySelector(".tab-panel.active");
  if (!activePanel || typeof Plotly === "undefined") return;
  activePanel.querySelectorAll(".plotly-chart, .boxplot-item").forEach((el) => {
    if (el.data) {
      Plotly.Plots.resize(el);
    }
  });
}

async function runAnalysis() {
  showError("");
  setLoading(true);

  try {
    const sourceMode = document.querySelector('input[name="dataSource"]:checked').value;
    const imputation = document.getElementById("imputationSelect").value;
    const scaler = document.getElementById("scalerSelect").value;
    const k = document.getElementById("kSlider").value;
    const randomState = document.getElementById("seedInput").value;
    const fileInput = document.getElementById("datasetFile");

    const formData = new FormData();
    formData.append("imputation", imputation);
    formData.append("scaler", scaler);
    formData.append("k", k);
    formData.append("random_state", randomState);

    if (sourceMode === "upload" && fileInput.files.length > 0) {
      formData.append("file", fileInput.files[0]);
    }

    const res = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();

    if (!res.ok || data.status !== "ok") {
      throw new Error(data.message || "Gagal memproses analisis di server Python.");
    }

    currentData = data;
    renderAll(data);
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
}

function renderAll(data) {
  document.getElementById("datasetStatusChip").textContent =
    `✓ ${data.meta.dataset_name} • k = ${data.meta.selected_k}`;

  renderTabEda(data);
  renderTabPreprocessing(data);
  renderTabElbow(data);
  renderTabKmeans(data);
  renderTabCompare(data);
  renderTabPriority(data);

  setTimeout(resizeChartsInActiveTab, 60);
}

/* ========================================================================== */
/* TAB 1: DATASET & EDA                                                       */
/* ========================================================================== */
function renderTabEda(data) {
  const { meta, eda } = data;

  document.getElementById("edaKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Jumlah Provinsi</div>
      <div class="kpi-value">${meta.n_provinces}</div>
      <div class="kpi-delta">Diproses utuh (Unsupervised)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Atribut Penyakit Menular</div>
      <div class="kpi-value">${meta.n_features}</div>
      <div class="kpi-delta">TBC, HIV/AIDS, Kusta, Malaria, DBD</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Total Missing Value ('—')</div>
      <div class="kpi-value">${meta.total_missing}</div>
      <div class="kpi-delta">Ditangani pada tahap imputasi</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Sumber Publikasi</div>
      <div class="kpi-value">BPS 2025</div>
      <div class="kpi-delta">Data Sekunder Resmi</div>
    </div>
  `;

  // Tabel 3.1 Ringkasan Kualitas Data
  const sumRows = eda.summary_table
    .map(
      (r) => `
      <tr>
        <td class="num">${r.no}</td>
        <td><strong>${escapeHtml(r.attribute)}</strong></td>
        <td class="num">${r.instances}</td>
        <td>${escapeHtml(r.dtype)}</td>
        <td><span class="${r.missing_count > 0 ? "badge-warn" : "badge-ok"}">${escapeHtml(r.missing)}</span></td>
        <td>${escapeHtml(r.duplicate)}</td>
        <td>${escapeHtml(r.noise)}</td>
        <td><span class="${String(r.outlier).startsWith("Ada") ? "badge-warn" : "badge-ok"}">${escapeHtml(r.outlier)}</span></td>
      </tr>
    `
    )
    .join("");

  document.getElementById("summaryTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>No</th>
          <th>Nama Atribut</th>
          <th>Instance</th>
          <th>Tipe Data</th>
          <th>Missing Value</th>
          <th>Duplicate</th>
          <th>Noise</th>
          <th>Outlier (IQR)</th>
        </tr>
      </thead>
      <tbody>${sumRows}</tbody>
    </table>
  `;

  // Tabel 3.2 Data Mentah
  const allCols = [meta.province_col, ...meta.feature_cols];
  const rawHead = `<tr><th>No</th>${allCols
    .map((c) => `<th>${escapeHtml(meta.short_labels[c] || c)}</th>`)
    .join("")}</tr>`;
  const rawBody = eda.raw_rows
    .map((row, idx) => {
      const cells = allCols
        .map((c, ci) => {
          const val = row[c] || "—";
          return `<td class="${ci > 0 ? "num" : ""}">${escapeHtml(val)}</td>`;
        })
        .join("");
      return `<tr><td class="num">${idx + 1}</td>${cells}</tr>`;
    })
    .join("");

  document.getElementById("rawTableWrap").innerHTML = `
    <table><thead>${rawHead}</thead><tbody>${rawBody}</tbody></table>
  `;

  // Statistik Deskriptif
  const descBody = eda.descriptive_stats
    .map(
      (s) => `
      <tr>
        <td><strong>${escapeHtml(s.short_label)}</strong></td>
        <td class="num">${s.count}</td>
        <td class="num">${fmtNum(s.mean)}</td>
        <td class="num">${fmtNum(s.std)}</td>
        <td class="num">${fmtNum(s.min)}</td>
        <td class="num">${fmtNum(s.q25)}</td>
        <td class="num">${fmtNum(s.median)}</td>
        <td class="num">${fmtNum(s.q75)}</td>
        <td class="num">${fmtNum(s.max)}</td>
      </tr>
    `
    )
    .join("");

  document.getElementById("descTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Indikator Penyakit</th>
          <th>Count</th>
          <th>Mean</th>
          <th>Std</th>
          <th>Min</th>
          <th>25% (Q1)</th>
          <th>50% (Median)</th>
          <th>75% (Q3)</th>
          <th>Max</th>
        </tr>
      </thead>
      <tbody>${descBody}</tbody>
    </table>
  `;

  // Grid Boxplot Outlier
  const grid = document.getElementById("boxplotGrid");
  grid.innerHTML = "";
  const boxColors = ["#2563EB", "#059669", "#7C3AED", "#D97706", "#DC2626", "#0891B2"];

  eda.boxplot_series.forEach((series, idx) => {
    const div = document.createElement("div");
    div.className = "boxplot-item";
    div.id = `boxplot_${idx}`;
    grid.appendChild(div);

    Plotly.newPlot(
      div,
      [
        {
          type: "box",
          x: series.values,
          text: series.provinces,
          name: series.short_label,
          boxpoints: "outliers",
          marker: { color: boxColors[idx % boxColors.length], size: 7 },
          line: { color: boxColors[idx % boxColors.length], width: 2 },
          hovertemplate: "<b>%{text}</b><br>Nilai: %{x:.2f}<extra></extra>",
        },
      ],
      {
        title: {
          text: `${series.short_label} (${series.outlier_count} outlier)`,
          font: { size: 12, family: FONT_FAMILY, color: "#0f172a" },
        },
        margin: { l: 18, r: 18, t: 36, b: 30 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "#ffffff",
        yaxis: { showticklabels: false },
        xaxis: { gridcolor: "#e2e8f0", tickfont: { size: 10 } },
        showlegend: false,
      },
      PLOTLY_CONFIG
    );
  });
}

/* ========================================================================== */
/* TAB 2: PRA-PEMROSESAN DATA                                                 */
/* ========================================================================== */
function renderTabPreprocessing(data) {
  const { meta, preprocessing } = data;

  document.getElementById("prepConfigNote").innerHTML = `
    <strong>Konfigurasi Aktif (Bab 3.5 Experimental Setup):</strong>
    Imputasi <em>Missing Value</em> menggunakan <strong>${escapeHtml(meta.imputation_method)}</strong>
    dan normalisasi skala menggunakan <strong>${escapeHtml(meta.scaler_method)}</strong>
    agar perhitungan jarak Euclidean pada K-Means tidak didominasi atribut berskala ribuan
    (seperti <em>HIV/AIDS Kasus Baru</em>).
  `;

  const impContainer = document.getElementById("imputationMetrics");
  if (preprocessing.imputation_summary.length === 0) {
    impContainer.innerHTML = `<div class="kpi-card"><div class="kpi-label">Status</div><div class="kpi-value">0 Missing Value</div></div>`;
  } else {
    impContainer.innerHTML = preprocessing.imputation_summary
      .map(
        (item) => `
        <div class="kpi-card">
          <div class="kpi-label">${escapeHtml(item.short_label)} (${item.missing_count} kosong)</div>
          <div class="kpi-value">${fmtNum(item.fill_value)}</div>
          <div class="kpi-delta">Diisi dengan ${escapeHtml(meta.imputation_method)}</div>
        </div>
      `
      )
      .join("");
  }

  // Tabel Setelah Imputasi (highlight kuning sel bekas missing)
  const colHeaders = meta.feature_cols
    .map((c) => `<th>${escapeHtml(meta.short_labels[c] || c)}</th>`)
    .join("");

  const impBody = preprocessing.imputed_rows
    .map((row, idx) => {
      const cells = row.cells
        .map(
          (cell) =>
            `<td class="num ${cell.was_missing ? "cell-imputed" : ""}" title="${
              cell.was_missing ? "Nilai hasil imputasi (sebelumnya '—')" : ""
            }">${fmtNum(cell.value)}</td>`
        )
        .join("");
      return `<tr><td class="num">${idx + 1}</td><td><strong>${escapeHtml(row.province)}</strong></td>${cells}</tr>`;
    })
    .join("");

  document.getElementById("imputedTableWrap").innerHTML = `
    <table>
      <thead><tr><th>No</th><th>${escapeHtml(meta.province_col)}</th>${colHeaders}</tr></thead>
      <tbody>${impBody}</tbody>
    </table>
  `;

  // Tabel Setelah Normalisasi
  document.getElementById("scaledTableTitle").textContent =
    `2. Data Setelah Normalisasi (${meta.scaler_method})`;

  const scaledBody = preprocessing.scaled_rows
    .map((row, idx) => {
      const cells = row.values.map((v) => `<td class="num">${fmtNum(v, 4)}</td>`).join("");
      return `<tr><td class="num">${idx + 1}</td><td><strong>${escapeHtml(row.province)}</strong></td>${cells}</tr>`;
    })
    .join("");

  document.getElementById("scaledTableWrap").innerHTML = `
    <table>
      <thead><tr><th>No</th><th>${escapeHtml(meta.province_col)}</th>${colHeaders}</tr></thead>
      <tbody>${scaledBody}</tbody>
    </table>
  `;
}

/* ========================================================================== */
/* TAB 3: ELBOW & NILAI K OPTIMAL                                             */
/* ========================================================================== */
function renderTabElbow(data) {
  const { meta, elbow } = data;
  const kVals = elbow.records.map((r) => r.k);
  const inertias = elbow.records.map((r) => r.inertia);
  const silhouettes = elbow.records.map((r) => r.silhouette);

  document.getElementById("elbowKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Rekomendasi Metode Elbow</div>
      <div class="kpi-value">k = ${elbow.k_elbow}</div>
      <div class="kpi-delta">Titik siku penurunan Inersia</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Silhouette Score Tertinggi</div>
      <div class="kpi-value">k = ${elbow.k_best_sil}</div>
      <div class="kpi-delta">Pemisahan cluster paling optimal</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Nilai k Dipilih Saat Ini</div>
      <div class="kpi-value">k = ${meta.selected_k}</div>
      <div class="kpi-delta">Atur melalui slider di sidebar</div>
    </div>
  `;

  // Grafik Elbow
  Plotly.newPlot(
    "elbowChart",
    [
      {
        type: "scatter",
        mode: "lines+markers+text",
        x: kVals,
        y: inertias,
        text: inertias.map((v) => v.toFixed(1)),
        textposition: "top center",
        textfont: { size: 10, color: "#334155" },
        line: { color: "#2563EB", width: 3 },
        marker: { size: 9, color: "#1D4ED8" },
        name: "Inertia (WCSS)",
      },
    ],
    {
      font: { family: FONT_FAMILY },
      margin: { l: 55, r: 20, t: 20, b: 48 },
      xaxis: { title: "Jumlah Cluster (k)", dtick: 1, gridcolor: "#e2e8f0" },
      yaxis: { title: "Inertia (WCSS)", gridcolor: "#e2e8f0" },
      shapes: [
        {
          type: "line",
          x0: elbow.k_elbow,
          x1: elbow.k_elbow,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#EA580C", width: 2, dash: "dash" },
        },
        {
          type: "line",
          x0: meta.selected_k,
          x1: meta.selected_k,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#059669", width: 2.2, dash: "dot" },
        },
      ],
      annotations: [
        {
          x: elbow.k_elbow,
          y: 0.98,
          yref: "paper",
          text: `Elbow (k=${elbow.k_elbow})`,
          showarrow: false,
          xanchor: "left",
          font: { size: 11, color: "#EA580C" },
        },
        {
          x: meta.selected_k,
          y: 0.86,
          yref: "paper",
          text: `Dipilih (k=${meta.selected_k})`,
          showarrow: false,
          xanchor: "left",
          font: { size: 11, color: "#059669" },
        },
      ],
      showlegend: false,
    },
    PLOTLY_CONFIG
  );

  // Grafik Silhouette Score
  Plotly.newPlot(
    "silhouetteCurveChart",
    [
      {
        type: "scatter",
        mode: "lines+markers+text",
        x: kVals,
        y: silhouettes,
        text: silhouettes.map((v) => v.toFixed(3)),
        textposition: "top center",
        textfont: { size: 10, color: "#334155" },
        line: { color: "#7C3AED", width: 3 },
        marker: { size: 9, symbol: "square", color: "#6D28D9" },
        name: "Silhouette Score",
      },
    ],
    {
      font: { family: FONT_FAMILY },
      margin: { l: 55, r: 20, t: 20, b: 48 },
      xaxis: { title: "Jumlah Cluster (k)", dtick: 1, gridcolor: "#e2e8f0" },
      yaxis: {
        title: "Silhouette Score",
        range: [Math.min(0, Math.min(...silhouettes) - 0.08), Math.min(1.05, Math.max(...silhouettes) + 0.14)],
        gridcolor: "#e2e8f0",
      },
      shapes: [
        {
          type: "line",
          x0: elbow.k_best_sil,
          x1: elbow.k_best_sil,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#DC2626", width: 2, dash: "dash" },
        },
        {
          type: "line",
          x0: meta.selected_k,
          x1: meta.selected_k,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#059669", width: 2.2, dash: "dot" },
        },
      ],
      annotations: [
        {
          x: elbow.k_best_sil,
          y: 0.98,
          yref: "paper",
          text: `Terbaik (k=${elbow.k_best_sil})`,
          showarrow: false,
          xanchor: "left",
          font: { size: 11, color: "#DC2626" },
        },
        {
          x: meta.selected_k,
          y: 0.86,
          yref: "paper",
          text: `Dipilih (k=${meta.selected_k})`,
          showarrow: false,
          xanchor: "left",
          font: { size: 11, color: "#059669" },
        },
      ],
      showlegend: false,
    },
    PLOTLY_CONFIG
  );

  // Tabel Evaluasi k
  const rowsHtml = elbow.records
    .map(
      (r) => `
      <tr style="${r.k === meta.selected_k ? "background:#eff6ff;font-weight:700;" : ""}">
        <td class="num">k = ${r.k}${r.k === meta.selected_k ? " (Aktif)" : ""}</td>
        <td class="num">${fmtNum(r.inertia)}</td>
        <td class="num">${fmtNum(r.silhouette, 4)}</td>
        <td class="num">${fmtNum(r.time_ms, 3)} ms</td>
        <td class="num">${r.n_iter}</td>
      </tr>
    `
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
          <th>Iterasi Konvergen</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

/* ========================================================================== */
/* TAB 4: HASIL CLUSTERING K-MEANS                                            */
/* ========================================================================== */
function renderTabKmeans(data) {
  const { meta, kmeans } = data;

  document.getElementById("kmeansKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Jumlah Cluster (k)</div>
      <div class="kpi-value">${kmeans.k} Cluster</div>
      <div class="kpi-delta">Konvergen dalam ${kmeans.n_iter} iterasi</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Silhouette Score</div>
      <div class="kpi-value">${fmtNum(kmeans.silhouette, 4)}</div>
      <div class="kpi-delta">Rentang -1 s.d. +1 (mendekati 1 optimal)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Inertia (WCSS)</div>
      <div class="kpi-value">${fmtNum(kmeans.inertia, 2)}</div>
      <div class="kpi-delta">Total varians intra-cluster</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Processing Time</div>
      <div class="kpi-value">${fmtNum(kmeans.processing_time_ms, 3)} ms</div>
      <div class="kpi-delta">Rerata 10x run: ${fmtNum(kmeans.avg_processing_time_ms, 3)} ms</div>
    </div>
  `;

  // 1. Peta Indonesia 38 Provinsi
  const mapTraces = kmeans.profiles.map((prof) => {
    const members = kmeans.provinces.filter((p) => p.cluster === prof.cluster_id && p.lat !== null);
    const hoverTexts = members.map((p) => {
      const lines = meta.feature_cols.map(
        (col) => `${meta.short_labels[col] || col}: <b>${fmtNum(p.values[col])}</b>`
      );
      return (
        `<b>${p.province}</b> (${p.cluster_label})<br>` +
        `Prioritas: <b>${p.priority_level}</b><br>` +
        `Profil: ${p.profile_title}<br>` +
        `──────────────────<br>` +
        lines.join("<br>")
      );
    });
    return {
      type: "scattergeo",
      mode: "markers",
      name: `Cluster ${prof.cluster_id} (${prof.province_count} prov)`,
      lat: members.map((p) => p.lat),
      lon: members.map((p) => p.lon),
      text: hoverTexts,
      hoverinfo: "text",
      marker: {
        size: 14,
        color: prof.cluster_color,
        line: { color: "#ffffff", width: 1.5 },
        opacity: 0.94,
      },
    };
  });

  Plotly.newPlot(
    "indonesiaMapChart",
    mapTraces,
    {
      font: { family: FONT_FAMILY },
      margin: { l: 8, r: 8, t: 10, b: 10 },
      geo: {
        projection: { type: "mercator" },
        lataxis: { range: [-11.8, 7.2] },
        lonaxis: { range: [94.2, 142.2] },
        showland: true,
        landcolor: "#f1f5f9",
        showocean: true,
        oceancolor: "#e0f2fe",
        showcountries: true,
        countrycolor: "#94a3b8",
        showcoastlines: true,
        coastlinecolor: "#64748b",
        resolution: 50,
      },
      legend: { orientation: "h", y: -0.05, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CONFIG
  );

  // 2. PCA 2D Scatter + Centroid
  renderPcaPlot("kmeansPcaChart", kmeans.pca, kmeans.profiles, true);

  // 3. Radar Chart
  const radarLabels = meta.feature_cols.map((c) => meta.short_labels[c] || c);
  const radarClosed = [...radarLabels, radarLabels[0]];
  const radarTraces = kmeans.profiles.map((prof) => {
    const vals = meta.feature_cols.map((c) => prof.norm_values[c]);
    return {
      type: "scatterpolar",
      r: [...vals, vals[0]],
      theta: radarClosed,
      fill: "toself",
      name: `Cluster ${prof.cluster_id} (${prof.province_count} prov)`,
      line: { color: prof.cluster_color, width: 2.2 },
      opacity: 0.65,
    };
  });

  Plotly.newPlot(
    "radarChart",
    radarTraces,
    {
      font: { family: FONT_FAMILY },
      polar: { radialaxis: { visible: true, range: [0, 1], gridcolor: "#e2e8f0" } },
      margin: { l: 45, r: 45, t: 25, b: 50 },
      legend: { orientation: "h", y: -0.18, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CONFIG
  );

  // 4. Heatmap Z-Score & Nilai Asli
  const yLabels = kmeans.profiles.map((p) => `Cluster ${p.cluster_id} (${p.province_count} prov)`);
  const xLabels = meta.feature_cols.map((c) => meta.short_labels[c] || c);
  const zMatrix = kmeans.profiles.map((p) => meta.feature_cols.map((c) => p.z_scores[c]));
  const textMatrix = kmeans.profiles.map((p) =>
    meta.feature_cols.map((c) => `${fmtNum(p.mean_values[c])}<br>(z=${p.z_scores[c] >= 0 ? "+" : ""}${fmtNum(p.z_scores[c])})`)
  );

  Plotly.newPlot(
    "heatmapChart",
    [
      {
        type: "heatmap",
        z: zMatrix,
        x: xLabels,
        y: yLabels,
        text: textMatrix,
        texttemplate: "%{text}",
        textfont: { size: 11, family: FONT_FAMILY },
        colorscale: "RdBu",
        reversescale: true,
        zmid: 0,
        colorbar: { title: "Z-Score" },
        hovertemplate: "<b>%{y}</b><br>%{x}<br>Z-Score: %{z:.2f}<extra></extra>",
      },
    ],
    {
      font: { family: FONT_FAMILY },
      margin: { l: 135, r: 30, t: 15, b: 65 },
      yaxis: { autorange: "reversed" },
    },
    PLOTLY_CONFIG
  );

  // 5. Silhouette Plot per Provinsi
  const sortedSil = [...kmeans.silhouette_samples].sort((a, b) =>
    a.cluster !== b.cluster ? a.cluster - b.cluster : a.score - b.score
  );
  Plotly.newPlot(
    "silhouetteBarChart",
    [
      {
        type: "bar",
        orientation: "h",
        y: sortedSil.map((s) => `${s.province} (C${s.cluster})`),
        x: sortedSil.map((s) => s.score),
        marker: { color: sortedSil.map((s) => s.color) },
        hovertemplate: "<b>%{y}</b><br>Silhouette: %{x:.4f}<extra></extra>",
      },
    ],
    {
      font: { family: FONT_FAMILY, size: 10 },
      margin: { l: 175, r: 25, t: 15, b: 42 },
      xaxis: {
        title: "Koefisien Silhouette",
        range: [Math.min(-0.15, Math.min(...sortedSil.map((s) => s.score)) - 0.08), 1.0],
        gridcolor: "#e2e8f0",
      },
      yaxis: { autorange: "reversed", dtick: 1 },
      shapes: [
        {
          type: "line",
          x0: kmeans.silhouette,
          x1: kmeans.silhouette,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#0f172a", width: 2, dash: "dash" },
        },
      ],
      annotations: [
        {
          x: kmeans.silhouette,
          y: 1.02,
          yref: "paper",
          text: `Rata-rata = ${fmtNum(kmeans.silhouette, 4)}`,
          showarrow: false,
          font: { size: 11, color: "#0f172a" },
        },
      ],
    },
    PLOTLY_CONFIG
  );

  // 6. Tabel Rata-rata per Cluster vs Nasional
  const colHead = meta.feature_cols
    .map((c) => `<th>${escapeHtml(meta.short_labels[c] || c)}</th>`)
    .join("");
  const meansBody = kmeans.cluster_means_table
    .map((row) => {
      const isNat = row.cluster === "Rata-rata Nasional";
      const vals = meta.feature_cols.map((c) => `<td class="num">${fmtNum(row.values[c])}</td>`).join("");
      return `
        <tr style="${isNat ? "background:#f1f5f9;font-weight:700;" : ""}">
          <td><strong>${escapeHtml(row.cluster)}</strong></td>
          <td class="num">${row.count}</td>
          <td>${escapeHtml(row.priority)}</td>
          ${vals}
        </tr>
      `;
    })
    .join("");

  document.getElementById("clusterMeansTableWrap").innerHTML = `
    <table>
      <thead><tr><th>Cluster</th><th>Provinsi</th><th>Prioritas</th>${colHead}</tr></thead>
      <tbody>${meansBody}</tbody>
    </table>
  `;

  // 7. Tabel Lengkap 38 Provinsi
  const sortedProvs = [...kmeans.provinces].sort((a, b) =>
    a.cluster !== b.cluster ? a.cluster - b.cluster : a.province.localeCompare(b.province)
  );
  const provBody = sortedProvs
    .map((p, idx) => {
      const vals = meta.feature_cols.map((c) => `<td class="num">${fmtNum(p.values[c])}</td>`).join("");
      return `
        <tr>
          <td class="num">${idx + 1}</td>
          <td><strong>${escapeHtml(p.province)}</strong></td>
          <td><span class="cluster-pill" style="background:${p.cluster_color};">${escapeHtml(p.cluster_label)}</span></td>
          <td>${escapeHtml(p.priority_level)}</td>
          <td>${escapeHtml(p.profile_title)}</td>
          ${vals}
        </tr>
      `;
    })
    .join("");

  document.getElementById("kmeansResultTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>No</th>
          <th>${escapeHtml(meta.province_col)}</th>
          <th>Cluster</th>
          <th>Prioritas Program</th>
          <th>Karakteristik Dominan</th>
          ${colHead}
        </tr>
      </thead>
      <tbody>${provBody}</tbody>
    </table>
  `;
}

function renderPcaPlot(containerId, pcaObj, profiles, showCentroids) {
  const traces = [];
  const uniqueClusters = [...new Set(pcaObj.points.map((p) => p.cluster))].sort((a, b) => a - b);

  uniqueClusters.forEach((cid) => {
    const pts = pcaObj.points.filter((p) => p.cluster === cid);
    const color = pts[0]?.color || "#2563EB";
    traces.push({
      type: "scatter",
      mode: "markers+text",
      name: `Cluster ${cid} (${pts.length} prov)`,
      x: pts.map((p) => p.x),
      y: pts.map((p) => p.y),
      text: pts.map((p) => p.province),
      textposition: "top center",
      textfont: { size: 9, color: "#1e293b" },
      marker: { size: 11, color, line: { color: "#ffffff", width: 1.4 } },
      hovertemplate: "<b>%{text}</b><br>PC1: %{x:.2f}, PC2: %{y:.2f}<extra></extra>",
    });
  });

  if (showCentroids && pcaObj.centroids && pcaObj.centroids.length > 0) {
    traces.push({
      type: "scatter",
      mode: "markers+text",
      name: "Centroid K-Means",
      x: pcaObj.centroids.map((c) => c.x),
      y: pcaObj.centroids.map((c) => c.y),
      text: pcaObj.centroids.map((c) => c.label),
      textposition: "bottom center",
      textfont: { size: 10, color: "#0f172a" },
      marker: {
        symbol: "star",
        size: 18,
        color: pcaObj.centroids.map((c) => c.color),
        line: { color: "#0f172a", width: 1.5 },
      },
      hovertemplate: "<b>Centroid %{text}</b><br>PC1: %{x:.2f}, PC2: %{y:.2f}<extra></extra>",
    });
  }

  const [v1, v2] = pcaObj.explained_variance_pct;
  Plotly.newPlot(
    containerId,
    traces,
    {
      font: { family: FONT_FAMILY },
      margin: { l: 55, r: 20, t: 15, b: 55 },
      xaxis: { title: `Principal Component 1 (${v1}% varians)`, gridcolor: "#e2e8f0" },
      yaxis: { title: `Principal Component 2 (${v2}% varians)`, gridcolor: "#e2e8f0" },
      legend: { orientation: "h", y: -0.22, x: 0.5, xanchor: "center" },
    },
    PLOTLY_CONFIG
  );
}

/* ========================================================================== */
/* TAB 5: PEMBANDING HIERARCHICAL CLUSTERING                                  */
/* ========================================================================== */
function renderTabCompare(data) {
  const { meta, kmeans, comparison } = data;
  const s = comparison.summary;

  document.getElementById("compareKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Unggul di Silhouette Score</div>
      <div class="kpi-value">${escapeHtml(s.silhouette_winner)}</div>
      <div class="kpi-delta">Selisih ${s.silhouette_diff >= 0 ? "+" : ""}${fmtNum(s.silhouette_diff, 4)} (K-Means vs Ward)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Lebih Cepat (Processing Time)</div>
      <div class="kpi-value">${escapeHtml(s.speed_winner)}</div>
      <div class="kpi-delta">Berdasarkan rata-rata 10x eksekusi</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Kesepakatan Cluster (ARI)</div>
      <div class="kpi-value">${fmtNum(s.adjusted_rand_index, 4)}</div>
      <div class="kpi-delta">Adjusted Rand Index (mendekati 1 = sangat mirip)</div>
    </div>
  `;

  // Tabel Perbandingan
  const compBody = comparison.table
    .map(
      (r) => `
      <tr>
        <td><strong>${escapeHtml(r.method)}</strong></td>
        <td>${escapeHtml(r.config)}</td>
        <td class="num"><strong>${fmtNum(r.silhouette, 4)}</strong></td>
        <td class="num">${fmtNum(r.time_ms, 3)} ms</td>
        <td class="num"><strong>${fmtNum(r.avg_time_ms, 3)} ms</strong></td>
      </tr>
    `
    )
    .join("");

  document.getElementById("compareTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Metode</th>
          <th>Konfigurasi</th>
          <th>Silhouette Score</th>
          <th>Processing Time</th>
          <th>Rata-rata 10x Run</th>
        </tr>
      </thead>
      <tbody>${compBody}</tbody>
    </table>
  `;

  const labels = ["K-Means (Usulan)", "Hierarchical Ward (Pembanding)"];
  const barColors = ["#2563EB", "#7C3AED"];

  // Bar Silhouette
  Plotly.newPlot(
    "compareSilChart",
    [
      {
        type: "bar",
        x: labels,
        y: comparison.table.map((r) => r.silhouette),
        text: comparison.table.map((r) => fmtNum(r.silhouette, 4)),
        textposition: "outside",
        marker: { color: barColors },
        width: 0.45,
      },
    ],
    {
      font: { family: FONT_FAMILY },
      margin: { l: 55, r: 20, t: 25, b: 40 },
      yaxis: { title: "Silhouette Score", range: [0, Math.min(1.05, Math.max(...comparison.table.map((r) => r.silhouette)) + 0.16)], gridcolor: "#e2e8f0" },
    },
    PLOTLY_CONFIG
  );

  // Bar Processing Time
  const times = comparison.table.map((r) => r.avg_time_ms);
  Plotly.newPlot(
    "compareTimeChart",
    [
      {
        type: "bar",
        x: labels,
        y: times,
        text: times.map((v) => `${fmtNum(v, 3)} ms`),
        textposition: "outside",
        marker: { color: barColors },
        width: 0.45,
      },
    ],
    {
      font: { family: FONT_FAMILY },
      margin: { l: 55, r: 20, t: 25, b: 40 },
      yaxis: { title: "Waktu Proses (ms)", range: [0, Math.max(...times) * 1.3 + 0.2], gridcolor: "#e2e8f0" },
    },
    PLOTLY_CONFIG
  );

  // Dendrogram
  const dendro = comparison.dendrogram;
  const dendroTraces = dendro.segments.map((seg) => ({
    type: "scatter",
    mode: "lines",
    x: seg.x,
    y: seg.y,
    line: {
      color: seg.group === 0 ? "#64748B" : meta.palette[(seg.group - 1) % meta.palette.length],
      width: seg.group === 0 ? 1.8 : 2.3,
    },
    hoverinfo: "y",
    showlegend: false,
  }));

  const shapes = [];
  const annotations = [];
  if (dendro.cut_height > 0) {
    shapes.push({
      type: "line",
      x0: -0.5,
      x1: dendro.labels.length - 0.5,
      y0: dendro.cut_height,
      y1: dendro.cut_height,
      line: { color: "#DC2626", width: 2, dash: "dash" },
    });
    annotations.push({
      x: dendro.labels.length - 1,
      y: dendro.cut_height,
      text: `Batas Potong k = ${meta.selected_k} (jarak = ${fmtNum(dendro.cut_height, 2)})`,
      showarrow: false,
      xanchor: "right",
      yanchor: "bottom",
      font: { size: 11, color: "#DC2626" },
    });
  }

  Plotly.newPlot(
    "dendrogramChart",
    dendroTraces,
    {
      font: { family: FONT_FAMILY },
      margin: { l: 55, r: 20, t: 20, b: 145 },
      xaxis: {
        tickmode: "array",
        tickvals: dendro.tickvals,
        ticktext: dendro.labels,
        tickangle: -65,
        tickfont: { size: 10 },
      },
      yaxis: { title: "Jarak Ward (Euclidean)", gridcolor: "#e2e8f0" },
      shapes,
      annotations,
    },
    PLOTLY_CONFIG
  );

  // Perbandingan PCA 2D berdampingan
  document.getElementById("comparePcaKmTitle").textContent =
    `PCA 2D — K-Means (k=${meta.selected_k}, Silhouette=${fmtNum(kmeans.silhouette, 4)})`;
  document.getElementById("comparePcaHcTitle").textContent =
    `PCA 2D — Hierarchical Ward (k=${meta.selected_k}, Silhouette=${fmtNum(comparison.hier_silhouette, 4)})`;

  renderPcaPlot("comparePcaKmChart", kmeans.pca, kmeans.profiles, true);
  renderPcaPlot("comparePcaHcChart", comparison.hier_pca, null, false);

  // Tabel Side-by-Side per Provinsi
  const sbsBody = comparison.side_by_side
    .map(
      (r, idx) => `
      <tr>
        <td class="num">${idx + 1}</td>
        <td><strong>${escapeHtml(r.province)}</strong></td>
        <td><span class="cluster-pill" style="background:${r.kmeans_color};">${escapeHtml(r.kmeans_cluster)}</span></td>
        <td><span class="cluster-pill" style="background:${r.hier_color};">${escapeHtml(r.hier_cluster)}</span></td>
        <td>${escapeHtml(r.priority_level)}</td>
      </tr>
    `
    )
    .join("");

  document.getElementById("sideBySideTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>No</th>
          <th>${escapeHtml(meta.province_col)}</th>
          <th>Cluster K-Means</th>
          <th>Cluster Hierarchical (Ward)</th>
          <th>Prioritas K-Means</th>
        </tr>
      </thead>
      <tbody>${sbsBody}</tbody>
    </table>
  `;
}

/* ========================================================================== */
/* TAB 6: PRIORITAS PROGRAM KESEHATAN                                         */
/* ========================================================================== */
function renderTabPriority(data) {
  const { priority, kmeans } = data;

  const cardsHtml = priority.profiles
    .map((prof) => {
      const chips = prof.provinces
        .map((p) => `<span class="province-chip">${escapeHtml(p)}</span>`)
        .join("");
      const issues = prof.dominant_issues
        .map((i) => `<li><strong>${escapeHtml(i)}</strong></li>`)
        .join("");
      const recs = prof.recommendations.map((r) => `<li>${escapeHtml(r)}</li>`).join("");

      return `
        <div class="priority-card" style="border-left: 6px solid ${prof.badge_color};">
          <div class="priority-header">
            <div>
              <span class="priority-title">Cluster ${prof.cluster_id}: ${escapeHtml(prof.profile_title)}</span>
              <span class="priority-meta">(${prof.province_count} Provinsi • Skor Kerentanan: ${prof.risk_score >= 0 ? "+" : ""}${fmtNum(prof.risk_score)})</span>
            </div>
            <span class="priority-badge" style="background:${prof.badge_color};">${escapeHtml(prof.priority_level)}</span>
          </div>
          <div class="priority-subhead">Anggota Wilayah Provinsi:</div>
          <div class="province-chips">${chips}</div>
          <div class="priority-body">
            <div>
              <div class="priority-subhead">Karakteristik Isu Dominan:</div>
              <ul class="priority-list">${issues}</ul>
            </div>
            <div>
              <div class="priority-subhead">Rekomendasi Program Prioritas Kesehatan:</div>
              <ul class="priority-list">${recs}</ul>
            </div>
          </div>
        </div>
      `;
    })
    .join("");

  document.getElementById("priorityCardsContainer").innerHTML = cardsHtml;

  // Populate dropdown inspeksi provinsi
  const select = document.getElementById("provinceInspectorSelect");
  const prevSelection = select.value;
  const provNames = [...kmeans.provinces].map((p) => p.province).sort((a, b) => a.localeCompare(b));
  select.innerHTML = provNames
    .map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`)
    .join("");

  if (prevSelection && provNames.includes(prevSelection)) {
    select.value = prevSelection;
  } else if (provNames.includes("Sulawesi Utara")) {
    select.value = "Sulawesi Utara";
  }

  renderProvinceInspector(select.value);
}

function renderProvinceInspector(provinceName) {
  if (!currentData) return;
  const { meta, kmeans, priority } = currentData;
  const rec = kmeans.provinces.find((p) => p.province === provinceName);
  if (!rec) return;

  const prof = priority.profiles.find((p) => p.cluster_id === rec.cluster);
  const inverseSet = new Set(meta.inverse_risk_features);

  document.getElementById("provinceInspectorKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Provinsi Terpilih</div>
      <div class="kpi-value" style="font-size:1.15rem;">${escapeHtml(rec.province)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Kelompok Cluster</div>
      <div class="kpi-value" style="font-size:1.15rem;color:${rec.cluster_color};">${escapeHtml(rec.cluster_label)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Tingkat Prioritas</div>
      <div class="kpi-value" style="font-size:1.05rem;">${escapeHtml(rec.priority_level)}</div>
    </div>
  `;

  const rows = meta.feature_cols
    .map((col) => {
      const val = Number(rec.values[col]);
      const nat = Number(priority.national_means[col]);
      const diff = val - nat;
      const isRisk = inverseSet.has(col) ? val < nat : val > nat;
      const statusText = inverseSet.has(col)
        ? isRisk
          ? "⚠️ Di Bawah Nasional (Perlu Perhatian)"
          : "✅ Di Atas/Setara Nasional"
        : isRisk
        ? "⚠️ Di Atas Rata-rata Nasional"
        : "✅ Di Bawah/Setara Nasional";

      return `
        <tr>
          <td><strong>${escapeHtml(col)}</strong></td>
          <td class="num"><strong>${fmtNum(val)}</strong></td>
          <td class="num">${fmtNum(nat)}</td>
          <td class="num">${diff >= 0 ? "+" : ""}${fmtNum(diff)}</td>
          <td><span class="${isRisk ? "badge-warn" : "badge-ok"}">${statusText}</span></td>
        </tr>
      `;
    })
    .join("");

  document.getElementById("provinceInspectorTableWrap").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Indikator Penyakit</th>
          <th>Nilai ${escapeHtml(rec.province)}</th>
          <th>Rata-rata Nasional</th>
          <th>Selisih</th>
          <th>Status Relatif</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;

  const recsList = prof.recommendations.map((r) => `<li>${escapeHtml(r)}</li>`).join("");
  document.getElementById("provinceInspectorRecBox").innerHTML = `
    <strong>Rekomendasi Fokus Program untuk ${escapeHtml(rec.province)} (Cluster ${prof.cluster_id} — ${escapeHtml(prof.profile_title)}):</strong>
    <ul>${recsList}</ul>
  `;
}

/* ========================================================================== */
/* EKSPOR HASIL CLUSTERING KE CSV                                             */
/* ========================================================================== */
function exportKmeansCsv() {
  if (!currentData) return;
  const { meta, kmeans } = currentData;
  const headers = [
    meta.province_col,
    "Cluster",
    "Prioritas Program",
    "Karakteristik Dominan",
    ...meta.feature_cols,
  ];

  const escapeCsv = (val) => {
    const str = String(val ?? "");
    return /[",\n]/.test(str) ? `"${str.replace(/"/g, '""')}"` : str;
  };

  const sorted = [...kmeans.provinces].sort((a, b) =>
    a.cluster !== b.cluster ? a.cluster - b.cluster : a.province.localeCompare(b.province)
  );

  const lines = [headers.map(escapeCsv).join(",")];
  sorted.forEach((p) => {
    const row = [
      p.province,
      p.cluster_label,
      p.priority_level,
      p.profile_title,
      ...meta.feature_cols.map((c) => p.values[c]),
    ];
    lines.push(row.map(escapeCsv).join(","));
  });

  const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `hasil_clustering_kmeans_k${meta.selected_k}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/* ========================================================================== */
/* EVENT LISTENERS & INISIALISASI                                             */
/* ========================================================================== */
document.addEventListener("DOMContentLoaded", () => {
  // Navigasi Tab
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
      setTimeout(resizeChartsInActiveTab, 35);
    });
  });

  // Toggle Upload vs Default BPS
  document.querySelectorAll('input[name="dataSource"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      const isUpload = radio.value === "upload" && radio.checked;
      document.getElementById("uploadBox").classList.toggle("hidden", !isUpload);
      if (!isUpload) {
        runAnalysis();
      }
    });
  });

  document.getElementById("datasetFile").addEventListener("change", (e) => {
    const file = e.target.files[0];
    document.getElementById("uploadFileName").textContent = file
      ? `File dipilih: ${file.name}`
      : "Belum ada file dipilih (memakai BPS 2025).";
    if (file) runAnalysis();
  });

  // Slider k & kontrol parameter
  const kSlider = document.getElementById("kSlider");
  const kValueLabel = document.getElementById("kValueLabel");
  kSlider.addEventListener("input", () => {
    kValueLabel.textContent = `k = ${kSlider.value}`;
  });
  kSlider.addEventListener("change", runAnalysis);
  document.getElementById("imputationSelect").addEventListener("change", runAnalysis);
  document.getElementById("scalerSelect").addEventListener("change", runAnalysis);
  document.getElementById("seedInput").addEventListener("change", runAnalysis);
  document.getElementById("runBtn").addEventListener("click", runAnalysis);
  document.getElementById("exportCsvBtn").addEventListener("click", exportKmeansCsv);
  document.getElementById("provinceInspectorSelect").addEventListener("change", (e) => {
    renderProvinceInspector(e.target.value);
  });

  window.addEventListener("resize", () => {
    setTimeout(resizeChartsInActiveTab, 120);
  });

  // Jalankan analisis pertama kali saat halaman dibuka
  runAnalysis();
});
