(function () {
  "use strict";

  const textInput = document.getElementById("text-input");
  const wordCounter = document.getElementById("word-counter");
  const clearBtn = document.getElementById("clear-btn");
  const fileInput = document.getElementById("txt-file-input");
  const modelSelect = document.getElementById("model-select");
  const predictBtn = document.getElementById("predict-btn");
  const explainBtn = document.getElementById("explain-btn");
  const predictError = document.getElementById("predict-error");
  const predictPlaceholder = document.getElementById("predict-placeholder");
  const predictLoading = document.getElementById("predict-loading");
  const resultsContainer = document.getElementById("results-container");
  const resultMeta = document.getElementById("result-meta");

  const xaiCard = document.getElementById("xai-card");
  const xaiSubtitle = document.getElementById("xai-subtitle");
  const xaiLoading = document.getElementById("xai-loading");
  const xaiError = document.getElementById("xai-error");
  const xaiContent = document.getElementById("xai-content");
  const xaiHighlighted = document.getElementById("xai-highlighted-text");
  const xaiBars = document.getElementById("xai-bars");

  const pillsEl = document.getElementById("model-status-pills");
  const missingBanner = document.getElementById("missing-model-banner");

  function countWords(str) {
    const t = (str || "").trim();
    return t ? t.split(/\s+/).length : 0;
  }

  function updateWordCount() {
    wordCounter.textContent = `${countWords(textInput.value)} kata`;
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  function showError(el, msg) {
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function hideError(el) {
    el.textContent = "";
    el.classList.add("hidden");
  }

  // Navigasi tab
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  // Counter & presets
  textInput.addEventListener("input", updateWordCount);
  clearBtn.addEventListener("click", () => {
    textInput.value = "";
    updateWordCount();
    hideError(predictError);
    resultsContainer.classList.add("hidden");
    predictPlaceholder.classList.remove("hidden");
    xaiCard.classList.add("hidden");
    resultMeta.textContent = "";
  });

  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      textInput.value = chip.dataset.text || "";
      updateWordCount();
      hideError(predictError);
    });
  });

  fileInput.addEventListener("change", (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      textInput.value = String(reader.result || "");
      updateWordCount();
    };
    reader.readAsText(file);
  });

  // Render kartu hasil prediksi
  function renderResults(data) {
    resultsContainer.innerHTML = "";
    resultMeta.textContent = `${data.word_count} kata diproses`;

    data.results.forEach((res) => {
      const card = document.createElement("div");
      card.className = "model-result-card" + (res.model_key === "ensemble" ? " is-ensemble" : "");

      const rowsHtml = res.probabilities
        .map((p, idx) => {
          const pct = (p.probability * 100).toFixed(1);
          return `
            <div class="prob-row ${idx === 0 ? "is-top" : ""}">
              <span class="prob-name" title="${escapeHtml(p.label)}">${escapeHtml(p.label)}</span>
              <div class="prob-track"><div class="prob-fill" style="width:${Math.max(1, p.probability * 100)}%"></div></div>
              <span class="prob-pct">${pct}%</span>
            </div>
          `;
        })
        .join("");

      card.innerHTML = `
        <div class="model-card-top">
          <span class="model-name">${escapeHtml(res.model_name)}</span>
          <span class="latency-badge">${res.latency_ms.toFixed(1)} ms</span>
        </div>
        <div class="prediction-headline">
          <span class="pred-label">${escapeHtml(res.predicted_label)}</span>
          <span class="pred-conf">${(res.confidence * 100).toFixed(1)}%</span>
        </div>
        <div class="prob-list">${rowsHtml}</div>
      `;
      resultsContainer.appendChild(card);
    });

    predictPlaceholder.classList.add("hidden");
    resultsContainer.classList.remove("hidden");
  }

  // Jalankan prediksi
  predictBtn.addEventListener("click", async () => {
    hideError(predictError);
    const text = textInput.value.trim();
    if (countWords(text) < 5) {
      showError(predictError, "Masukkan minimal 5 kata berbahasa Inggris untuk diprediksi.");
      return;
    }

    predictBtn.disabled = true;
    explainBtn.disabled = true;
    predictPlaceholder.classList.add("hidden");
    resultsContainer.classList.add("hidden");
    predictLoading.classList.remove("hidden");

    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, model: modelSelect.value }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(predictError, data.error || "Gagal menjalankan prediksi.");
        predictPlaceholder.classList.remove("hidden");
      } else {
        renderResults(data);
      }
    } catch (err) {
      showError(predictError, "Tidak dapat terhubung ke server Flask.");
      predictPlaceholder.classList.remove("hidden");
    } finally {
      predictLoading.classList.add("hidden");
      predictBtn.disabled = false;
      explainBtn.disabled = false;
    }
  });

  // Render penjelasan LIME
  function renderLime(data) {
    xaiSubtitle.textContent =
      `Model: ${data.model_name} · Prediksi: ${data.predicted_label} (${(data.confidence * 100).toFixed(1)}%) · ${data.elapsed_ms.toFixed(0)} ms`;

    const weightMap = {};
    let maxAbs = 0.0001;
    data.features.forEach((f) => {
      weightMap[f.word.toLowerCase()] = f.weight;
      if (Math.abs(f.weight) > maxAbs) maxAbs = Math.abs(f.weight);
    });

    // Sorot kata pada teks asli
    const tokens = data.snippet.split(/(\b[a-zA-Z0-9']+\b)/);
    xaiHighlighted.innerHTML = tokens
      .map((tok) => {
        const w = weightMap[tok.toLowerCase()];
        if (w === undefined) return escapeHtml(tok);
        const alpha = Math.min(0.65, 0.16 + (Math.abs(w) / maxAbs) * 0.49).toFixed(2);
        const bg = w >= 0 ? `rgba(22, 163, 74, ${alpha})` : `rgba(220, 38, 38, ${alpha})`;
        return `<span class="lime-tok" style="background:${bg}" title="Bobot LIME: ${w.toFixed(4)}">${escapeHtml(tok)}</span>`;
      })
      .join("");

    // Render bar kontribusi
    xaiBars.innerHTML = data.features
      .map((f) => {
        const cls = f.weight >= 0 ? "pos" : "neg";
        const widthPct = Math.max(4, (Math.abs(f.weight) / maxAbs) * 100).toFixed(1);
        const sign = f.weight >= 0 ? "+" : "";
        return `
          <div class="xai-bar-row">
            <span class="xai-word" title="${escapeHtml(f.word)}">${escapeHtml(f.word)}</span>
            <div class="xai-track"><div class="xai-fill ${cls}" style="width:${widthPct}%"></div></div>
            <span class="xai-val ${cls}">${sign}${f.weight.toFixed(3)}</span>
          </div>
        `;
      })
      .join("");

    xaiContent.classList.remove("hidden");
  }

  explainBtn.addEventListener("click", async () => {
    hideError(xaiError);
    hideError(predictError);
    const text = textInput.value.trim();
    if (countWords(text) < 5) {
      showError(predictError, "Masukkan minimal 5 kata untuk menjalankan penjelasan LIME.");
      return;
    }

    const chosen = modelSelect.value === "bilstm" ? "bilstm" : "distilbert";
    xaiCard.classList.remove("hidden");
    xaiContent.classList.add("hidden");
    xaiLoading.classList.remove("hidden");
    explainBtn.disabled = true;
    predictBtn.disabled = true;
    xaiCard.scrollIntoView({ behavior: "smooth", block: "nearest" });

    try {
      const resp = await fetch("/api/explain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, model: chosen }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(xaiError, data.error || "Gagal menjalankan LIME.");
      } else {
        renderLime(data);
      }
    } catch (err) {
      showError(xaiError, "Gagal menghubungi endpoint LIME.");
    } finally {
      xaiLoading.classList.add("hidden");
      explainBtn.disabled = false;
      predictBtn.disabled = false;
    }
  });

  // Muat status model, tabel metrik & grafik PNG
  async function loadStatus() {
    try {
      const resp = await fetch("/api/status");
      const st = await resp.json();

      const avail = st.available_models || {};
      pillsEl.innerHTML = [
        `<span class="pill ${avail.bilstm ? "pill-ok" : "pill-off"}">BiLSTM ${avail.bilstm ? "Aktif" : "Belum Ada"}</span>`,
        `<span class="pill ${avail.distilbert ? "pill-ok" : "pill-off"}">DistilBERT ${avail.distilbert ? "Aktif" : "Belum Ada"}</span>`,
        `<span class="pill ${st.lime_available ? "pill-ok" : "pill-off"}">LIME ${st.lime_available ? "Siap" : "Belum Terpasang"}</span>`,
      ].join("");

      if (!avail.bilstm && !avail.distilbert) {
        missingBanner.innerHTML =
          "<strong>Mode Preview UI:</strong> Model terlatih belum ditemukan di <code>Outputs/models/</code>. " +
          "Jalankan notebook Colab T4 (<code>01_train_bilstm.ipynb</code> &amp; <code>02_train_distilbert.ipynb</code>), " +
          "lalu download folder <code>Outputs/</code> dari Google Drive ke proyek ini agar prediksi live aktif.";
        missingBanner.classList.remove("hidden");
      }

      // Dataset stats strip
      const strip = document.getElementById("dataset-stats-strip");
      const statsCards = [];
      if (st.eda_summary) {
        statsCards.push({ label: "Dataset Mentah", value: st.eda_summary.total_rows.toLocaleString("id-ID") });
      }
      if (st.labeling_summary) {
        statsCards.push({ label: "Berhasil Terlabel", value: st.labeling_summary.status_counts.labeled.toLocaleString("id-ID") });
      }
      if (st.split_summary) {
        statsCards.push({ label: "Total Eksperimen", value: st.split_summary.total_clean_rows.toLocaleString("id-ID") });
        statsCards.push({
          label: "Train / Val / Test",
          value: `${(st.split_summary.split_rows.train / 1000).toFixed(1)}k / ${(st.split_summary.split_rows.val / 1000).toFixed(1)}k / ${(st.split_summary.split_rows.test / 1000).toFixed(1)}k`,
        });
        statsCards.push({ label: "Overlap Buku Antar Split", value: "0 (Bebas Leakage)" });
      }
      strip.innerHTML = statsCards
        .map((c) => `<div class="stat-card"><div class="stat-label">${c.label}</div><div class="stat-value">${c.value}</div></div>`)
        .join("");

      // Comparison table
      if (st.comparison && st.comparison.length > 0) {
        let bestF1 = -1;
        st.comparison.forEach((r) => {
          if (r.macro_f1 > bestF1) bestF1 = r.macro_f1;
        });
        const rowsHtml = st.comparison
          .map(
            (r) => `
              <tr class="${r.macro_f1 === bestF1 ? "best-row" : ""}">
                <td>${escapeHtml(r.model)}</td>
                <td>${Number(r.macro_f1).toFixed(4)}</td>
                <td>${Number(r.accuracy).toFixed(4)}</td>
                <td>${Number(r.weighted_f1).toFixed(4)}</td>
                <td>${Number(r.roc_auc_ovr).toFixed(4)}</td>
                <td>${Number(r.latency_ms_per_sample).toFixed(3)}</td>
                <td>${Number(r.model_size_mb).toFixed(2)}</td>
              </tr>`
          )
          .join("");
        document.getElementById("comparison-table-wrap").innerHTML = `
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Macro-F1</th>
                <th>Accuracy</th>
                <th>Weighted-F1</th>
                <th>ROC-AUC (OvR)</th>
                <th>Latency (ms/sampel)</th>
                <th>Ukuran (MB)</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        `;
      }

      // Render charts
      const evalGrid = document.getElementById("eval-charts-grid");
      if (st.eval_charts && st.eval_charts.length > 0) {
        evalGrid.innerHTML = st.eval_charts
          .map((c) => `<div class="chart-card"><h4>${escapeHtml(c.title)}</h4><img src="${c.url}" alt="${escapeHtml(c.title)}" loading="lazy" /></div>`)
          .join("");
      } else {
        evalGrid.innerHTML = `<p class="hint">Grafik evaluasi akan muncul otomatis setelah hasil <code>Outputs/eval/</code> dari Colab T4 di-download.</p>`;
      }

      const edaGrid = document.getElementById("eda-charts-grid");
      if (st.eda_charts && st.eda_charts.length > 0) {
        edaGrid.innerHTML = st.eda_charts
          .map((c) => `<div class="chart-card"><h4>${escapeHtml(c.title)}</h4><img src="${c.url}" alt="${escapeHtml(c.title)}" loading="lazy" /></div>`)
          .join("");
      }
    } catch (err) {
      pillsEl.innerHTML = `<span class="pill pill-off">Gagal memuat status</span>`;
    }
  }

  updateWordCount();
  loadStatus();
})();
