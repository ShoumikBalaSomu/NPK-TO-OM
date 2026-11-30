import { predictSingleRow, predictWithForestBundle } from "./rf-engine.js";

const PRESETS = {
  cumilla: { Location: "Cumilla", Temperature: 24.4, Moisture: 100, EC: 0.396, pH: 7.11, N: 25, P: 34, K: 86, N_total: 1.4 },
  garden: { Location: "Garden Soil", Temperature: 24.8, Moisture: 72, EC: 0.332, pH: 7.78, N: 22, P: 30, K: 76, N_total: 1.6 },
  uttaraLal: { Location: "Uttara Lal", Temperature: 25.3, Moisture: 41, EC: 0.2, pH: 7.6, N: 15, P: 21, K: 53, N_total: 1.1 },
  uttara: { Location: "Uttara", Temperature: 25.5, Moisture: 50, EC: 0.217, pH: 7.71, N: 16, P: 22, K: 56, N_total: 1.2 },
  cumilla2: { Location: "Cumilla 2", Temperature: 25.3, Moisture: 100, EC: 0.2, pH: 7.12, N: 15, P: 21, K: 53, N_total: 1.2 },
  glitch: { Location: "Cumilla 2 (Raw Glitch)", Temperature: 25.3, Moisture: 100, EC: 0.2, pH: 0.12, N: 15, P: 21, K: 53, N_total: 1.2 }
};

const I18N = {
  en: {
    analyzerTitle: "Live Soil %OM Analyzer (Runs Real Random Forest in Browser)",
    analyzerLead: "Enter your 7-in-1 NPK sensor readings or drop a CSV file. All Random Forest trees run locally in your browser—zero server upload, works offline.",
    profileLabel: "Calibration Profile",
    presetsLabel: "Field Presets:",
    nAvailLabel: "Available Nitrogen N (mg/kg)",
    nTotalLabel: "Lab Total Nitrogen N_total (g/kg)",
    nSensorUnused: "Nitrogen N (mg/kg, reference only in Tropical mode)",
    pLabel: "Phosphorus P (mg/kg)",
    kLabel: "Potassium K (mg/kg)",
    phLabel: "Soil pH (3.0–10.5)",
    ecLabel: "EC (mS/cm or dS/m)",
    tempLabel: "Temperature (°C)",
    moistLabel: "Moisture (%)",
    predictBtn: "Predict %OM",
    downloadJson: "Download JSON Report",
    resultTitle: "Predicted Soil Organic Matter",
    ocSub: "Derived Organic Carbon (%OC = %OM / 1.724):",
    intervalLabel: "95% Tree-Ensemble Confidence Interval:",
    gradeLabel: "Soil Health Rating:",
    csvTitle: "Batch CSV Analyzer (Private Client-Side Scoring)",
    csvLead: "Drop any 7-in-1 sensor CSV (supports Location, Temperature, Moisture, EC, pH, N, P, K or aliased headers).",
    sampleCsvBtn: "Run Sample Phase-I CSV",
    dlSampleBtn: "Download Sample CSV",
    dlBatchBtn: "Download Scored CSV",
    loadingModel: "Loading exported RandomForestRegressor forest...",
    modelReady: (m) => `${m.n_estimators} decision trees ready · ${m.metrics?.total_samples?.toLocaleString() || ""} training soils · Held-out MAE ${m.metrics?.test_mae != null ? Number(m.metrics.test_mae).toFixed(4) : "—"}% OM · R² ${m.metrics?.test_r2 != null ? Number(m.metrics.test_r2).toFixed(4) : "—"}`,
    totalNHint: "Lab mode expects Total Nitrogen in g/kg (typically 0.5–4.0 g/kg), NOT 7-in-1 Available N (mg/kg)."
  },
  bn: {
    analyzerTitle: "লাইভ মাটি জৈব পদার্থ (%OM) বিশ্লেষক (ব্রাউজারে র‍্যান্ডম ফরেস্ট)",
    analyzerLead: "আপনার ৭-ইন-১ NPK সেন্সরের মান দিন অথবা CSV ফাইল আপলোড করুন। সম্পূর্ণ র‍্যান্ডম ফরেস্ট মডেল আপনার ডিভাইসেই অফলাইনে কাজ করে।",
    profileLabel: "ক্যালিব্রেশন প্রোফাইল",
    presetsLabel: "নমুনা প্রিসেট:",
    nAvailLabel: "সহজলভ্য নাইট্রোজেন N (mg/kg)",
    nTotalLabel: "ল্যাব মোট নাইট্রোজেন N_total (g/kg)",
    nSensorUnused: "নাইট্রোজেন N (mg/kg — ট্রপিক্যাল মোডে রেফারেন্স)",
    pLabel: "ফসফরাস P (mg/kg)",
    kLabel: "পটাশিয়াম K (mg/kg)",
    phLabel: "মাটির pH (3.0–10.5)",
    ecLabel: "বৈদ্যুতিক পরিবাহিতা EC (dS/m)",
    tempLabel: "তাপমাত্রা (°C)",
    moistLabel: "আর্দ্রতা (%)",
    predictBtn: "%OM নির্ণয় করুন",
    downloadJson: "JSON রিপোর্ট ডাউনলোড",
    resultTitle: "অনুমিত মাটির জৈব পদার্থ (%OM)",
    ocSub: "জৈব কার্বন (%OC = %OM / ১.৭২৪):",
    intervalLabel: "৯৫% ট্রি-এনসেম্বল আস্থা পরিসীমা:",
    gradeLabel: "মাটির স্বাস্থ্য মান:",
    csvTitle: "ব্যাচ CSV বিশ্লেষক (সম্পূর্ণ প্রাইভেট)",
    csvLead: "যেকোনো ৭-ইন-১ সেন্সর CSV ফাইল নির্বাচন করুন (ডেটা সার্ভারে পাঠানো হয় না)।",
    sampleCsvBtn: "Phase-I নমুনা CSV চালান",
    dlSampleBtn: "নমুনা CSV ডাউনলোড",
    dlBatchBtn: "ফলাফল CSV ডাউনলোড",
    loadingModel: "র‍্যান্ডম ফরেস্ট মডেল লোড হচ্ছে...",
    modelReady: (m) => `${m.n_estimators}টি ডিসিশন ট্রি প্রস্তুত · ${m.metrics?.total_samples?.toLocaleString() || ""}টি মাটি নমুনা · MAE ${m.metrics?.test_mae != null ? Number(m.metrics.test_mae).toFixed(4) : "—"}% OM · R² ${m.metrics?.test_r2 != null ? Number(m.metrics.test_r2).toFixed(4) : "—"}`,
    totalNHint: "ল্যাব মোডে মোট নাইট্রোজেন (g/kg, যেমন ০.৫–৪.০) ব্যবহার করুন; ৭-ইন-১ সহজলভ্য N (mg/kg) নয়।"
  }
};

const modelCache = new Map();
let currentLang = "en";
let currentBundle = null;
let lastSingleResult = null;
let lastBatchRows = null;

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (inQuotes) {
      if (c === '"' && text[i + 1] === '"') {
        field += '"';
        i++;
      } else if (c === '"') {
        inQuotes = false;
      } else {
        field += c;
      }
    } else if (c === '"') {
      inQuotes = true;
    } else if (c === ",") {
      row.push(field.trim());
      field = "";
    } else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field.trim());
      if (row.some((cell) => cell !== "")) rows.push(row);
      row = [];
      field = "";
    } else {
      field += c;
    }
  }
  row.push(field.trim());
  if (row.some((cell) => cell !== "")) rows.push(row);
  if (rows.length < 2) throw new Error("CSV must include a header row and at least 1 data row.");
  const headers = rows[0];
  return rows.slice(1).map((vals) => {
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = vals[idx] ?? "";
    });
    return obj;
  });
}

function toCsv(rows) {
  if (!rows.length) return "";
  const headers = Object.keys(rows[0]);
  const esc = (v) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [headers.join(","), ...rows.map((r) => headers.map((h) => esc(r[h])).join(","))].join("\n");
}

async function loadBundle(profile) {
  const statusEl = document.getElementById("model-status");
  const t = I18N[currentLang];
  if (modelCache.has(profile)) {
    currentBundle = modelCache.get(profile);
    statusEl.textContent = t.modelReady(currentBundle);
    return currentBundle;
  }
  statusEl.textContent = t.loadingModel;
  const fileMap = {
    "tropical-sensor": "./model/tropical_sensor.json",
    "available-npk": "./model/available_npk.json",
    "isda-lab": "./model/isda_lab.json"
  };
  const resp = await fetch(fileMap[profile]);
  if (!resp.ok) throw new Error(`Failed to fetch model bundle (${resp.status})`);
  const bundle = await resp.json();
  modelCache.set(profile, bundle);
  currentBundle = bundle;
  statusEl.textContent = t.modelReady(bundle);
  return bundle;
}

function getFormValues() {
  const profile = document.getElementById("profile-select").value;
  const nRaw = parseFloat(document.getElementById("inp-n").value);
  return {
    Temperature: parseFloat(document.getElementById("inp-temp").value),
    Moisture: parseFloat(document.getElementById("inp-moisture").value),
    EC: parseFloat(document.getElementById("inp-ec").value),
    pH: parseFloat(document.getElementById("inp-ph").value),
    N: profile === "isda-lab" ? Number.NaN : nRaw,
    N_total: profile === "isda-lab" ? nRaw : Number.NaN,
    P: parseFloat(document.getElementById("inp-p").value),
    K: parseFloat(document.getElementById("inp-k").value)
  };
}

function updateNitrogenUi() {
  const profile = document.getElementById("profile-select").value;
  const t = I18N[currentLang];
  const nLabel = document.getElementById("lbl-n");
  const nInput = document.getElementById("inp-n");
  const nHint = document.getElementById("lab-n-hint");
  if (profile === "isda-lab") {
    nLabel.textContent = t.nTotalLabel;
    nInput.step = "0.05";
    if (parseFloat(nInput.value) > 10) nInput.value = "1.40";
    nHint.textContent = t.totalNHint;
    nHint.hidden = false;
  } else {
    nLabel.textContent = profile === "tropical-sensor" ? t.nSensorUnused : t.nAvailLabel;
    nInput.step = "1";
    if (parseFloat(nInput.value) <= 5) nInput.value = "25";
    nHint.hidden = true;
  }
}

function renderSinglePrediction() {
  if (!currentBundle) return;
  const input = getFormValues();
  const res = predictSingleRow(currentBundle, input);
  lastSingleResult = { profile: currentBundle.profile, input, result: res, timestamp: new Date().toISOString() };

  document.getElementById("res-om").textContent = `${res.predicted_om.toFixed(3)}%`;
  document.getElementById("res-oc").textContent = `${res.predicted_oc.toFixed(3)}%`;
  document.getElementById("res-pi").textContent = `${res.lower_95.toFixed(3)}% – ${res.upper_95.toFixed(3)}%`;

  const gradeBadge = document.getElementById("res-grade");
  gradeBadge.textContent = currentLang === "bn" ? `${res.rating.gradeBn} (${res.rating.grade})` : res.rating.grade;
  gradeBadge.className = `grade-pill ${res.rating.badgeClass}`;
  document.getElementById("res-advice").textContent = currentLang === "bn" ? res.rating.adviceBn : res.rating.advice;

  // Visual 0–5% bar indicator
  const pct = Math.min(100, (res.predicted_om / 5.0) * 100);
  const loPct = Math.min(100, (res.lower_95 / 5.0) * 100);
  const hiPct = Math.min(100, (res.upper_95 / 5.0) * 100);
  const rangeBar = document.getElementById("pi-range-fill");
  const marker = document.getElementById("pi-point-marker");
  rangeBar.style.left = `${loPct}%`;
  rangeBar.style.width = `${Math.max(1.5, hiPct - loPct)}%`;
  marker.style.left = `${pct}%`;

  const alertBox = document.getElementById("glitch-alert");
  if (res.glitches.length > 0) {
    alertBox.textContent = `Sensor Guard: ${res.glitches.join(" | ")}`;
    alertBox.hidden = false;
  } else {
    alertBox.hidden = true;
  }
}

function applyLanguage() {
  const t = I18N[currentLang];
  document.documentElement.lang = currentLang === "bn" ? "bn" : "en";
  document.getElementById("txt-analyzer-title").textContent = t.analyzerTitle;
  document.getElementById("txt-analyzer-lead").textContent = t.analyzerLead;
  document.getElementById("lbl-profile").textContent = t.profileLabel;
  document.getElementById("lbl-presets").textContent = t.presetsLabel;
  document.getElementById("lbl-p").textContent = t.pLabel;
  document.getElementById("lbl-k").textContent = t.kLabel;
  document.getElementById("lbl-ph").textContent = t.phLabel;
  document.getElementById("lbl-ec").textContent = t.ecLabel;
  document.getElementById("lbl-temp").textContent = t.tempLabel;
  document.getElementById("lbl-moist").textContent = t.moistLabel;
  document.getElementById("btn-predict").textContent = t.predictBtn;
  document.getElementById("btn-dl-json").textContent = t.downloadJson;
  document.getElementById("txt-res-title").textContent = t.resultTitle;
  document.getElementById("txt-oc-sub").textContent = t.ocSub;
  document.getElementById("txt-pi-label").textContent = t.intervalLabel;
  document.getElementById("txt-grade-label").textContent = t.gradeLabel;
  document.getElementById("txt-csv-title").textContent = t.csvTitle;
  document.getElementById("txt-csv-lead").textContent = t.csvLead;
  document.getElementById("btn-sample-csv").textContent = t.sampleCsvBtn;
  document.getElementById("btn-dl-sample").textContent = t.dlSampleBtn;
  document.getElementById("btn-dl-batch").textContent = t.dlBatchBtn;
  updateNitrogenUi();
  if (currentBundle) {
    document.getElementById("model-status").textContent = t.modelReady(currentBundle);
    renderSinglePrediction();
  }
}

function renderBatchTable(rawRows, preds) {
  const wrap = document.getElementById("batch-preview-wrap");
  const tbody = document.getElementById("batch-tbody");
  tbody.innerHTML = "";
  lastBatchRows = rawRows.map((row, idx) => {
    const p = preds[idx];
    return {
      ...row,
      Predicted_OM_pct: p.predicted_om,
      Derived_OC_pct: p.predicted_oc,
      Lower_95: p.lower_95,
      Upper_95: p.upper_95,
      OM_Grade: p.grade,
      Glitch_Warnings: p.glitches.join("; ")
    };
  });

  lastBatchRows.slice(0, 50).forEach((r, idx) => {
    const tr = document.createElement("tr");
    const loc = r.Location || r.location || `Row ${idx + 1}`;
    const cells = [
      loc,
      r.pH ?? r.ph ?? "—",
      r.EC ?? r.ec ?? "—",
      r.P ?? r.p ?? "—",
      r.K ?? r.k ?? "—",
      r.Predicted_OM_pct.toFixed(4),
      `${r.Lower_95.toFixed(3)} – ${r.Upper_95.toFixed(3)}`,
      r.OM_Grade
    ];
    cells.forEach((val) => {
      const td = document.createElement("td");
      td.textContent = String(val);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });

  wrap.hidden = false;
  document.getElementById("btn-dl-batch").disabled = false;
  document.getElementById("batch-count").textContent = `Scored ${lastBatchRows.length} row(s) locally in browser using ${currentBundle.profile}.`;
}

async function initApp() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }

  const profileSel = document.getElementById("profile-select");
  profileSel.addEventListener("change", async () => {
    updateNitrogenUi();
    await loadBundle(profileSel.value);
    renderSinglePrediction();
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      document.getElementById("inp-temp").value = p.Temperature;
      document.getElementById("inp-moisture").value = p.Moisture;
      document.getElementById("inp-ec").value = p.EC;
      document.getElementById("inp-ph").value = p.pH;
      document.getElementById("inp-n").value = profileSel.value === "isda-lab" ? p.N_total : p.N;
      document.getElementById("inp-p").value = p.P;
      document.getElementById("inp-k").value = p.K;
      renderSinglePrediction();
    });
  });

  document.getElementById("sensor-form").addEventListener("submit", (e) => {
    e.preventDefault();
    renderSinglePrediction();
  });

  ["inp-temp", "inp-moisture", "inp-ec", "inp-ph", "inp-n", "inp-p", "inp-k"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => renderSinglePrediction());
  });

  document.getElementById("btn-lang-en").addEventListener("click", () => {
    currentLang = "en";
    document.getElementById("btn-lang-en").setAttribute("aria-pressed", "true");
    document.getElementById("btn-lang-bn").setAttribute("aria-pressed", "false");
    applyLanguage();
  });
  document.getElementById("btn-lang-bn").addEventListener("click", () => {
    currentLang = "bn";
    document.getElementById("btn-lang-en").setAttribute("aria-pressed", "false");
    document.getElementById("btn-lang-bn").setAttribute("aria-pressed", "true");
    applyLanguage();
  });

  document.getElementById("btn-dl-json").addEventListener("click", () => {
    if (!lastSingleResult) return;
    const blob = new Blob([JSON.stringify(lastSingleResult, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `soil-om-report-${lastSingleResult.profile}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  });

  document.getElementById("csv-file-input").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const errEl = document.getElementById("csv-error");
    errEl.hidden = true;
    try {
      const text = await file.text();
      const rows = parseCsv(text);
      const bundle = await loadBundle(profileSel.value);
      renderBatchTable(rows, predictWithForestBundle(bundle, rows));
    } catch (err) {
      errEl.textContent = err.message;
      errEl.hidden = false;
    }
  });

  const sampleRows = [PRESETS.cumilla, PRESETS.garden, PRESETS.uttaraLal, PRESETS.uttara, PRESETS.cumilla2];
  document.getElementById("btn-sample-csv").addEventListener("click", async () => {
    const bundle = await loadBundle(profileSel.value);
    renderBatchTable(sampleRows, predictWithForestBundle(bundle, sampleRows));
  });

  document.getElementById("btn-dl-sample").addEventListener("click", () => {
    const csv = toCsv(sampleRows.map(({ N_total, ...rest }) => rest));
    const blob = new Blob([csv], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "sample_7in1_npk_readings.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  document.getElementById("btn-dl-batch").addEventListener("click", () => {
    if (!lastBatchRows) return;
    const blob = new Blob([toCsv(lastBatchRows)], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `soil-om-scored-${currentBundle.profile}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
  });

  applyLanguage();
  await loadBundle(profileSel.value);
  renderSinglePrediction();
}

initApp();
