/**
 * Pure JavaScript RandomForestRegressor Pipeline Evaluator
 * Executes exact exported scikit-learn Pipeline artifacts:
 *   SchemaStandardizer -> SoilDomainCleaner -> SimpleImputer ->
 *   SoilInteractionEngineer -> RobustScaler -> RandomForestRegressor
 */

export const VAN_BEMMELEN_FACTOR = 1.724;

export const COLUMN_ALIASES = {
  n: "N",
  nitrogen: "N",
  n_total: "N_total",
  nitrogen_total: "N_total",
  p: "P",
  phosphorus: "P",
  phosphorous: "P",
  phosphorus_extractable: "P",
  k: "K",
  potassium: "K",
  potassium_extractable: "K",
  ph: "pH",
  ph_value: "pH",
  ph_h2o: "pH",
  ec: "EC",
  electrical_conductivity: "EC",
  temp: "Temperature",
  temperature: "Temperature",
  humidity: "Moisture",
  moisture: "Moisture",
  soil_moisture: "Moisture",
};

export function standardizeSensorRow(rawRow) {
  const out = {};
  for (const [col, val] of Object.entries(rawRow || {})) {
    const key = String(col).trim().toLowerCase().replace(/[\s-]+/g, "_");
    const canonical = COLUMN_ALIASES[key] || col;
    if (canonical in out && out[canonical] !== null && out[canonical] !== "" && out[canonical] !== undefined) {
      continue;
    }
    out[canonical] = val;
  }
  return out;
}

export function classifySoilOM(omPct) {
  if (omPct < 1.0) {
    return {
      grade: "Very Low",
      gradeBn: "অত্যন্ত কম",
      badgeClass: "grade-very-low",
      advice: "Organic-matter depleted. Incorporate well-decomposed compost, vermicompost, and crop residues.",
      adviceBn: "জৈব পদার্থ অত্যন্ত কম। পচা কম্পোস্ট, কেঁচো সার ও ফসলের অবশিষ্টাংশ মাটিতে মেশান।",
    };
  }
  if (omPct < 1.7) {
    return {
      grade: "Low",
      gradeBn: "কম",
      badgeClass: "grade-low",
      advice: "Low organic matter for mineral cropland. Add seasonal organic compost and green manure.",
      adviceBn: "চাষের মাটির জন্য জৈব পদার্থ কম। মৌসুমি জৈব কম্পোস্ট ও সবুজ সার ব্যবহার করুন।",
    };
  }
  if (omPct < 3.4) {
    return {
      grade: "Medium",
      gradeBn: "মাঝারি",
      badgeClass: "grade-medium",
      advice: "Moderate organic matter. Maintain regular compost cycling and avoid excessive tillage.",
      adviceBn: "মাঝারি মাত্রার জৈব পদার্থ। নিয়মিত কম্পোস্ট প্রয়োগ ও পরিমিত চাষ বজায় রাখুন।",
    };
  }
  return {
    grade: "High",
    gradeBn: "উচ্চ",
    badgeClass: "grade-high",
    advice: "High soil organic matter with strong cation exchange and moisture retention capacity.",
    adviceBn: "উচ্চ জৈব পদার্থসমৃদ্ধ মাটি; পানি ও পুষ্টি ধারণক্ষমতা ভালো।",
  };
}

function linearPercentile(sortedValues, q) {
  const n = sortedValues.length;
  if (n === 0) return 0;
  if (n === 1) return sortedValues[0];
  const pos = (q / 100) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sortedValues[lo];
  return sortedValues[lo] + (pos - lo) * (sortedValues[hi] - sortedValues[lo]);
}

function predictSingleTree(tree, scaledVec) {
  let node = 0;
  const { cl, cr, f, th, v } = tree;
  while (cl[node] !== -1) {
    const featIdx = f[node];
    node = scaledVec[featIdx] <= th[node] ? cl[node] : cr[node];
  }
  return v[node];
}

export function predictSingleRow(bundle, rawRow) {
  const row = standardizeSensorRow(rawRow);
  const glitches = [];
  const cleaned = {};

  bundle.feature_columns.forEach((col, idx) => {
    const rawVal = row[col];
    let num = rawVal === null || rawVal === undefined || rawVal === "" ? Number.NaN : Number(rawVal);
    if (!Number.isFinite(num)) {
      num = Number.NaN;
    } else if (bundle.bounds && bundle.bounds[col]) {
      const [lo, hi] = bundle.bounds[col];
      if (num < lo || num > hi) {
        glitches.push(`${col}=${num} outside [${lo}, ${hi}] (imputed with median ${bundle.imputer_medians[idx].toFixed(3)})`);
        num = Number.NaN;
      }
    }
    cleaned[col] = Number.isNaN(num) ? bundle.imputer_medians[idx] : num;
  });

  // Also check auxiliary 7-in-1 fields (e.g., pH, Temperature, Moisture) for glitch notices
  for (const [auxCol, bounds] of Object.entries({ pH: [3.0, 10.5], Temperature: [-5, 65], Moisture: [0, 100] })) {
    if (!bundle.feature_columns.includes(auxCol) && row[auxCol] !== undefined && row[auxCol] !== "" && row[auxCol] !== null) {
      const v = Number(row[auxCol]);
      if (Number.isFinite(v) && (v < bounds[0] || v > bounds[1])) {
        glitches.push(`${auxCol}=${v} outside [${bounds[0]}, ${bounds[1]}]`);
      }
    }
  }

  const eps = bundle.eps ?? 1e-3;
  const feats = { ...cleaned };
  const has = (k) => Object.prototype.hasOwnProperty.call(cleaned, k);

  if (has("N") && has("P") && has("K")) {
    feats.NPK_sum = cleaned.N + cleaned.P + cleaned.K;
    feats.N_to_P = cleaned.N / (Math.abs(cleaned.P) + eps);
    feats.N_to_K = cleaned.N / (Math.abs(cleaned.K) + eps);
  }
  if (has("EC") && has("pH")) {
    feats.EC_per_pH = cleaned.EC / (Math.abs(cleaned.pH) + eps);
  }
  if (has("EC") && has("Moisture")) {
    feats.EC_x_Moisture = cleaned.EC * cleaned.Moisture;
  }
  if (has("Temperature") && has("Moisture")) {
    feats.Temp_x_Moisture = cleaned.Temperature * cleaned.Moisture;
  }

  if (bundle.include_extended) {
    if (has("P") && has("K")) {
      feats.P_to_K = cleaned.P / (Math.abs(cleaned.K) + eps);
    }
    if (has("EC") && has("K")) {
      feats.EC_x_K = cleaned.EC * cleaned.K;
    }
    if (has("N_total") && has("P")) {
      feats.N_total_to_P = (cleaned.N_total * 1000.0) / (Math.abs(cleaned.P) + eps);
    }
    if (has("N_total") && has("K")) {
      feats.N_total_to_K = (cleaned.N_total * 1000.0) / (Math.abs(cleaned.K) + eps);
    }
    for (const col of ["P", "K", "EC"]) {
      if (has(col)) {
        feats[`log_${col}`] = Math.log1p(Math.max(0.0, cleaned[col]));
      }
    }
  }

  const scaledVec = bundle.engineered_features.map((name, i) => {
    const scale = bundle.scaler_scale[i] || 1.0;
    return (feats[name] - bundle.scaler_center[i]) / scale;
  });

  const treePreds = bundle.trees.map((tree) => predictSingleTree(tree, scaledVec));
  const sum = treePreds.reduce((a, b) => a + b, 0);
  const meanPred = Math.max(0.0, sum / treePreds.length);
  const sorted = [...treePreds].sort((a, b) => a - b);
  const lower95 = Math.max(0.0, linearPercentile(sorted, 2.5));
  const upper95 = Math.max(0.0, linearPercentile(sorted, 97.5));
  const rating = classifySoilOM(meanPred);

  return {
    predicted_om: Number(meanPred.toFixed(4)),
    predicted_oc: Number((meanPred / VAN_BEMMELEN_FACTOR).toFixed(4)),
    lower_95: Number(lower95.toFixed(4)),
    upper_95: Number(upper95.toFixed(4)),
    grade: rating.grade,
    rating,
    glitches,
    cleaned_inputs: cleaned,
  };
}

export function predictWithForestBundle(bundle, rawRows) {
  if (!Array.isArray(rawRows) || rawRows.length === 0) {
    throw new Error("Input sensor dataset contains 0 rows.");
  }
  return rawRows.map((r) => predictSingleRow(bundle, r));
}
