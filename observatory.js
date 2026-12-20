import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ---------------------------------------------------------------------------
// Load single data/runs_bundle.json (no duplicate runs_bundle.js)
// ---------------------------------------------------------------------------
async function loadBundle() {
  const res = await fetch("./data/runs_bundle.json", { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Failed to fetch ./data/runs_bundle.json (HTTP ${res.status})`);
  }
  return res.json();
}

function nearestRefObs(baselineObs, feats, status) {
  const pool = (baselineObs || []).filter((o) => o.audio_url && o.image_url);
  if (!pool.length) return null;
  const same = pool.filter((o) => o.status === status);
  const list = same.length ? same : pool;
  const pairs = [["snr_db", 25], ["min_cosine_distance", 0.4], ["eco_plausibility", 1]];
  let best = list[0];
  let bestScore = Infinity;
  for (const cand of list) {
    let sum = 0;
    let used = 0;
    for (const [k, scale] of pairs) {
      const a = feats[k];
      const b = cand[k];
      if (typeof a === "number" && Number.isFinite(a) && typeof b === "number" && Number.isFinite(b)) {
        sum += Math.min(1, Math.abs(a - b) / scale) ** 2;
        used++;
      }
    }
    const score = used ? sum / used : 1;
    if (score < bestScore) {
      bestScore = score;
      best = cand;
    }
  }
  return best;
}

function avgFinite(vals) {
  const clean = vals.filter((v) => typeof v === "number" && Number.isFinite(v));
  return clean.length ? clean.reduce((a, b) => a + b, 0) / clean.length : null;
}

function medianFinite(vals) {
  const clean = vals.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
  if (!clean.length) return null;
  const mid = Math.floor(clean.length / 2);
  return clean.length % 2 ? clean[mid] : (clean[mid - 1] + clean[mid]) / 2;
}

function caseFeatureDist(a, b) {
  const scales = [["snr_db", 25], ["min_cosine_distance", 0.4], ["eco_plausibility", 1.0]];
  let sum = 0;
  let used = 0;
  for (const [k, scale] of scales) {
    if (typeof a[k] === "number" && Number.isFinite(a[k]) && typeof b[k] === "number" && Number.isFinite(b[k])) {
      sum += Math.min(1, Math.abs(a[k] - b[k]) / scale) ** 2;
      used++;
    }
  }
  if (a.has_audio !== b.has_audio) { sum += 0.36; used++; }
  if (a.has_image !== b.has_image) { sum += 0.36; used++; }
  return used ? Math.sqrt(sum / used) : 1.0;
}

function buildCaseClustersAndLinks(observations, tauUnknown, minClusterSize = 2) {
  const candidates = observations.filter((o) => o.status === "UNKNOWN_CANDIDATE");
  const pairDists = [];
  for (let i = 0; i < candidates.length; i++) {
    for (let j = i + 1; j < candidates.length; j++) {
      pairDists.push(caseFeatureDist(candidates[i], candidates[j]));
    }
  }
  pairDists.sort((a, b) => a - b);
  const adaptive = pairDists.length
    ? Math.min(0.68, Math.max(0.28, pairDists[Math.floor(pairDists.length * 0.45)]))
    : 0.45;

  // Connected-component clustering among similar UNKNOWN_CANDIDATE cases.
  const parent = candidates.map((_, i) => i);
  const find = (x) => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  const union = (a, b) => { parent[find(a)] = find(b); };
  for (let i = 0; i < candidates.length; i++) {
    for (let j = i + 1; j < candidates.length; j++) {
      if (caseFeatureDist(candidates[i], candidates[j]) <= adaptive) union(i, j);
    }
  }
  const groupsMap = new Map();
  candidates.forEach((obs, i) => {
    const root = find(i);
    if (!groupsMap.has(root)) groupsMap.set(root, []);
    groupsMap.get(root).push(obs);
  });

  const rawGroups = [...groupsMap.values()]
    .filter((g) => g.length >= minClusterSize)
    .sort((a, b) => b.length - a.length);

  const clusters = rawGroups.map((members, idx) => {
    const cid = `CANDIDATE_${idx}`;
    members.forEach((m) => { m.cluster_id = cid; });
    const meanDist = avgFinite(members.map((m) => m.min_cosine_distance)) ?? 0;
    const meanSnr = avgFinite(members.map((m) => m.snr_db));
    const meanEco = avgFinite(members.map((m) => m.eco_plausibility)) ?? 0.5;
    const meanBlur = avgFinite(members.map((m) => m.blur_score)) ?? 0;
    const margin = meanDist - tauUnknown;
    const sizeComp = Math.min(1, members.length / 8);
    const habitats = [...new Set(members.map((m) => m.habitat).filter(Boolean))];
    const sensors = [...new Set(members.map((m) => m.sensor).filter(Boolean))];
    const hours = members.map((m) => m.hour).filter((h) => typeof h === "number" && Number.isFinite(h));
    const spreadComp = Math.min(1, habitats.length / 3);
    const novComp = Math.min(1, Math.max(0.15, Math.abs(meanDist)));
    const qualComp = Math.min(1, Math.max(0.15, meanSnr !== null ? (meanSnr + 5) / 35 : meanEco));
    const score = Number((0.30 * sizeComp + 0.20 * spreadComp + 0.30 * novComp + 0.20 * qualComp).toFixed(4));
    const score100 = Math.round(score * 100);
    const modBreakdown = {};
    members.forEach((m) => { modBreakdown[m.modality_mode] = (modBreakdown[m.modality_mode] || 0) + 1; });
    return {
      cluster_id: cid,
      size: members.length,
      priority_score: score,
      priority_score_100: score100,
      priority_components: {
        cluster_size: Number(sizeComp.toFixed(4)),
        sensor_spread: Number(spreadComp.toFixed(4)),
        temporal_spread: 0.5,
        novelty_margin: Number(novComp.toFixed(4)),
        quality_score: Number(qualComp.toFixed(4)),
      },
      habitats,
      sensors,
      hour_range: hours.length ? [Math.min(...hours), Math.max(...hours)] : [0, 23],
      mean_min_cosine_distance: Number(meanDist.toFixed(3)),
      novelty_margin: Number(margin.toFixed(4)),
      mean_snr_db: meanSnr !== null ? Number(meanSnr.toFixed(2)) : null,
      mean_blur_score: Number(meanBlur.toFixed(2)),
      modality_breakdown: modBreakdown,
      cross_modal_stitched: habitats.length > 1,
      expedition_plan: {
        recommended_sample_rate_hz: 48000,
        camera_mode: "Daytime RGB camera trap",
        primary_sensor: sensors[0] || "—",
        optimal_hours: hours.length ? `${String(Math.floor(Math.min(...hours))).padStart(2, "0")}:00–${String(Math.floor(Math.max(...hours))).padStart(2, "0")}:00` : "Any",
        target_habitats: habitats,
      },
      member_ids: members.map((m) => m.obs_id),
      taxonomic_enabled: false,
      taxonomic_hypothesis: null,
      taxonomic_message: "no taxonomic model loaded.",
      summary: `${members.length} similar UNKNOWN_CANDIDATE cases grouped by feature proximity (${habitats.join(", ")}). Mean ref distance: ${meanDist.toFixed(3)}${meanSnr !== null ? `, mean SNR: ${meanSnr.toFixed(1)} dB` : ""}.`,
    };
  });

  // Build crisp fragment link filaments (2 nearest intra-cluster neighbors + 1 nearest focus neighbor).
  const links = [];
  const seenEdge = new Set();
  const addLink = (a, b, dist) => {
    const key = a.obs_id < b.obs_id ? `${a.obs_id}|${b.obs_id}` : `${b.obs_id}|${a.obs_id}`;
    if (seenEdge.has(key)) return;
    seenEdge.add(key);
    links.push({
      source_obs_id: a.obs_id,
      target_obs_id: b.obs_id,
      cosine_distance: Number(dist.toFixed(4)),
      hour_diff: a.hour !== null && b.hour !== null ? Math.abs(a.hour - b.hour) : 0,
      same_sensor: a.sensor === b.sensor,
      same_habitat: a.habitat === b.habitat,
      source_cluster: a.cluster_id,
      target_cluster: b.cluster_id,
    });
  };

  for (const members of rawGroups) {
    for (const a of members) {
      const nearest = members
        .filter((b) => b !== a)
        .map((b) => ({ b, d: caseFeatureDist(a, b) }))
        .sort((x, y) => x.d - y.d)
        .slice(0, 2);
      for (const { b, d } of nearest) addLink(a, b, d);
    }
  }
  const focus = observations.filter((o) => o.status !== "KNOWN" && o.status !== "SKIPPED");
  for (const a of focus) {
    const peer = focus
      .filter((b) => b !== a && b.status === a.status)
      .map((b) => ({ b, d: caseFeatureDist(a, b) }))
      .sort((x, y) => x.d - y.d)[0];
    if (peer && peer.d <= 0.65) addLink(a, peer.b, peer.d);
  }

  return {
    clusters,
    fragment_links: {
      policy: "feature_proximity_knn",
      n_focus_observations: focus.length,
      n_links: links.length,
      links,
    },
  };
}

function matchWildlifeObs(catalog, c, status, index) {
  if (!catalog || !catalog.length) return null;
  const spNorm = String(c?.species || "").trim().toLowerCase();
  const habNorm = String(c?.habitat || "").trim().toLowerCase();
  let pool = [];
  if (status === "NOISE") {
    pool = catalog.filter((w) => w.species === "Ambient interference" && w.audio_url);
  } else if (status === "KNOWN") {
    if (spNorm) pool = catalog.filter((w) => w.species.toLowerCase() === spNorm && w.image_url && w.audio_url);
    if (!pool.length) pool = catalog.filter((w) => !["Unidentified signal", "Ambient interference"].includes(w.species) && w.image_url && w.audio_url);
  } else {
    pool = catalog.filter((w) => w.species === "Unidentified signal" && w.image_url && w.audio_url);
  }
  if (!pool.length) pool = catalog.filter((w) => w.image_url && w.audio_url);
  if (!pool.length) return null;
  if (habNorm) {
    const habPool = pool.filter((w) => w.habitat.toLowerCase() === habNorm);
    if (habPool.length) pool = habPool;
  }
  return pool[index % pool.length];
}

function buildSavedDatasetRun(saved, baselineRun, catalog = []) {
  const baselineObs = baselineRun?.observations || [];
  const cases = saved.cases || [];
  const rng = mulberry32(42 + cases.length * 13);
  const sectorAngles = {
    KNOWN: 0,
    AMBIGUOUS: Math.PI * 0.5,
    UNKNOWN_CANDIDATE: Math.PI,
    NOISE: Math.PI * 1.5,
  };

  const parsed = cases.map((c, i) => {
    let feats = {};
    try {
      const obj = JSON.parse(c.question);
      if (obj && typeof obj === "object") feats = obj;
    } catch { /* prose case */ }
    return { c, i, feats };
  });

  const allDists = parsed.map((p) => p.feats.min_cosine_distance).filter((v) => typeof v === "number" && Number.isFinite(v));
  const maxDist = Math.max(0.25, ...(allDists.length ? allDists : [0.25]));

  const observations = parsed.map(({ c, i, feats }) => {
    const hasAudio = Boolean(feats.has_audio);
    const hasImage = Boolean(feats.has_image);
    const wRef = matchWildlifeObs(catalog, c, c.status, i);
    const ref = nearestRefObs(baselineObs, feats, c.status);
    const snr = typeof feats.snr_db === "number" && Number.isFinite(feats.snr_db) ? feats.snr_db : null;
    const dist = typeof feats.min_cosine_distance === "number" && Number.isFinite(feats.min_cosine_distance) ? feats.min_cosine_distance : null;
    const eco = typeof feats.eco_plausibility === "number" && Number.isFinite(feats.eco_plausibility) ? feats.eco_plausibility : null;
    const modalityMode = hasAudio && hasImage ? "audio+vision" : hasAudio ? "audio_only" : hasImage ? "vision_only" : "none";
    const refSpecies = c.species || (wRef ? wRef.species : c.status === "KNOWN" ? "Reference match" : c.status === "NOISE" ? "Ambient interference" : "Unidentified signal");
    const refHabitat = c.habitat || (wRef ? wRef.habitat : hasAudio && hasImage ? "Audio + Image" : hasAudio ? "Audio only" : hasImage ? "Image only" : "Text only");
    const refHour = Number.isInteger(c.hour) ? c.hour : (wRef && Number.isInteger(wRef.hour) ? wRef.hour : (hasAudio && ref ? ref.hour : null));
    const imgUrl = hasImage ? (c.image_url || (wRef ? wRef.image_url : ref ? ref.image_url : null)) : null;
    const audUrl = hasAudio ? (c.audio_url || (wRef ? wRef.audio_url : `/api/adaption/saved/${encodeURIComponent(saved.id)}/audio/${i}`)) : null;
    const isRealMedia = Boolean(c.image_url || c.audio_url || wRef);

    // Radial layout driven directly by min_cosine_distance so threshold shells align accurately.
    const rNorm = dist !== null ? Math.min(1.0, dist / maxDist) : 0.7;
    const radius = 1.4 + rNorm * 8.6;
    const baseAngle = sectorAngles[c.status] ?? 0;
    const angle = baseAngle + (rng() - 0.5) * 1.35;
    const y = eco !== null ? (eco - 0.5) * 7.5 : (rng() - 0.5) * 4.5;
    const xyz = [
      Number((Math.cos(angle) * radius).toFixed(4)),
      Number(y.toFixed(4)),
      Number((Math.sin(angle) * radius).toFixed(4)),
    ];

    return {
      obs_id: `CASE_${String(i + 1).padStart(3, "0")}`,
      status: c.status,
      source: saved.source,
      sensor: c.sensor || (wRef ? wRef.sensor : saved.source),
      habitat: refHabitat,
      hour: refHour,
      peak_freq_hz: hasAudio && ref ? ref.peak_freq_hz : null,
      has_audio: hasAudio,
      has_image: hasImage,
      modality_mode: modalityMode,
      snr_db: snr,
      blur_score: hasImage && ref ? ref.blur_score : null,
      is_blurry_image: hasImage && ref ? Boolean(ref.is_blurry_image) : false,
      is_noisy_audio: snr !== null ? snr < 8 : false,
      min_cosine_distance: dist,
      fused_dist: dist,
      audio_only_dist: hasAudio ? dist : null,
      vision_only_dist: hasImage ? dist : null,
      eco_plausibility: eco,
      novelty_margin: dist !== null ? Number(dist.toFixed(4)) : 0,
      priority_score: c.status === "UNKNOWN_CANDIDATE" ? 0.85 : c.status === "AMBIGUOUS" ? 0.55 : 0.2,
      cluster_id: null,
      nearest_known_label: refSpecies,
      field_brief: c.explanation || "",
      audio_url: audUrl,
      image_url: imgUrl,
      xai_image_url: isRealMedia ? null : (hasImage && ref ? ref.xai_image_url : null),
      ref_obs_id: c.ref_obs_id || (wRef ? wRef.obs_id : ref ? ref.obs_id : null),
      media_credit: c.media_credit || (isRealMedia ? `${wRef?.origin || "iNaturalist"} ${wRef?.license || "CC0"}` : null),
      generated_audio: hasAudio && !audUrl?.startsWith("media/"),
      original_sample_rate: hasAudio ? 22050 : null,
      audio_encoder_id: saved.source,
      audio_encoder_status: "synthetic_features",
      vision_encoder_id: saved.source,
      vision_encoder_status: "synthetic_features",
      taxonomic_status: "disabled",
      xyz,
    };
  });

  const knownDists = observations.filter((o) => o.status === "KNOWN").map((o) => o.min_cosine_distance);
  const unkDists = observations.filter((o) => o.status === "UNKNOWN_CANDIDATE").map((o) => o.min_cosine_distance);
  const noiseSnrs = observations.filter((o) => o.status === "NOISE").map((o) => o.snr_db);
  const tauKnown = medianFinite(knownDists) ?? baselineRun?.calibrated?.tau_known ?? 0.08;
  const tauUnknownRaw = medianFinite(unkDists) ?? Math.max(tauKnown + 0.08, baselineRun?.calibrated?.tau_unknown ?? 0.22);
  const tauUnknown = Math.max(tauKnown + 0.01, tauUnknownRaw);
  const noiseSnr = medianFinite(noiseSnrs) ?? baselineRun?.calibrated?.noise_snr_db ?? 10.0;
  const blurThreshold = baselineRun?.calibrated?.blur_threshold ?? 3000;
  const { clusters, fragment_links } = buildCaseClustersAndLinks(observations, tauUnknown, 2);

  // Pull clustered members gently toward their cluster centroid in 3D so halos wrap tightly.
  for (const c of clusters) {
    const members = observations.filter((o) => o.cluster_id === c.cluster_id);
    if (!members.length) continue;
    const cx = avgFinite(members.map((m) => m.xyz[0])) ?? 0;
    const cy = avgFinite(members.map((m) => m.xyz[1])) ?? 0;
    const cz = avgFinite(members.map((m) => m.xyz[2])) ?? 0;
    for (const m of members) {
      m.xyz = [
        Number((cx + (m.xyz[0] - cx) * 0.62).toFixed(4)),
        Number((cy + (m.xyz[1] - cy) * 0.62).toFixed(4)),
        Number((cz + (m.xyz[2] - cz) * 0.62).toFixed(4)),
      ];
    }
  }

  const statusCounts = { KNOWN: 0, AMBIGUOUS: 0, UNKNOWN_CANDIDATE: 0, NOISE: 0 };
  for (const o of observations) {
    if (statusCounts[o.status] !== undefined) statusCounts[o.status]++;
  }

  // Real shift bars comparing loaded dataset against v0_baseline.
  const baseSnr = avgFinite(baselineObs.map((o) => o.snr_db)) ?? 20;
  const baseDist = avgFinite(baselineObs.map((o) => o.min_cosine_distance)) ?? 0.08;
  const baseEco = avgFinite(baselineObs.map((o) => o.eco_plausibility)) ?? 0.7;
  const curSnr = avgFinite(observations.map((o) => o.snr_db)) ?? baseSnr;
  const curDist = avgFinite(observations.map((o) => o.min_cosine_distance)) ?? baseDist;
  const curEco = avgFinite(observations.map((o) => o.eco_plausibility)) ?? baseEco;
  const curMissing = observations.filter((o) => !o.has_audio || !o.has_image).length / Math.max(1, observations.length);

  const makeBar = (dimension, value, tol) => {
    const ratio = value / tol;
    return {
      dimension,
      ratio_to_tolerance: ratio,
      display_height: Math.min(2.2, Math.max(0.1, ratio)),
      shifted: ratio > 1.0,
    };
  };
  const shiftBars = [
    makeBar("snr_db_shift", Math.abs(curSnr - baseSnr), 6.0),
    makeBar("distance_shift", Math.abs(curDist - baseDist), 0.12),
    makeBar("eco_plaus_shift", Math.abs(curEco - baseEco), 0.2),
    makeBar("missing_modality_rate", curMissing, 0.25),
  ];
  const shiftedDims = shiftBars.filter((b) => b.shifted).map((b) => b.dimension);

  const runKey = `saved:${saved.id}`;
  return {
    runKey,
    displayLabel: `${saved.name} [${observations.length} cases · ${saved.source}]`,
    run: {
      run_id: runKey,
      dataset_id: saved.id,
      source: saved.source,
      random_seed: 42,
      observations,
      fragment_links,
      naturalist: {
        clusters,
        n_candidate_clusters: clusters.length,
        taxonomic_enabled: false,
        priority_formula: "0.30*cluster_size + 0.20*modality_spread + 0.30*novelty_distance + 0.20*quality_score",
      },
      calibrated: {
        calibration_source: "saved_cases",
        est_unknowns: statusCounts.UNKNOWN_CANDIDATE,
        fallbacks_used: [],
        tau_known: tauKnown,
        tau_unknown: tauUnknown,
        noise_snr_db: noiseSnr,
        blur_threshold: blurThreshold,
        min_cluster_size: 3,
        parameters: {
          tau_known: { value: tauKnown, method: "median_known_cases", n: knownDists.filter((v) => v !== null).length, fallback_used: false },
          tau_unknown: { value: tauUnknown, method: "median_unknown_cases", n: unkDists.filter((v) => v !== null).length, fallback_used: false },
          noise_snr_db: { value: noiseSnr, method: "median_noise_cases", n: noiseSnrs.filter((v) => v !== null).length, fallback_used: false },
          blur_threshold: { value: blurThreshold, method: "baseline_reference", n: baselineObs.length, fallback_used: false },
          min_cluster_size: { value: 3, method: "default_floor", n: observations.length, fallback_used: false },
        },
      },
      shift: { shifted_dimensions: shiftedDims },
      shift_bars: shiftBars,
      report_md: `### ${saved.name}\n- Source: \`${saved.source}\`\n- Total cases: \`${observations.length}\`\n- KNOWN: \`${statusCounts.KNOWN}\` · AMBIGUOUS: \`${statusCounts.AMBIGUOUS}\` · UNKNOWN_CANDIDATE: \`${statusCounts.UNKNOWN_CANDIDATE}\` · NOISE: \`${statusCounts.NOISE}\`\n- Audio/image previews are matched to the nearest synthetic baseline observation (\`v0_baseline\`) because training cases contain numeric features only.`,
      meta: {
        manifest_path: "canopy.sqlite3 (adaption_datasets)",
        policy: baselineRun?.meta?.policy || { max_background_points: 400 },
        encoders: {
          audio: { encoder_id: saved.source, status: "fallback" },
          vision: { encoder_id: saved.source, status: "fallback" },
        },
        gate_report: {
          checks: [
            {
              name: "sqlite_loaded",
              passed: observations.length > 0,
              details: `Loaded ${observations.length} validated cases from canopy.sqlite3 (${saved.source}).`,
              counts: statusCounts,
            },
            {
              name: "media_preview",
              passed: true,
              details: "Audio and image previews come from the nearest v0_baseline reference observation when has_audio/has_image is true.",
              counts: {
                audio_present: observations.filter((o) => o.has_audio).length,
                image_present: observations.filter((o) => o.has_image).length,
              },
            },
          ],
        },
      },
    },
  };
}

function buildSavedFieldRun(payload, entry, baselineRun) {
  const baselineObs = baselineRun?.observations || [];
  const rawObs = payload?.observations || [];
  const rng = mulberry32(101 + entry.id * 31);
  const sectorAngles = {
    KNOWN: 0,
    AMBIGUOUS: Math.PI * 0.5,
    UNKNOWN_CANDIDATE: Math.PI,
    NOISE: Math.PI * 1.5,
    SKIPPED: Math.PI * 1.75,
  };
  const allDists = rawObs
    .map((o) => (typeof o.min_cosine_distance === "number" ? o.min_cosine_distance : typeof o.novelty_margin === "number" ? o.novelty_margin : null))
    .filter((v) => typeof v === "number" && Number.isFinite(v));
  const maxDist = Math.max(0.25, ...(allDists.length ? allDists : [0.25]));

  const observations = rawObs.map((o) => {
    const hasAudio = Boolean(o.has_audio);
    const hasImage = Boolean(o.has_image);
    const distRaw = typeof o.min_cosine_distance === "number" && Number.isFinite(o.min_cosine_distance)
      ? o.min_cosine_distance
      : typeof o.novelty_margin === "number" && Number.isFinite(o.novelty_margin)
        ? Math.max(0, o.novelty_margin)
        : o.status === "KNOWN" ? 0.04 : o.status === "AMBIGUOUS" ? 0.14 : o.status === "UNKNOWN_CANDIDATE" ? 0.28 : 0.12;
    const snr = typeof o.snr_db === "number" && Number.isFinite(o.snr_db) ? o.snr_db : null;
    const eco = typeof o.eco_plausibility === "number" && Number.isFinite(o.eco_plausibility) ? o.eco_plausibility : null;
    const rNorm = Math.min(1.0, distRaw / maxDist);
    const radius = 1.4 + rNorm * 8.6;
    const angle = (sectorAngles[o.status] ?? 0) + (rng() - 0.5) * 1.2;
    const y = eco !== null ? (eco - 0.5) * 7.2 : (rng() - 0.5) * 4.0;
    const mod = hasAudio && hasImage ? "audio+vision" : hasAudio ? "audio_only" : hasImage ? "vision_only" : "none";
    const brief = [o.field_brief, o.pattern_id ? `Pattern: ${o.pattern_id}` : "", o.assessment?.after ? `Reassessed: ${o.assessment.before} → ${o.assessment.after}` : ""].filter(Boolean).join(" · ");
    return {
      obs_id: o.obs_id,
      status: o.status,
      source: `saved_import_${entry.id}`,
      sensor: o.sensor || "Field sensor",
      habitat: o.habitat || "unspecified",
      hour: typeof o.hour === "number" && Number.isFinite(o.hour) ? o.hour : null,
      peak_freq_hz: typeof o.peak_freq_hz === "number" && Number.isFinite(o.peak_freq_hz) ? o.peak_freq_hz : null,
      has_audio: hasAudio,
      has_image: hasImage,
      modality_mode: mod,
      snr_db: snr,
      blur_score: typeof o.blur_score === "number" && Number.isFinite(o.blur_score) ? o.blur_score : null,
      is_blurry_image: Boolean(o.is_blurry_image),
      is_noisy_audio: Boolean(o.is_noisy_audio),
      min_cosine_distance: distRaw,
      fused_dist: distRaw,
      audio_only_dist: hasAudio ? distRaw : null,
      vision_only_dist: hasImage ? distRaw : null,
      eco_plausibility: eco,
      novelty_margin: typeof o.novelty_margin === "number" ? o.novelty_margin : 0,
      priority_score: typeof o.priority_score === "number" ? o.priority_score : 0,
      cluster_id: o.cluster_id || null,
      nearest_known_label: o.nearest_known_label || null,
      field_brief: brief,
      audio_url: o.audio_url || null,
      image_url: o.image_url || null,
      xai_image_url: null,
      original_sample_rate: o.original_sample_rate || null,
      audio_encoder_id: hasAudio ? "BirdNET v2.4 (ONNX)" : null,
      audio_encoder_status: hasAudio ? "pretrained" : null,
      vision_encoder_id: hasImage ? "SSD MobileNet + MobileNetV2" : null,
      vision_encoder_status: hasImage ? "pretrained" : null,
      taxonomic_status: o.nearest_known_label ? "provisional" : "disabled",
      xyz: [Number((Math.cos(angle) * radius).toFixed(4)), Number(y.toFixed(4)), Number((Math.sin(angle) * radius).toFixed(4))],
    };
  });

  const tauKnown = 0.09;
  const tauUnknown = 0.2;
  const { clusters, fragment_links } = buildCaseClustersAndLinks(observations, tauUnknown, 2);
  const baseSnr = avgFinite(baselineObs.map((o) => o.snr_db)) ?? 20;
  const baseDist = avgFinite(baselineObs.map((o) => o.min_cosine_distance)) ?? 0.08;
  const baseEco = avgFinite(baselineObs.map((o) => o.eco_plausibility)) ?? 0.7;
  const curSnr = avgFinite(observations.map((o) => o.snr_db)) ?? baseSnr;
  const curDist = avgFinite(observations.map((o) => o.min_cosine_distance)) ?? baseDist;
  const curEco = avgFinite(observations.map((o) => o.eco_plausibility)) ?? baseEco;
  const curMissing = observations.filter((o) => !o.has_audio || !o.has_image).length / Math.max(1, observations.length);
  const mkBar = (dimension, val, tol) => {
    const ratio = val / tol;
    return { dimension, ratio_to_tolerance: ratio, display_height: Math.min(2.2, Math.max(0.1, ratio)), shifted: ratio > 1.0 };
  };
  const shiftBars = [
    mkBar("snr_db_shift", Math.abs(curSnr - baseSnr), 6.0),
    mkBar("distance_shift", Math.abs(curDist - baseDist), 0.12),
    mkBar("eco_plaus_shift", Math.abs(curEco - baseEco), 0.2),
    mkBar("missing_modality_rate", curMissing, 0.25),
  ];
  const runKey = `import:${entry.id}`;
  const statusCounts = { KNOWN: 0, AMBIGUOUS: 0, UNKNOWN_CANDIDATE: 0, NOISE: 0, SKIPPED: 0 };
  observations.forEach((o) => { if (statusCounts[o.status] !== undefined) statusCounts[o.status]++; });

  return {
    runKey,
    displayLabel: `Import #${entry.id} · ${entry.title} [${observations.length} obs]`,
    run: {
      run_id: runKey,
      dataset_id: `import-${entry.id}`,
      source: "uploaded_import",
      random_seed: 101 + entry.id,
      observations,
      fragment_links,
      naturalist: {
        clusters,
        n_candidate_clusters: clusters.length,
        taxonomic_enabled: true,
        priority_formula: "0.30*cluster_size + 0.20*modality_spread + 0.30*novelty_distance + 0.20*quality_score",
      },
      calibrated: {
        calibration_source: "local_import",
        est_unknowns: statusCounts.UNKNOWN_CANDIDATE,
        fallbacks_used: [],
        tau_known: tauKnown,
        tau_unknown: tauUnknown,
        noise_snr_db: 10.0,
        blur_threshold: 100.0,
        min_cluster_size: 2,
        parameters: {
          tau_known: { value: tauKnown, method: "import_threshold", n: observations.length, fallback_used: false },
          tau_unknown: { value: tauUnknown, method: "import_threshold", n: observations.length, fallback_used: false },
          noise_snr_db: { value: 10.0, method: "import_default", n: observations.length, fallback_used: false },
          blur_threshold: { value: 100.0, method: "import_default", n: observations.length, fallback_used: false },
          min_cluster_size: { value: 2, method: "import_default", n: observations.length, fallback_used: false },
        },
      },
      shift: { shifted_dimensions: shiftBars.filter((b) => b.shifted).map((b) => b.dimension) },
      shift_bars: shiftBars,
      report_md: payload.summary || `Saved import #${entry.id}: ${entry.title}`,
      meta: {
        manifest_path: `canopy.sqlite3 (runs/${entry.id})`,
        policy: baselineRun?.meta?.policy || { max_background_points: 400 },
        encoders: {
          audio: { encoder_id: "BirdNET v2.4 (ONNX)", status: "pretrained" },
          vision: { encoder_id: "SSD MobileNet + MobileNetV2", status: "pretrained" },
        },
        gate_report: {
          checks: [{ name: "saved_import", passed: true, details: payload.summary || `Loaded saved import #${entry.id}.`, counts: statusCounts }],
        },
      },
    },
  };
}

async function hydrateSavedDatasets(DATA) {
  const baselineRun = DATA.runs.v0_baseline || DATA.runs[DATA.run_order[0]];
  const labels = {};
  let activeRunKey = null;
  const newKeys = [];
  let catalog = [];
  try {
    const catRes = await fetch("./data/wildlife_catalog.json", { cache: "no-store" });
    if (catRes.ok) catalog = await catRes.json();
  } catch { /* optional catalog */ }
  try {
    const runsRes = await canopyFetch("/api/runs", { cache: "no-store" });
    if (runsRes.ok) {
      const runsData = await runsRes.json();
      for (const entry of (runsData.runs || []).slice(0, 10)) {
        const detailRes = await canopyFetch(`/api/runs/${entry.id}`, { cache: "no-store" });
        if (!detailRes.ok) continue;
        const payload = await detailRes.json();
        const built = buildSavedFieldRun(payload, entry, baselineRun);
        DATA.runs[built.runKey] = built.run;
        newKeys.push(built.runKey);
        labels[built.runKey] = built.displayLabel;
      }
    }
  } catch { /* static preview fallback */ }
  try {
    const res = await canopyFetch("/api/adaption/saved/list?include_cases=1", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      for (const ds of data.datasets || []) {
        const built = buildSavedDatasetRun(ds, baselineRun, catalog);
        DATA.runs[built.runKey] = built.run;
        newKeys.push(built.runKey);
        labels[built.runKey] = built.displayLabel;
        if (ds.active && !activeRunKey) activeRunKey = built.runKey;
      }
    }
  } catch { /* static preview fallback */ }
  DATA.run_order = [...newKeys, ...DATA.run_order];
  return { activeRunKey, labels };
}

function showFatalError(msg) {
  const el = document.getElementById("fatal-error");
  if (el) {
    el.textContent = `CANOPY-X Error: ${msg}`;
    el.classList.remove("hidden");
  }
  throw new Error(msg);
}

function requireFiniteNumber(val, label) {
  if (typeof val !== "number" || !Number.isFinite(val)) {
    showFatalError(`Missing or non-numeric bundle field: ${label}`);
  }
  return val;
}

// Deterministic seeded PRNG (mulberry32) — zero Math.random() calls
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function applyThemeTokens(t) {
  const r = document.documentElement.style;
  for (const [k, v] of Object.entries(t)) {
    if (typeof v === "string") {
      r.setProperty(`--${k.replace(/_/g, "-")}`, v);
    }
  }
}

function escapeHtml(str) {
  return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function formatInlineMd(text) {
  return escapeHtml(text)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

function renderMarkdownLite(md) {
  const lines = String(md || "").split(/\r?\n/);
  const out = [];
  let inList = false;
  let inTable = false;
  const close = () => {
    if (inList) { out.push("</ul>"); inList = false; }
    if (inTable) { out.push("</tbody></table>"); inTable = false; }
  };
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line === "<details>" || line === "</details>") { close(); continue; }
    if (line.startsWith("<details><summary>")) {
      close();
      out.push(`<h3>${escapeHtml(line.replace(/<\/?[^>]+>/g, ""))}</h3>`);
      continue;
    }
    if (line.startsWith("|")) {
      if (inList) { out.push("</ul>"); inList = false; }
      const cells = line.split("|").slice(1, -1).map((c) => c.trim());
      if (cells.every((c) => /^[-:]+$/.test(c))) continue;
      if (!inTable) {
        out.push("<table><thead><tr>" + cells.map((c) => `<th>${formatInlineMd(c)}</th>`).join("") + "</tr></thead><tbody>");
        inTable = true;
      } else {
        out.push("<tr>" + cells.map((c) => `<td>${formatInlineMd(c)}</td>`).join("") + "</tr>");
      }
      continue;
    }
    if (inTable) { out.push("</tbody></table>"); inTable = false; }
    if (line.startsWith("### ")) { close(); out.push(`<h3>${formatInlineMd(line.slice(4))}</h3>`); }
    else if (line.startsWith("## ")) { close(); out.push(`<h2>${formatInlineMd(line.slice(3))}</h2>`); }
    else if (line.startsWith("# ")) { close(); out.push(`<h1>${formatInlineMd(line.slice(2))}</h1>`); }
    else if (line.startsWith("> ")) { close(); out.push(`<blockquote>${formatInlineMd(line.slice(2))}</blockquote>`); }
    else if (line.startsWith("- ")) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li>${formatInlineMd(line.slice(2))}</li>`);
    } else {
      close();
      out.push(`<p>${formatInlineMd(line)}</p>`);
    }
  }
  close();
  return out.join("");
}

// ---------------------------------------------------------------------------
// Live Spectrogram Renderer (Web Audio API FFT -> <canvas>)
// ---------------------------------------------------------------------------
let sharedAudioCtx = null;

async function drawLiveSpectrogram(canvas, audioUrl, peakFreqHz, tokens) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = tokens.bg_canvas;
  ctx.fillRect(0, 0, w, h);

  if (!audioUrl) return;
  try {
    const resp = await fetch(audioUrl);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const arr = await resp.arrayBuffer();
    if (!sharedAudioCtx) {
      sharedAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    const decoded = await sharedAudioCtx.decodeAudioData(arr.slice(0));
    const samples = decoded.getChannelData(0);
    const sr = decoded.sampleRate;

    // Simple compact DFT magnitude spectrogram across 64 time slices x 48 log-freq bins
    const cols = 64;
    const rows = 48;
    const winLen = Math.min(256, Math.max(64, Math.floor(samples.length / cols)));
    const fMin = 80;
    const fMax = Math.min(9500, sr * 0.48);

    const grid = new Float32Array(cols * rows);
    let maxV = 1e-6;
    for (let c = 0; c < cols; c++) {
      const start = Math.floor((c / cols) * Math.max(0, samples.length - winLen));
      for (let r = 0; r < rows; r++) {
        const frac = r / (rows - 1);
        const freq = fMin * Math.pow(fMax / fMin, frac);
        const omega = (2 * Math.PI * freq) / sr;
        let re = 0;
        let im = 0;
        // Strided Goertzel-style evaluation for fast smooth rendering
        for (let n = 0; n < winLen; n += 2) {
          const s = samples[start + n] * (0.5 - 0.5 * Math.cos((2 * Math.PI * n) / winLen));
          re += s * Math.cos(omega * n);
          im -= s * Math.sin(omega * n);
        }
        const mag = Math.log1p(Math.sqrt(re * re + im * im) * 4);
        grid[c * rows + r] = mag;
        if (mag > maxV) maxV = mag;
      }
    }

    // Parse accent ramp (canvas -> moss -> amber -> terracotta)
    const hexToRgb = (hex) => {
      const v = parseInt(hex.slice(1), 16);
      return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
    };
    const c0 = hexToRgb(tokens.bg_canvas);
    const c1 = hexToRgb(tokens.accent_moss);
    const c2 = hexToRgb(tokens.accent_amber);
    const c3 = hexToRgb(tokens.accent_terracotta);
    const ramp = (t) => {
      if (t < 0.4) {
        const k = t / 0.4;
        return [c0[0] + (c1[0] - c0[0]) * k, c0[1] + (c1[1] - c0[1]) * k, c0[2] + (c1[2] - c0[2]) * k];
      } else if (t < 0.78) {
        const k = (t - 0.4) / 0.38;
        return [c1[0] + (c2[0] - c1[0]) * k, c1[1] + (c2[1] - c1[1]) * k, c1[2] + (c2[2] - c1[2]) * k];
      }
      const k = (t - 0.78) / 0.22;
      return [c2[0] + (c3[0] - c2[0]) * k, c2[1] + (c3[1] - c2[1]) * k, c2[2] + (c3[2] - c2[2]) * k];
    };

    const cw = w / cols;
    const rh = h / rows;
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r++) {
        const t = Math.min(1, grid[c * rows + r] / maxV);
        const [rr, gg, bb] = ramp(t);
        ctx.fillStyle = `rgb(${rr | 0},${gg | 0},${bb | 0})`;
        ctx.fillRect(c * cw, h - (r + 1) * rh, cw + 0.6, rh + 0.6);
      }
    }

    // Peak frequency horizontal dashed marker
    if (typeof peakFreqHz === "number" && Number.isFinite(peakFreqHz) && peakFreqHz >= fMin) {
      const clamped = Math.min(fMax, Math.max(fMin, peakFreqHz));
      const frac = Math.log(clamped / fMin) / Math.log(fMax / fMin);
      const py = h - frac * h;
      ctx.save();
      ctx.strokeStyle = tokens.text_primary;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(w, py);
      ctx.stroke();
      ctx.fillStyle = tokens.text_primary;
      ctx.font = "10px 'IBM Plex Mono', monospace";
      ctx.fillText(`peak ${Math.round(peakFreqHz)} Hz`, 6, Math.max(12, py - 4));
      ctx.restore();
    }
  } catch (err) {
    ctx.fillStyle = tokens.text_muted;
    ctx.font = "10px 'IBM Plex Mono', monospace";
    ctx.fillText(`Spectrogram unavailable: ${err.message}`, 8, h / 2);
  }
}

// ---------------------------------------------------------------------------
// Main Application Boot
// ---------------------------------------------------------------------------
async function boot() {
  const DATA = await loadBundle();
  const { activeRunKey, labels: savedRunLabels } = await hydrateSavedDatasets(DATA);
  const TOKENS = DATA.tokens;
  applyThemeTokens(TOKENS);

  const PROMOTED_KEY = "canopyx_promoted_species_v1";
  const loadPromoted = () => {
    try { return JSON.parse(localStorage.getItem(PROMOTED_KEY) || "{}"); }
    catch { return {}; }
  };
  const savePromoted = (obj) => {
    try { localStorage.setItem(PROMOTED_KEY, JSON.stringify(obj)); }
    catch { /* ignore quota */ }
  };

  const state = {
    runId: activeRunKey || (DATA.run_order.includes("v0_baseline") ? "v0_baseline" : DATA.run_order[0]),
    mode: "galaxy", // "galaxy" | "niche" | "shift" | "quality"
    inspectorTab: "clusters",
    selectedObs: null,
    showSaliency: false,
    stressMuteAudio: false,
    stressHideImage: false,
    sliders: { tau_known: 0, tau_unknown: 0, noise_snr_db: 0, blur_threshold: 0, min_cluster_size: 3 },
    layers: { links: true, shells: true, halos: true, labels: true, orbit: false },
    camTargetGoal: null,
    camPosGoal: null,
    promoted: loadPromoted(),
  };

  // Three.js Setup
  const viewport = document.getElementById("viewport");
  const labelsLayer = document.getElementById("labels-layer");
  const tooltipEl = document.getElementById("hover-tooltip");

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setClearColor(0x000000, 0);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  viewport.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = null;
  scene.fog = new THREE.FogExp2("#151136", 0.0115);

  const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 220);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.maxDistance = 72;
  controls.minDistance = 3.5;

  scene.add(new THREE.HemisphereLight("#B5B8FF", "#161136", 1.1));
  const keyLight = new THREE.DirectionalLight("#FFFFFF", 2.1);
  keyLight.position.set(16, 24, 14);
  scene.add(keyLight);
  const rimLight = new THREE.DirectionalLight("#F78AE0", 1.35);
  rimLight.position.set(-18, 10, -16);
  scene.add(rimLight);
  const warmFill = new THREE.PointLight("#8C7BFF", 80, 58, 2);
  warmFill.position.set(0, 8, 4);
  scene.add(warmFill);

  const envGroup = new THREE.Group();
  scene.add(envGroup);
  const gridHelper = new THREE.GridHelper(34, 34, "#4C4096", "#2A225C");
  gridHelper.position.y = -11.2;
  gridHelper.material.opacity = 0.14;
  gridHelper.material.transparent = true;
  envGroup.add(gridHelper);

  // Flowing silky indigo-violet background ribbon waves (matching reference video)
  for (let w = 0; w < 9; w++) {
    const pts = [];
    const yBase = -6.5 + (w - 4) * 0.72;
    const zBase = -10.5 - w * 0.55;
    for (let s = 0; s <= 48; s++) {
      const x = -28 + (56 * s) / 48;
      const y = yBase + Math.sin(x * 0.16 + w * 0.48) * 1.9 + Math.cos(x * 0.09 - w * 0.25) * 0.9;
      const z = zBase + Math.sin(x * 0.11 + w * 0.3) * 2.4;
      pts.push(new THREE.Vector3(x, y, z));
    }
    const curveGeo = new THREE.BufferGeometry().setFromPoints(pts);
    const waveCol = w % 2 === 0 ? "#5F55B8" : "#9E64C7";
    envGroup.add(new THREE.Line(curveGeo, new THREE.LineBasicMaterial({ color: waveCol, transparent: true, opacity: 0.18, depthWrite: false })));
  }

  [4, 8, 12, 16].forEach((r, idx) => {
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(r - 0.03, r + 0.03, 96),
      new THREE.MeshBasicMaterial({
        color: idx === 1 ? TOKENS.accent_moss : TOKENS.border_subtle,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: idx === 1 ? 0.35 : 0.18,
      })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = -11.15;
    envGroup.add(ring);
  });

  // Seeded drifting canopy spores
  const sporeRng = mulberry32(requireFiniteNumber(DATA.runs[state.runId].random_seed, "run.random_seed"));
  const sporeCount = 220;
  const sporePos = new Float32Array(sporeCount * 3);
  for (let i = 0; i < sporeCount; i++) {
    sporePos[i * 3] = (sporeRng() - 0.5) * 46;
    sporePos[i * 3 + 1] = (sporeRng() - 0.5) * 28;
    sporePos[i * 3 + 2] = (sporeRng() - 0.5) * 46;
  }
  const sporeGeo = new THREE.BufferGeometry();
  sporeGeo.setAttribute("position", new THREE.BufferAttribute(sporePos, 3));
  const spores = new THREE.Points(
    sporeGeo,
    new THREE.PointsMaterial({ color: TOKENS.accent_lichen, size: 0.13, transparent: true, opacity: 0.36, depthWrite: false })
  );
  scene.add(spores);

  const stageGroup = new THREE.Group();
  scene.add(stageGroup);

  const clickableObjects = [];
  const floatingAnchors = [];
  const pulsingMeshes = [];
  const orbitalClusters = [];
  let obsMeshes = []; // tracked for zero-rebuild real-time re-triage on slider drag!
  let galaxyShells = null;
  let qualityPlanes = null;
  let nichePlanes = null;

  function clearStage() {
    const disposedGeo = new Set();
    while (stageGroup.children.length > 0) {
      const child = stageGroup.children.pop();
      child.traverse((obj) => {
        if (obj.geometry && !disposedGeo.has(obj.geometry)) {
          obj.geometry.dispose();
          disposedGeo.add(obj.geometry);
        }
        if (obj.material) {
          if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
          else obj.material.dispose();
        }
      });
    }
    clickableObjects.length = 0;
    floatingAnchors.length = 0;
    pulsingMeshes.length = 0;
    orbitalClusters.length = 0;
    obsMeshes = [];
    galaxyShells = null;
    qualityPlanes = null;
    nichePlanes = null;
    labelsLayer.innerHTML = "";
  }

  function addFloatingLabel(text, vec3, cssClass = "") {
    const el = document.createElement("div");
    el.className = `floating-label ${cssClass}`;
    el.textContent = text;
    labelsLayer.appendChild(el);
    floatingAnchors.push({ element: el, pos: vec3.clone() });
  }

  const currentRun = () => DATA.runs[state.runId];

  function classifyLive(obs, overrideMuteAudio = false, overrideHideImage = false) {
    if (obs.status === "SKIPPED") return { status: "SKIPPED", dist: null, mode: "none" };
    const useA = obs.has_audio && !overrideMuteAudio;
    const useV = obs.has_image && !overrideHideImage;
    if (!useA && !useV) return { status: "SKIPPED", dist: null, mode: "none" };

    let dist = obs.fused_dist;
    let mode = "Full Multimodal";
    if (useA && !useV) { dist = obs.audio_only_dist; mode = "Audio-Only"; }
    else if (!useA && useV) { dist = obs.vision_only_dist; mode = "Visual-Only"; }

    if (typeof dist !== "number" || !Number.isFinite(dist)) {
      return { status: "SKIPPED", dist: null, mode };
    }
    if (useA && typeof obs.snr_db === "number" && obs.snr_db < state.sliders.noise_snr_db) {
      return { status: "NOISE", dist, mode };
    }
    const tk = state.sliders.tau_known;
    const tu = Math.max(tk, state.sliders.tau_unknown);
    if (dist <= tk) return { status: "KNOWN", dist, mode };
    if (dist <= tu) return { status: "AMBIGUOUS", dist, mode };
    return { status: "UNKNOWN_CANDIDATE", dist, mode };
  }

  function addClusterPillLabel(cid, name, count, color, vec3) {
    const el = document.createElement("button");
    el.setAttribute("aria-label", "Inspect " + name);
    el.addEventListener("click", () => focusCluster(cid));
    el.className = "floating-label cluster-pill-label";
    el.style.setProperty("--cage", color);
    el.innerHTML = `<span class="cp-name">${escapeHtml(name)}</span><span class="cp-count">${count}</span>`;
    labelsLayer.appendChild(el);
    floatingAnchors.push({ element: el, pos: vec3.clone() });
  }

  function clusterColorMap(run) {
    // Orchid pink-magenta / violet / periwinkle palette matching reference Signal galaxy
    const jewel = ["#F78AE0", "#E387F2", "#B58CFF", "#7CD4FF", "#FFA2CF"];
    const map = {};
    (run.naturalist?.clusters || []).forEach((c, i) => {
      map[c.cluster_id] = jewel[i % jewel.length];
    });
    map["UNCLUSTERED_CANDIDATE"] = "#F78AE0";
    return map;
  }

  function statusColor(ls, obs, cmap) {
    if (ls === "KNOWN") return "#63F2DF";
    if (ls === "AMBIGUOUS") return "#F6D265";
    if (ls === "NOISE") return "#7F98FF";
    return cmap[obs.cluster_id || "UNCLUSTERED_CANDIDATE"] || "#F78AE0";
  }

  function getCameraDefaults(mode) {
    if (mode === "shift") return { pos: new THREE.Vector3(0.5, 11.0, 26.5), target: new THREE.Vector3(0, 1.4, 0) };
    if (mode === "quality") return { pos: new THREE.Vector3(21.5, 13.0, 23.0), target: new THREE.Vector3(0, 0, 0) };
    if (mode === "niche") return { pos: new THREE.Vector3(22.0, 12.0, 22.0), target: new THREE.Vector3(0, 0, 0) };
    return { pos: new THREE.Vector3(20.5, 13.5, 25.5), target: new THREE.Vector3(0, 0, 0) };
  }

  function flyTo(pos, target) {
    state.camPosGoal = pos.clone();
    state.camTargetGoal = target.clone();
  }

  // Real-time re-coloring of every tracked 3D node when sliders drag!
  function recolorAllLiveMeshes() {
    const run = currentRun();
    const cmap = clusterColorMap(run);
    for (const mesh of obsMeshes) {
      const obs = mesh.userData.obs;
      const { status } = classifyLive(obs);
      mesh.userData.liveStatus = status;
      const col = new THREE.Color(statusColor(status, obs, cmap));
      mesh.material.color.copy(col);
      if (mesh.material.emissive) {
        if (status === "UNKNOWN_CANDIDATE") {
          mesh.material.emissive.copy(col);
          mesh.material.emissiveIntensity = 0.55;
        } else if (status === "AMBIGUOUS") {
          mesh.material.emissive.copy(col);
          mesh.material.emissiveIntensity = 0.3;
        } else {
          mesh.material.emissive.setHex(0x000000);
          mesh.material.emissiveIntensity = 0;
        }
      }
      mesh.visible = status !== "SKIPPED";
    }
  }

  // --- View 1: Galaxy ---
  function buildGalaxyView(run) {
    clearStage();
    gridHelper.position.y = -11.2;
    const cmap = clusterColorMap(run);
    const maxBg = requireFiniteNumber(run.meta?.policy?.max_background_points, "meta.policy.max_background_points");
    const pulseRng = mulberry32(requireFiniteNumber(run.random_seed, "random_seed") + 97);

    const obsPosMap = new Map();
    const knownList = [];
    const otherList = [];

    for (const obs of run.observations) {
      if (!obs.xyz) continue;
      const { status } = classifyLive(obs);
      if (status === "KNOWN") knownList.push({ obs, status });
      else if (status !== "SKIPPED") otherList.push({ obs, status });
    }
    const knownShown = knownList.length > maxBg ? knownList.slice(0, maxBg) : knownList;

    const geoKnown = new THREE.SphereGeometry(0.24, 16, 12);
    const geoAmbig = new THREE.OctahedronGeometry(0.34, 0);
    const geoNoise = new THREE.TetrahedronGeometry(0.28, 0);
    const geoCand = new THREE.IcosahedronGeometry(0.42, 1);
    const geoRing = new THREE.RingGeometry(0.48, 0.57, 24);
    const clusterMembers = {};
    run.nodePosMap = obsPosMap;

    const addMesh = ({ obs, status }) => {
      const pos = new THREE.Vector3(obs.xyz[0], obs.xyz[1], obs.xyz[2]);
      obsPosMap.set(obs.obs_id, pos);
      const col = statusColor(status, obs, cmap);
      const geo = status === "KNOWN" ? geoKnown : status === "AMBIGUOUS" ? geoAmbig : status === "NOISE" ? geoNoise : geoCand;
      const mat = new THREE.MeshStandardMaterial({
        color: col,
        emissive: status === "UNKNOWN_CANDIDATE" || status === "AMBIGUOUS" ? col : "#000000",
        emissiveIntensity: status === "UNKNOWN_CANDIDATE" ? 0.55 : status === "AMBIGUOUS" ? 0.3 : 0,
        roughness: 0.3,
        metalness: 0.2,
        transparent: status === "KNOWN" || status === "NOISE",
        opacity: status === "KNOWN" ? 0.8 : status === "NOISE" ? 0.72 : 1.0,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.copy(pos);
      mesh.userData = { kind: "obs", obs, liveStatus: status };
      stageGroup.add(mesh);
      clickableObjects.push(mesh);
      obsMeshes.push(mesh);

      if (obs.cluster_id && obs.cluster_id.startsWith("CANDIDATE_")) {
        if (!clusterMembers[obs.cluster_id]) clusterMembers[obs.cluster_id] = { color: cmap[obs.cluster_id] || TOKENS.status_candidate, points: [] };
        clusterMembers[obs.cluster_id].points.push(pos);
      }
      if (status === "UNKNOWN_CANDIDATE") {
        pulsingMeshes.push({ mesh, baseScale: 1.0, phase: pulseRng() * Math.PI * 2 });
      }
      if (obs.modality_mode === "audio_only" || obs.modality_mode === "vision_only") {
        const ring = new THREE.Mesh(
          geoRing,
          new THREE.MeshBasicMaterial({
            color: obs.modality_mode === "audio_only" ? TOKENS.accent_sky : TOKENS.accent_lichen,
            side: THREE.DoubleSide, transparent: true, opacity: 0.75,
          })
        );
        ring.rotation.x = Math.PI / 2;
        mesh.add(ring);
      }
    };

    knownShown.forEach(addMesh);
    otherList.forEach(addMesh);

    // Threshold spheres
    const shellGroup = new THREE.Group();
    shellGroup.visible = state.layers.shells;
    const finiteDists = run.observations.map((o) => o.min_cosine_distance).filter((v) => typeof v === "number" && Number.isFinite(v));
    const maxD = finiteDists.length > 0 ? Math.max(...finiteDists) : 1.0;
    const dToRadius = (d) => Math.max(1.2, Math.min(12.5, (d / Math.max(maxD, 1e-6)) * 9.8));

    const tkShell = new THREE.Mesh(
      new THREE.SphereGeometry(1, 32, 20),
      new THREE.MeshBasicMaterial({ color: "#9C8CFF", wireframe: true, transparent: true, opacity: 0.24, depthWrite: false })
    );
    tkShell.scale.setScalar(dToRadius(state.sliders.tau_known));

    const tuShell = new THREE.Mesh(
      new THREE.SphereGeometry(1, 32, 20),
      new THREE.MeshBasicMaterial({ color: "#D682F5", wireframe: true, transparent: true, opacity: 0.14, depthWrite: false })
    );
    tuShell.scale.setScalar(dToRadius(Math.max(state.sliders.tau_known, state.sliders.tau_unknown)));
    shellGroup.add(tkShell, tuShell);
    // Soft glowing periwinkle core orb inside center hub
    const coreGlow = new THREE.Mesh(
      new THREE.SphereGeometry(Math.max(0.8, dToRadius(state.sliders.tau_known) * 0.55), 24, 18),
      new THREE.MeshBasicMaterial({ color: "#8C7BFF", transparent: true, opacity: 0.20, depthWrite: false })
    );
    shellGroup.add(coreGlow);
    stageGroup.add(shellGroup);
    galaxyShells = { group: shellGroup, tkShell, tuShell, dToRadius };

    // Dreamy translucent glass-bubble cluster halos (matching reference video)
    const haloGroup = new THREE.Group();
    haloGroup.visible = state.layers.halos;
    run.clusterCenters3D = {};
    Object.entries(clusterMembers).forEach(([cid, info], idx) => {
      const center = new THREE.Vector3();
      info.points.forEach((p) => center.add(p));
      center.divideScalar(info.points.length);
      let maxR = 1.1;
      info.points.forEach((p) => { maxR = Math.max(maxR, p.distanceTo(center)); });
      const radius = Math.max(2.1, maxR + 1.05);
      run.clusterCenters3D[cid] = { center, radius };

      const clusterObj = new THREE.Group();
      clusterObj.position.copy(center);

      // Soft translucent glassy pink-violet bubble dome
      const aura = new THREE.Mesh(
        new THREE.SphereGeometry(radius, 36, 26),
        new THREE.MeshPhysicalMaterial({
          color: info.color,
          emissive: info.color,
          emissiveIntensity: 0.16,
          roughness: 0.18,
          metalness: 0.05,
          transparent: true,
          opacity: 0.13,
          depthWrite: false,
          side: THREE.DoubleSide,
        })
      );
      clusterObj.add(aura);

      // Ultra-fine subtle inner mesh shell (delicate glass reflection feel)
      const cage = new THREE.Mesh(
        new THREE.IcosahedronGeometry(radius * 0.99, 2),
        new THREE.MeshBasicMaterial({
          color: "#F3C8FF",
          wireframe: true,
          transparent: true,
          opacity: 0.10,
          depthWrite: false,
        })
      );
      clusterObj.add(cage);

      // Crisp silky glowing equator rim ring
      const ring1 = new THREE.Mesh(
        new THREE.TorusGeometry(radius * 1.02, 0.022, 8, 96),
        new THREE.MeshBasicMaterial({
          color: info.color,
          transparent: true,
          opacity: 0.52,
          depthWrite: false,
        })
      );
      ring1.rotation.x = Math.PI * 0.44;
      ring1.rotation.y = idx * 0.4 - 0.15;
      clusterObj.add(ring1);

      // Delicate outer drift halo ring
      const ring2 = new THREE.Mesh(
        new THREE.TorusGeometry(radius * 1.24, 0.012, 6, 96),
        new THREE.MeshBasicMaterial({
          color: "#C2B8FF",
          transparent: true,
          opacity: 0.24,
          depthWrite: false,
        })
      );
      ring2.rotation.x = Math.PI * 0.58;
      ring2.rotation.y = -idx * 0.25 + 0.3;
      clusterObj.add(ring2);

      // Silky intra-cluster filament web connecting member nodes
      const webPos = [];
      for (let i = 0; i < info.points.length; i++) {
        for (let j = i + 1; j < info.points.length; j++) {
          if (info.points[i].distanceTo(info.points[j]) <= radius * 1.38 || info.points.length <= 10) {
            const p1 = info.points[i].clone().sub(center);
            const p2 = info.points[j].clone().sub(center);
            webPos.push(p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
          }
        }
      }
      if (webPos.length > 0) {
        const webGeo = new THREE.BufferGeometry();
        webGeo.setAttribute("position", new THREE.Float32BufferAttribute(webPos, 3));
        clusterObj.add(new THREE.LineSegments(
          webGeo,
          new THREE.LineBasicMaterial({ color: "#E6C7FF", transparent: true, opacity: 0.34, depthWrite: false })
        ));
      }

      haloGroup.add(clusterObj);
      aura.userData.cid = cid;
      orbitalClusters.push({
        cage,
        ring1,
        ring2,
        aura,
        speed: 0.11 + idx * 0.03,
        phase: idx * 1.9,
      });

      if (state.layers.labels) {
        const displayName = cid.replace(/^CANDIDATE_(\d+)$/, (_, n) => `UNKNOWN-${String(Number(n) + 1).padStart(3, "0")}`);
        addClusterPillLabel(cid, displayName, info.points.length, info.color, center.clone().add(new THREE.Vector3(0, radius + 0.65, 0)));
      }
    });
    stageGroup.add(haloGroup);

    // Fragment links (silky lavender-silver & soft orchid lines)
    const links = run.fragment_links?.links || [];
    if (state.layers.links && links.length > 0) {
      const posArr = [];
      const colArr = [];
      const cSame = new THREE.Color("#C7B8FF");
      const cCross = new THREE.Color("#F7A6E8");
      for (const lk of links) {
        const p1 = obsPosMap.get(lk.source_obs_id);
        const p2 = obsPosMap.get(lk.target_obs_id);
        if (!p1 || !p2) continue;
        posArr.push(p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
        const c = lk.same_habitat ? cSame : cCross;
        colArr.push(c.r, c.g, c.b, c.r, c.g, c.b);
      }
      if (posArr.length > 0) {
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.Float32BufferAttribute(posArr, 3));
        geo.setAttribute("color", new THREE.Float32BufferAttribute(colArr, 3));
        stageGroup.add(new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.34, depthWrite: false })));
      }
    }
  }

  // --- View 2: Niche 3D (Hour × Peak Frequency × Cosine Distance) ---
  function buildNicheView(run) {
    clearStage();
    gridHelper.position.y = -7.2;
    const cmap = clusterColorMap(run);

    const valid = run.observations.filter((o) => o.hour !== null && o.peak_freq_hz !== null && o.min_cosine_distance !== null);
    const maxF = Math.max(2000, ...valid.map((o) => o.peak_freq_hz));
    const maxD = Math.max(0.15, ...valid.map((o) => o.min_cosine_distance)) * 1.1;

    const mapX = (h) => (h / 24.0 - 0.5) * 20;
    const mapY = (d) => (d / maxD - 0.5) * 12;
    const mapZ = (f) => ((Math.log10(Math.max(100, f)) - Math.log10(100)) / (Math.log10(maxF) - Math.log10(100)) - 0.5) * 16;

    stageGroup.add(
      new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(20, 12, 16)),
        new THREE.LineBasicMaterial({ color: TOKENS.border_strong, transparent: true, opacity: 0.45 })
      )
    );

    const geo = new THREE.SphereGeometry(0.3, 14, 10);
    valid.forEach((obs) => {
      const { status } = classifyLive(obs);
      const col = statusColor(status, obs, cmap);
      const mesh = new THREE.Mesh(
        geo,
        new THREE.MeshStandardMaterial({
          color: col,
          emissive: status === "UNKNOWN_CANDIDATE" ? col : "#000000",
          emissiveIntensity: status === "UNKNOWN_CANDIDATE" ? 0.5 : 0,
          roughness: 0.3,
        })
      );
      mesh.position.set(mapX(obs.hour), mapY(obs.min_cosine_distance), mapZ(obs.peak_freq_hz));
      mesh.userData = { kind: "obs", obs, liveStatus: status };
      stageGroup.add(mesh);
      clickableObjects.push(mesh);
      obsMeshes.push(mesh);
    });

    const pGroup = new THREE.Group();
    pGroup.visible = state.layers.shells;
    const mk = (color) =>
      new THREE.Mesh(
        new THREE.PlaneGeometry(20, 16),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.14, side: THREE.DoubleSide, depthWrite: false })
      );
    const tkP = mk(TOKENS.accent_canopy);
    tkP.rotation.x = -Math.PI / 2;
    tkP.position.y = mapY(state.sliders.tau_known);
    const tuP = mk(TOKENS.accent_terracotta);
    tuP.rotation.x = -Math.PI / 2;
    tuP.position.y = mapY(Math.max(state.sliders.tau_known, state.sliders.tau_unknown));
    pGroup.add(tkP, tuP);
    stageGroup.add(pGroup);
    nichePlanes = { group: pGroup, tkP, tuP, mapY };

    if (state.layers.labels) {
      addFloatingLabel("X: Hour (0–24h) →", new THREE.Vector3(10.5, -6.2, 8.2));
      addFloatingLabel("Y: Cosine Distance ↑", new THREE.Vector3(-10.2, 6.4, 8.2));
      addFloatingLabel("Z: log(Peak Freq Hz) →", new THREE.Vector3(-10.2, -6.2, 8.8));
    }
  }

  // --- View 3: Shift 3D ---
  function buildShiftView(run) {
    clearStage();
    gridHelper.position.y = -0.05;
    const bars = run.shift_bars || [];
    const tolY = 2.6;

    if (state.layers.shells) {
      const plane = new THREE.Mesh(
        new THREE.PlaneGeometry(24, 9),
        new THREE.MeshPhysicalMaterial({ color: TOKENS.accent_amber, transparent: true, opacity: 0.15, side: THREE.DoubleSide, depthWrite: false })
      );
      plane.rotation.x = -Math.PI / 2;
      plane.position.y = tolY;
      stageGroup.add(plane);
      const border = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(24, 0.04, 9)),
        new THREE.LineBasicMaterial({ color: TOKENS.accent_amber, transparent: true, opacity: 0.65 })
      );
      border.position.y = tolY;
      stageGroup.add(border);
      if (state.layers.labels) addFloatingLabel("1.0× Policy Tolerance Plane", new THREE.Vector3(-8.5, tolY + 0.5, -4.1));
    }

    const spacing = 2.35;
    const startX = -((bars.length - 1) * spacing) / 2;
    bars.forEach((b, i) => {
      const x = startX + i * spacing;
      const h = Math.max(0.22, b.display_height * tolY);
      const col = b.shifted ? TOKENS.status_fail : TOKENS.status_pass;
      const ped = new THREE.Mesh(new THREE.BoxGeometry(1.45, 0.14, 1.45), new THREE.MeshStandardMaterial({ color: TOKENS.bg_elevated, roughness: 0.7 }));
      ped.position.set(x, 0.07, 0);
      stageGroup.add(ped);
      const bar = new THREE.Mesh(
        new THREE.BoxGeometry(1.12, h, 1.12),
        new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: b.shifted ? 0.5 : 0.14, roughness: 0.28 })
      );
      bar.position.set(x, 0.14 + h / 2, 0);
      bar.userData = { kind: "shift", bar: b };
      stageGroup.add(bar);
      clickableObjects.push(bar);
      if (state.layers.labels) {
        addFloatingLabel(`${b.dimension.replace("missing_modality_rate", "missing_mod")}: ${b.ratio_to_tolerance.toFixed(2)}×`, new THREE.Vector3(x, h + (i % 2 === 0 ? 0.65 : 1.55), 0), b.shifted ? "shifted" : "ok");
      }
    });
  }

  // --- View 4: Quality ---
  function buildQualityView(run) {
    clearStage();
    gridHelper.position.y = -7.2;
    const valid = run.observations.filter((o) => o.min_cosine_distance !== null && o.status !== "SKIPPED");
    const snrs = valid.map((o) => o.snr_db).filter((v) => v !== null);
    const blurs = valid.map((o) => o.blur_score).filter((v) => v !== null).map((b) => Math.log1p(Math.max(0, b)));
    const dists = valid.map((o) => o.min_cosine_distance);
    const snrMin = Math.min(-2, ...(snrs.length ? snrs : [0]));
    const snrMax = Math.max(36, ...(snrs.length ? snrs : [30]));
    const blurMin = Math.min(0, ...(blurs.length ? blurs : [0]));
    const blurMax = Math.max(10, ...(blurs.length ? blurs : [9]));
    const dMax = Math.max(0.18, ...dists) * 1.1;

    const mapX = (s) => ((s - snrMin) / Math.max(1e-6, snrMax - snrMin) - 0.5) * 18;
    const mapY = (d) => (d / dMax - 0.5) * 12;
    const mapZ = (bl) => ((bl - blurMin) / Math.max(1e-6, blurMax - blurMin) - 0.5) * 16;

    stageGroup.add(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(18, 12, 16)), new THREE.LineBasicMaterial({ color: TOKENS.border_strong, transparent: true, opacity: 0.45 })));
    const geo = new THREE.SphereGeometry(0.28, 14, 10);
    const cmap = clusterColorMap(run);

    valid.forEach((obs) => {
      const { status } = classifyLive(obs);
      const col = statusColor(status, obs, cmap);
      const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: col, emissive: status === "UNKNOWN_CANDIDATE" ? col : "#000000", emissiveIntensity: status === "UNKNOWN_CANDIDATE" ? 0.45 : 0, roughness: 0.35 }));
      mesh.position.set(obs.snr_db !== null ? mapX(obs.snr_db) : -9.6, mapY(obs.min_cosine_distance), obs.blur_score !== null ? mapZ(Math.log1p(Math.max(0, obs.blur_score))) : -8.6);
      mesh.userData = { kind: "obs", obs, liveStatus: status };
      stageGroup.add(mesh);
      clickableObjects.push(mesh);
      obsMeshes.push(mesh);
    });

    const pGroup = new THREE.Group();
    pGroup.visible = state.layers.shells;
    const mk = (w, h, c) => new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0.14, side: THREE.DoubleSide, depthWrite: false }));
    const snrPlane = mk(16, 12, TOKENS.accent_sky); snrPlane.rotation.y = Math.PI / 2; snrPlane.position.x = mapX(state.sliders.noise_snr_db);
    const blurPlane = mk(18, 12, TOKENS.accent_lichen); blurPlane.position.z = mapZ(Math.log1p(Math.max(0, state.sliders.blur_threshold)));
    const tkPlane = mk(18, 16, TOKENS.accent_canopy); tkPlane.rotation.x = -Math.PI / 2; tkPlane.position.y = mapY(state.sliders.tau_known);
    const tuPlane = mk(18, 16, TOKENS.accent_terracotta); tuPlane.rotation.x = -Math.PI / 2; tuPlane.position.y = mapY(Math.max(state.sliders.tau_known, state.sliders.tau_unknown));
    pGroup.add(snrPlane, blurPlane, tkPlane, tuPlane);
    stageGroup.add(pGroup);
    qualityPlanes = { group: pGroup, snrPlane, blurPlane, tkPlane, tuPlane, mapX, mapY, mapZ };

    if (state.layers.labels) {
      addFloatingLabel("X: SNR (dB) →", new THREE.Vector3(9.5, -6.2, 8.2));
      addFloatingLabel("Y: Novelty Dist ↑", new THREE.Vector3(-9.2, 6.4, 8.2));
      addFloatingLabel("Z: log(Blur) →", new THREE.Vector3(-9.2, -6.2, 8.8));
    }
  }

  function rebuildScene() {
    const run = currentRun();
    if (state.mode === "galaxy") buildGalaxyView(run);
    else if (state.mode === "niche") buildNicheView(run);
    else if (state.mode === "shift") buildShiftView(run);
    else buildQualityView(run);
    updateKPIs(run);
  }

  // --- Badges, KPIs, Sliders ---
  function renderBadges(run) {
    const ea = run.meta.encoders.audio;
    const ev = run.meta.encoders.vision;
    const cal = run.calibrated;
    const rob = DATA.robustness_summary;
    const anyFallback = ea.status === "fallback" || ev.status === "fallback";
    const nFb = (cal.fallbacks_used || []).length;
    const shifted = run.shift.shifted_dimensions || [];

    document.getElementById("badge-row").innerHTML = [
      `<span class="badge">Data: ${run.source}</span>`,
      `<span class="badge ${anyFallback ? "warn" : "ok"}" title="audio=${ea.encoder_id}, vision=${ev.encoder_id}">${anyFallback ? "Encoder: fallback (not pretrained)" : "Encoder: pretrained (BirdNET + BioCLIP-2)"}</span>`,
      `<span class="badge ${cal.calibration_source === "labels" && nFb === 0 ? "ok" : "warn"}">Cal: ${cal.calibration_source}</span>`,
      `<span class="badge ${shifted.length ? "warn" : "ok"}">${shifted.length ? "Shift: " + shifted.join(", ") : "Shift: clean"}</span>`,
      `<span class="badge ${rob.failed_checks === 0 ? "ok" : "warn"}">Checks: ${rob.passed_checks}/${rob.total_checks}</span>`,
    ].join("");

    // Automatically hide warning banner when pretrained taxonomic encoders are active
    document.getElementById("taxonomic-banner").classList.toggle("hidden", Boolean(run.naturalist?.taxonomic_enabled));
  }

  function updateKPIs(run) {
    let k = 0, a = 0, c = 0, n = 0, s = 0;
    for (const o of run.observations) {
      const { status } = classifyLive(o);
      if (status === "KNOWN") k++;
      else if (status === "AMBIGUOUS") a++;
      else if (status === "UNKNOWN_CANDIDATE") c++;
      else if (status === "NOISE") n++;
      else s++;
    }
    const nCl = requireFiniteNumber(run.naturalist?.n_candidate_clusters, "naturalist.n_candidate_clusters");
    document.getElementById("kpi-total").textContent = run.observations.length;
    document.getElementById("kpi-known").textContent = k;
    document.getElementById("kpi-ambig").textContent = a;
    document.getElementById("kpi-cand").textContent = c;
    document.getElementById("kpi-noise").textContent = n;
    document.getElementById("kpi-clusters").textContent = nCl;
    document.getElementById("kpi-subline").textContent = `Skipped: ${s} · Source: ${run.source}`;
    // Update minimal Signal-Galaxy floating header & compact bottom-left legend
    const subEl = document.getElementById("galaxy-subtitle");
    if (subEl) subEl.textContent = `${run.observations.length} observations · ${nCl} group${nCl === 1 ? "" : "s"} · ${a} conflicts`;
    const enrolledCount = Object.keys(state.promoted[run.run_id] || {}).length;
    const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setTxt("gl-known", k);
    setTxt("gl-cand", c);
    setTxt("gl-ambig", a);
    setTxt("gl-noise", n);
    setTxt("gl-enrolled", enrolledCount);
    const titleEl = document.getElementById("galaxy-title");
    if (titleEl) titleEl.textContent = state.mode === "niche" ? "Ecological niche" : state.mode === "shift" ? "Shift profile" : state.mode === "quality" ? "Signal quality" : "Signal galaxy";
    const discBtn = document.getElementById("tour-discovery");
    if (discBtn) {
      const firstCid = run.naturalist?.clusters?.[0]?.cluster_id;
      const nice = firstCid ? firstCid.replace(/^CANDIDATE_(\d+)$/, (_, idx) => `UNKNOWN-${String(Number(idx) + 1).padStart(3, "0")}`) : "UNKNOWN-001";
      discBtn.textContent = `3 · ${nice}`;
    }
  }

  function syncSlidersFromCalibrated(run) {
    const cal = run.calibrated;
    state.sliders.tau_known = requireFiniteNumber(cal.tau_known, "calibrated.tau_known");
    state.sliders.tau_unknown = requireFiniteNumber(cal.tau_unknown, "calibrated.tau_unknown");
    state.sliders.noise_snr_db = requireFiniteNumber(cal.noise_snr_db, "calibrated.noise_snr_db");
    state.sliders.blur_threshold = requireFiniteNumber(cal.blur_threshold, "calibrated.blur_threshold");
    state.sliders.min_cluster_size = requireFiniteNumber(cal.min_cluster_size, "calibrated.min_cluster_size");

    const vd = run.observations.map((o) => o.min_cosine_distance).filter((v) => typeof v === "number");
    const maxD = Math.max(...vd, state.sliders.tau_unknown * 1.4);
    const sTK = document.getElementById("sl-tau-known");
    const sTU = document.getElementById("sl-tau-unknown");
    sTK.max = maxD.toFixed(3); sTU.max = maxD.toFixed(3);
    sTK.value = state.sliders.tau_known; sTU.value = state.sliders.tau_unknown;

    const sSnr = document.getElementById("sl-noise-snr");
    sSnr.min = Math.min(-10, Math.floor(state.sliders.noise_snr_db - 15));
    sSnr.max = Math.max(40, Math.ceil(state.sliders.noise_snr_db + 20));
    sSnr.value = state.sliders.noise_snr_db;

    const sBlur = document.getElementById("sl-blur");
    sBlur.max = Math.max(500, Math.ceil(state.sliders.blur_threshold * 3.5));
    sBlur.value = state.sliders.blur_threshold;

    document.getElementById("sl-mcs").value = state.sliders.min_cluster_size;
    document.getElementById("cal-source-note").textContent = `Source: ${cal.calibration_source} (calibrated_params.json)`;
    updateSliderLabels();
  }

  function updateSliderLabels() {
    document.getElementById("val-tau-known").textContent = state.sliders.tau_known.toFixed(4);
    document.getElementById("val-tau-unknown").textContent = state.sliders.tau_unknown.toFixed(4);
    document.getElementById("val-noise-snr").textContent = `${state.sliders.noise_snr_db.toFixed(2)} dB`;
    document.getElementById("val-blur").textContent = state.sliders.blur_threshold.toFixed(0);
    document.getElementById("val-mcs").textContent = state.sliders.min_cluster_size;
  }

  const compactView = matchMedia("(max-width:760px), (max-height:500px) and (pointer:coarse)");
  const viewer = document.getElementById("photo-viewer");
  const fullPhoto = viewer.querySelector("img");
  function showPhoto({src, alt}) {
    fullPhoto.src = src;
    fullPhoto.alt = alt;
    viewer.showModal();
  }
  function openPhoto(img) {
    const photo = {src: img.currentSrc || img.src, alt: img.alt};
    history.pushState({canopyPhoto: photo}, "");
    showPhoto(photo);
  }
  // Back dismisses the photo without navigating away from the live WebGL scene.
  window.addEventListener("popstate", ({state}) => {
    if (state?.canopyPhoto) showPhoto(state.canopyPhoto);
    else if (viewer.open) viewer.close();
  });
  viewer.querySelector("button").onclick = () => history.back();
  viewer.addEventListener("cancel", (event) => {
    event.preventDefault();
    history.back();
  });
  function focusCluster(cid) {
    if (state.mode !== "galaxy") setMode("galaxy");
    const run = currentRun();
    const info = run.clusterCenters3D?.[cid];
    if (info) {
      const offset = new THREE.Vector3(info.radius + 4.4, info.radius + 2.6, info.radius + 4.4);
      if (compactView.matches) {
        const angle = THREE.MathUtils.degToRad(camera.fov / 2);
        const span = Math.min(camera.aspect, 0.42) * Math.tan(angle);
        offset.setLength(Math.max(offset.length(), info.radius / span));
      }
      flyTo(info.center.clone().add(offset), info.center);
    }
    const members = run.observations.filter(o => o.cluster_id === cid);
    state.selectedObs = members.find(o => o.image_url && o.audio_url) || members.find(o => o.image_url) || members[0];
    setInspectorTab(state.selectedObs ? "node" : "clusters");
  }

  function setInspectorTab(tab, openDrawer = true) {
    if (tab === "node") {
      state.showSaliency = state.stressHideImage = state.stressMuteAudio = false;
    }
    if (compactView.matches) document.getElementById("left-drawer").classList.add("collapsed");
    document.getElementById("inspector-content").scrollTop = 0;
    tooltipEl.classList.add("hidden");
    state.inspectorTab = tab;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    const kicker = document.getElementById("inspector-kicker");
    if (kicker) kicker.textContent = tab === "node" ? "NODE INSPECTOR" : tab === "clusters" ? "DISCOVERED CLUSTERS" : tab.toUpperCase();
    if (openDrawer) {
      const rd = document.getElementById("right-drawer");
      if (rd) rd.classList.remove("collapsed");
    }
    renderInspector();
  }

  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    const d = getCameraDefaults(mode);
    flyTo(d.pos, d.target);
    rebuildScene();
  }

  // --- Inspector Rendering ---
  function renderInspector() {
    const run = currentRun();
    const container = document.getElementById("inspector-content");
    const tab = state.inspectorTab;

    if (tab === "clusters") {
      const clusters = run.naturalist?.clusters || [];
      const cmap = clusterColorMap(run);
      const activePromos = state.promoted[run.run_id] || {};

      const cardsHtml = clusters.length === 0
        ? `<div class="card"><div class="card-meta">Zero CANDIDATE clusters discovered with calibrated min_cluster_size=${run.calibrated.min_cluster_size}.</div></div>`
        : clusters.map((c) => {
            const col = cmap[c.cluster_id] || TOKENS.accent_terracotta;
            const score100 = c.priority_score_100 ?? Math.round(c.priority_score * 100);
            const taxTxt = c.taxonomic_hypothesis || c.taxonomic_message || "Unconfirmed";
            const ep = c.expedition_plan || {};
            const promoName = activePromos[c.cluster_id] || "";
            const leadObs = run.observations.find((o) => o.cluster_id === c.cluster_id && o.image_url) || run.observations.find((o) => o.cluster_id === c.cluster_id);
            const photo = clusterPhoto(leadObs, run.observations);
            return `
              <div class="card ${c.cluster_id === "CANDIDATE_0" ? "card-highlight" : ""}">
                <div class="card-head">
                  <div class="card-title"><span class="swatch" style="background:${col}"></span>${c.cluster_id}</div>
                  <span class="pill pass">P${score100}/100</span>
                </div>
                ${photo ? `<button class="cluster-thumb fly-cluster-btn" data-cid="${escapeHtml(c.cluster_id)}" aria-label="Inspect ${escapeHtml(c.cluster_id)}"><img src="${escapeHtml(photo.url)}" alt="${escapeHtml(photo.caption)}" /><span class="media-badge">${escapeHtml(photo.caption)}</span></button>` : ""}
                <div class="bar-track"><div class="bar-fill" style="width:${score100}%;background:${col}"></div></div>
                <div class="card-meta">
                  <strong>${c.size}</strong> obs · margin=<code>${c.novelty_margin >= 0 ? "+" : ""}${c.novelty_margin.toFixed(3)}</code>
                  ${c.cross_modal_stitched ? `<span class="pill info">cross-modal stitched</span>` : ""}<br/>
                  <strong>Taxonomic:</strong> <code>${taxTxt}</code><br/>
                  <strong>Field Plan:</strong> ${ep.recommended_sample_rate_hz || 48000} Hz mic · ${ep.camera_mode || "Camera trap"} · ${ep.primary_sensor || "—"} · ${ep.optimal_hours || "—"}
                </div>
                <div style="display:flex;gap:5px;margin-top:6px">
                  <button class="mini-btn fly-cluster-btn" data-cid="${c.cluster_id}">Focus in 3D</button>
                </div>
                <div class="promote-row">
                  <input class="promote-input" id="promo-${c.cluster_id}" value="${escapeHtml(promoName)}" placeholder="Candidate species name..." />
                  <button class="mini-btn promo-btn" data-cid="${c.cluster_id}">Promote</button>
                </div>
              </div>`;
          }).join("");

      const stressHtml = (DATA.cluster_stability || [])
        .filter((r) => r.run_id !== run.run_id)
        .map(
          (r) => `
          <div class="card">
            <div class="card-head">
              <div class="card-title">${r.run_id}</div>
              <span class="pill ${r.shifted_dimensions.length ? "warn" : "pass"}">${r.n_candidate_clusters} clusters</span>
            </div>
            <div class="card-meta">${r.note}</div>
          </div>`
        )
        .join("");

      const promoCount = Object.keys(activePromos).length;
      container.innerHTML = `
        <div class="section-row">
          <span class="field-label">Discovered Clusters (${clusters.length})</span>
          ${promoCount > 0 ? `<button id="export-promos-btn" class="mini-btn">Export JSON (${promoCount})</button>` : ""}
        </div>
        ${cardsHtml}
        <div class="card">
          <div class="card-meta"><strong>Priority Formula (Policy Choice):</strong><br/><code>${run.naturalist.priority_formula}</code><br/>Five-term config weights (see <code>ORIGINAL-NOTES.md</code>).</div>
        </div>
        <details class="stress-details">
          <summary>Stress-Test Runs &amp; Cluster Stability (${(DATA.cluster_stability || []).length - 1})</summary>
          ${stressHtml}
        </details>`;

      container.querySelectorAll(".fly-cluster-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const thumbnail = btn.querySelector("img");
          if (compactView.matches && thumbnail) return openPhoto(thumbnail);
          focusCluster(btn.dataset.cid);
        });
      });

      container.querySelectorAll(".promo-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const cid = btn.dataset.cid;
          const val = document.getElementById(`promo-${cid}`).value.trim();
          if (!val) return;
          if (!state.promoted[run.run_id]) state.promoted[run.run_id] = {};
          state.promoted[run.run_id][cid] = val;
          savePromoted(state.promoted);
          renderInspector();
        });
      });

      const expBtn = document.getElementById("export-promos-btn");
      if (expBtn) {
        expBtn.addEventListener("click", () => {
          const blob = new Blob([JSON.stringify(state.promoted, null, 2)], { type: "application/json" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = "canopyx_promoted_species.json";
          a.click();
          URL.revokeObjectURL(url);
        });
      }
      return;
    }

    if (tab === "node") {
      const obs = state.selectedObs;
      if (!obs) {
        container.innerHTML = `<div class="card"><div class="card-meta">Select a point or cluster in the scene to inspect its evidence.</div></div>`;
        return;
      }

      const evalLive = classifyLive(obs, state.stressMuteAudio, state.stressHideImage);
      const maxD = Math.max(0.15, state.sliders.tau_unknown * 2.0);
      const confPct = evalLive.dist !== null ? Math.round(Math.max(0, Math.min(100, (1 - evalLive.dist / maxD) * 100))) : 0;
      const showAudio = obs.has_audio && !state.stressMuteAudio && obs.audio_url;
      const photo = clusterPhoto(obs, run.observations);
      const showImage = photo && !state.stressHideImage;
      const activeImgSrc = state.showSaliency && obs.xai_image_url ? obs.xai_image_url : photo?.url;
      const caption = state.showSaliency ? "Saliency overlay" : photo?.caption;
      const blurBadge = obs.blur_score !== null
        ? (obs.blur_score < state.sliders.blur_threshold ? `<span class="pill warn">blurry (${Math.round(obs.blur_score)})</span>` : `<span class="pill pass">sharp (${Math.round(obs.blur_score)})</span>`)
        : `<span class="pill warn">no image</span>`;


      const spTitle = obs.source === "synthetic" && obs.nearest_known_label
        ? obs.nearest_known_label.replace(/^sp_[a-z]_/, "").replace(/^./, c => c.toUpperCase())
        : obs.nearest_known_label || obs.obs_id;
      const group = obs.cluster_id?.replace(/^CANDIDATE_(\d+)$/, (_, n) => "Cluster " + String(Number(n) + 1).padStart(2, "0"));
      container.innerHTML = `
        <div class="card node-summary">
          <div class="card-head">
            <div>${group ? `<div class="node-group">${escapeHtml(group)}</div>` : ""}<div class="node-species">${escapeHtml(spTitle)}</div><div class="card-meta" style="margin:0">${escapeHtml(obs.obs_id)} · ${escapeHtml(obs.sensor || "—")}</div></div>
            <span class="pill ${evalLive.status === "KNOWN" ? "pass" : evalLive.status === "NOISE" ? "info" : evalLive.status === "AMBIGUOUS" ? "warn" : "fail"}">${evalLive.status}</span>
          </div>
          <div class="card-meta">Mode: <code>${evalLive.mode}</code> · Active Dist: <code>${evalLive.dist !== null ? evalLive.dist.toFixed(4) : "null"}</code> · Eco-Plaus: <code>${obs.eco_plausibility}</code></div>
          <div class="bar-track"><div class="bar-fill" style="width:${confPct}%;background:${evalLive.status === "KNOWN" ? TOKENS.status_pass : evalLive.status === "NOISE" ? TOKENS.status_noise : TOKENS.status_candidate}"></div></div>
          <div class="stress-toggle-row">
            <button id="btn-mute-audio" class="stress-btn ${state.stressMuteAudio ? "active" : ""}">${state.stressMuteAudio ? "Audio Muted" : "Mute Audio"}</button>
            <button id="btn-hide-image" class="stress-btn ${state.stressHideImage ? "active" : ""}">${state.stressHideImage ? "Image Hidden" : "Hide Image"}</button>
          </div>
        </div>

        <div class="brief-box"><strong>Field Brief:</strong> ${escapeHtml(obs.field_brief)}${obs.media_credit || obs.generated_audio || obs.ref_obs_id ? `<br/><span class="micro-note" style="margin-top:4px;display:block">${obs.media_credit ? `Reference media: <code>${escapeHtml(obs.media_credit)}</code>${obs.ref_obs_id ? " (" + escapeHtml(obs.ref_obs_id) + ")" : ""}. ` : ""}${obs.generated_audio ? "Audio synthesized locally from case parameters." : ""}</span>` : ""}</div>

        <div class="card node-photo">
          <div class="card-head">
            <div class="card-title">${photo?.reference ? "Demo reference" : photo?.peer ? "Cluster photo" : "Observation image"}</div>
            ${photo?.reference || photo?.peer ? "" : blurBadge}
          </div>
          ${showImage ? `
            <div class="media-img-wrap"><img src="${escapeHtml(activeImgSrc)}" alt="${escapeHtml(caption)}" /><span class="media-badge">${escapeHtml(caption)}</span></div>
            ${obs.xai_image_url ? `<div class="section-row">
              <span class="micro-note" style="margin:0">${state.showSaliency ? "Original signal overlay" : photo.reference ? "Illustrative photo" : "Original frame"}</span>
              <button id="btn-toggle-xai" class="mini-btn">${state.showSaliency ? "Show photo" : "Show saliency"}</button>
            </div>` : ""}
          ` : `<div class="fallback-card">${state.stressHideImage ? "Image hidden." : "No photo recorded for this observation."}</div>`}
        </div>

        <div class="card">
          <div class="card-head">
            <div class="card-title">Acoustic Signal &amp; Spectrogram</div>
            <span class="pill ${obs.snr_db !== null && obs.snr_db < state.sliders.noise_snr_db ? "info" : "pass"}">${obs.snr_db !== null ? obs.snr_db.toFixed(1) + " dB" : "no audio"}</span>
          </div>
          ${showAudio ? `
            <audio class="audio-player" controls preload="metadata" src="${obs.audio_url}"></audio>
            <canvas id="spec-canvas" class="spec-canvas" width="290" height="108"></canvas>
          ` : `<div class="fallback-card">${state.stressMuteAudio ? "Audio muted." : "No audio recorded."}</div>`}
        </div>

        <div class="card">
          <table class="kv-table">
            <tr><td>source</td><td>${obs.source}</td></tr>
            <tr><td>fused_dist</td><td>${obs.fused_dist ?? "null"}</td></tr>
            <tr><td>audio_only_dist</td><td>${obs.audio_only_dist ?? "null"}</td></tr>
            <tr><td>vision_only_dist</td><td>${obs.vision_only_dist ?? "null"}</td></tr>
            <tr><td>peak_freq_hz</td><td>${obs.peak_freq_hz ? Math.round(obs.peak_freq_hz) + " Hz" : "null"}</td></tr>
            <tr><td>orig_sample_rate</td><td>${obs.original_sample_rate ? obs.original_sample_rate + " Hz" : "null"}</td></tr>
            <tr><td>audio_encoder</td><td>${obs.audio_encoder_id ?? "null"} (${obs.audio_encoder_status ?? "—"})</td></tr>
            <tr><td>vision_encoder</td><td>${obs.vision_encoder_id ?? "null"} (${obs.vision_encoder_status ?? "—"})</td></tr>
            <tr><td>taxonomic_status</td><td>${obs.taxonomic_status}</td></tr>
          </table>
        </div>`;

      document.getElementById("btn-mute-audio").addEventListener("click", () => {
        state.stressMuteAudio = !state.stressMuteAudio;
        renderInspector();
      });
      document.getElementById("btn-hide-image").addEventListener("click", () => {
        state.stressHideImage = !state.stressHideImage;
        renderInspector();
      });
      const frame = container.querySelector(".node-photo .media-img-wrap");
      if (frame) {
        frame.onclick = () => {
          if (compactView.matches) openPhoto(frame.querySelector("img"));
        };
      }
      const xaiBtn = document.getElementById("btn-toggle-xai");
      if (xaiBtn) {
        xaiBtn.addEventListener("click", () => {
          state.showSaliency = !state.showSaliency;
          renderInspector();
        });
      }
      const specCanvas = document.getElementById("spec-canvas");
      if (specCanvas && showAudio) {
        drawLiveSpectrogram(specCanvas, obs.audio_url, obs.peak_freq_hz, TOKENS);
      }
      return;
    }

    // Report tab
    const rob = DATA.robustness_summary;
    const checksHtml = (rob.checks || [])
      .map((c) => `<div class="card"><div class="card-head"><div class="card-title">${c.variant} · ${c.test_name}</div><span class="pill ${c.passed ? "pass" : "fail"}">${c.passed ? "PASS" : "FAIL"}</span></div><div class="card-meta">${escapeHtml(c.detail)}</div></div>`)
      .join("");
    container.innerHTML = `
      <div class="card"><div class="card-title" style="margin-bottom:4px">Provenance &amp; Checks</div><div class="card-meta">source: <code>${run.source}</code> · checks: <code>${rob.passed_checks}/${rob.total_checks}</code><br/>manifest: <code>${run.meta.manifest_path}</code></div></div>
      <div class="card report-md">${renderMarkdownLite(run.report_md)}</div>
      <div class="divider"></div>
      <div class="field-label">Recorded Robustness Assertions (V0–V5)</div>
      ${checksHtml}`;
  }

  // --- Wire Controls ---
  const runSelect = document.getElementById("run-select");
  DATA.run_order.forEach((rid) => {
    const opt = document.createElement("option");
    opt.value = rid;
    if (savedRunLabels[rid]) {
      opt.textContent = savedRunLabels[rid];
    } else {
      const sh = DATA.runs[rid].shift.shifted_dimensions || [];
      opt.textContent = sh.length ? `${rid} [shifted: ${sh.join(",")}]` : `${rid} [clean]`;
    }
    if (rid === state.runId) opt.selected = true;
    runSelect.appendChild(opt);
  });

  runSelect.addEventListener("change", () => {
    state.runId = runSelect.value;
    state.selectedObs = null;
    state.stressMuteAudio = false;
    state.stressHideImage = false;
    const run = currentRun();
    syncSlidersFromCalibrated(run);
    renderBadges(run);
    rebuildScene();
    renderInspector();
  });

  document.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => setInspectorTab(b.dataset.tab)));

  const leftDrawer = document.getElementById("left-drawer");
  const rightDrawer = document.getElementById("right-drawer");
  const setTourActive = (id) => {
    document.querySelectorAll(".top-tour-bar .tour-btn").forEach((b) => b.classList.toggle("active", b.id === id));
  };
  document.getElementById("toggle-left").addEventListener("click", () => leftDrawer.classList.add("collapsed"));
  document.getElementById("toggle-right").addEventListener("click", () => rightDrawer.classList.add("collapsed"));
  const openCtrl = document.getElementById("open-controls-btn");
  if (openCtrl) openCtrl.addEventListener("click", () => {
    if (compactView.matches) rightDrawer.classList.add("collapsed");
    leftDrawer.classList.toggle("collapsed");
  });
  const openInsp = document.getElementById("open-inspector-btn");
  if (openInsp) openInsp.addEventListener("click", () => {
    if (compactView.matches) leftDrawer.classList.add("collapsed");
    rightDrawer.classList.toggle("collapsed");
  });

  const stepSelectedNode = (delta) => {
    const pool = currentRun().observations.filter((o) => o.xyz);
    if (!pool.length) return;
    const idx = pool.indexOf(state.selectedObs);
    const next = pool[(idx < 0 ? 0 : idx + delta + pool.length) % pool.length];
    state.selectedObs = next;
    state.stressMuteAudio = false;
    state.stressHideImage = false;
    const p = new THREE.Vector3(...next.xyz);
    flyTo(p.clone().add(new THREE.Vector3(4.8, 3.0, 5.2)), p);
    setInspectorTab("node");
  };
  const prevBtn = document.getElementById("node-prev");
  const nextBtn = document.getElementById("node-next");
  if (prevBtn) prevBtn.addEventListener("click", () => stepSelectedNode(-1));
  if (nextBtn) nextBtn.addEventListener("click", () => stepSelectedNode(1));

  // Legend row click focuses the closest matching observation
  document.querySelectorAll("[data-gl-focus]").forEach((row) => {
    row.addEventListener("click", () => {
      const targetStatus = row.dataset.glFocus;
      if (targetStatus === "ENROLLED") { setInspectorTab("clusters"); return; }
      const hit = currentRun().observations.find((o) => o.xyz && classifyLive(o).status === targetStatus);
      if (hit) {
        const p = new THREE.Vector3(...hit.xyz);
        flyTo(p.clone().add(new THREE.Vector3(4.8, 3.0, 5.2)), p);
        state.selectedObs = hit;
        setInspectorTab("node");
      }
    });
  });

  // Compact right-edge camera rail
  const zoomCam = (factor) => {
    const dir = camera.position.clone().sub(controls.target).multiplyScalar(factor);
    if (dir.length() > 3.2 && dir.length() < 75) flyTo(controls.target.clone().add(dir), controls.target.clone());
  };
  const zin = document.getElementById("zoom-in-btn");
  const zout = document.getElementById("zoom-out-btn");
  const torb = document.getElementById("toggle-orbit-btn");
  if (zin) zin.addEventListener("click", () => zoomCam(0.76));
  if (zout) zout.addEventListener("click", () => zoomCam(1.3));
  if (torb) torb.addEventListener("click", () => {
    state.layers.orbit = !state.layers.orbit;
    controls.autoRotate = state.layers.orbit;
    const chk = document.getElementById("chk-orbit");
    if (chk) chk.checked = state.layers.orbit;
  });

  // Live real-time slider updates (smooth boundary resizing + instant re-triage/re-coloring!)
  function onSliderInput() {
    state.sliders.tau_known = Number(document.getElementById("sl-tau-known").value);
    state.sliders.tau_unknown = Math.max(state.sliders.tau_known, Number(document.getElementById("sl-tau-unknown").value));
    state.sliders.noise_snr_db = Number(document.getElementById("sl-noise-snr").value);
    state.sliders.blur_threshold = Number(document.getElementById("sl-blur").value);
    state.sliders.min_cluster_size = Number(document.getElementById("sl-mcs").value);
    updateSliderLabels();

    if (state.mode === "galaxy" && galaxyShells) {
      galaxyShells.tkShell.scale.setScalar(galaxyShells.dToRadius(state.sliders.tau_known));
      galaxyShells.tuShell.scale.setScalar(galaxyShells.dToRadius(state.sliders.tau_unknown));
      recolorAllLiveMeshes();
    } else if (state.mode === "niche" && nichePlanes) {
      nichePlanes.tkP.position.y = nichePlanes.mapY(state.sliders.tau_known);
      nichePlanes.tuP.position.y = nichePlanes.mapY(state.sliders.tau_unknown);
      recolorAllLiveMeshes();
    } else if (state.mode === "quality" && qualityPlanes) {
      qualityPlanes.snrPlane.position.x = qualityPlanes.mapX(state.sliders.noise_snr_db);
      qualityPlanes.blurPlane.position.z = qualityPlanes.mapZ(Math.log1p(Math.max(0, state.sliders.blur_threshold)));
      qualityPlanes.tkPlane.position.y = qualityPlanes.mapY(state.sliders.tau_known);
      qualityPlanes.tuPlane.position.y = qualityPlanes.mapY(state.sliders.tau_unknown);
      recolorAllLiveMeshes();
    }
    updateKPIs(currentRun());
    if (state.inspectorTab === "node" && state.selectedObs) renderInspector();
  }

  ["sl-tau-known", "sl-tau-unknown", "sl-noise-snr", "sl-blur", "sl-mcs"].forEach((id) => {
    document.getElementById(id).addEventListener("input", onSliderInput);
  });

  document.getElementById("reset-cal-btn").addEventListener("click", () => {
    syncSlidersFromCalibrated(currentRun());
    rebuildScene();
  });

  document.getElementById("reset-cam-btn").addEventListener("click", () => {
    const d = getCameraDefaults(state.mode);
    flyTo(d.pos, d.target);
  });

  ["links", "shells", "halos", "labels", "orbit"].forEach((key) => {
    document.getElementById(`chk-${key}`).addEventListener("change", (e) => {
      state.layers[key] = e.target.checked;
      if (key === "orbit") controls.autoRotate = state.layers.orbit;
      else if (key === "labels") { labelsLayer.style.display = state.layers.labels ? "block" : "none"; if (state.layers.labels) rebuildScene(); }
      else rebuildScene();
    });
  });

  // --- 4-Step Top Guided Discovery Tour ---
  document.getElementById("tour-known").addEventListener("click", () => {
    setTourActive("tour-known");
    const run = currentRun();
    if (state.mode !== "galaxy") setMode("galaxy");
    const known = run.observations
      .filter((o) => o.xyz && classifyLive(o).status === "KNOWN" && o.has_audio && o.has_image)
      .sort((a, b) => (a.min_cosine_distance ?? 9) - (b.min_cosine_distance ?? 9))[0];
    if (known) {
      const p = new THREE.Vector3(...known.xyz);
      flyTo(p.clone().add(new THREE.Vector3(4.5, 3.0, 5.0)), p);
      state.selectedObs = known;
      state.stressMuteAudio = false;
      state.stressHideImage = false;
      setInspectorTab("node");
    }
  });

  document.getElementById("tour-noise").addEventListener("click", () => {
    setTourActive("tour-noise");
    const run = currentRun();
    if (state.mode !== "galaxy") setMode("galaxy");
    const target = run.observations
      .filter((o) => o.xyz && (classifyLive(o).status === "AMBIGUOUS" || classifyLive(o).status === "NOISE"))
      .sort((a, b) => {
        const na = classifyLive(a).status === "AMBIGUOUS" ? 0 : 1;
        const nb = classifyLive(b).status === "AMBIGUOUS" ? 0 : 1;
        if (na !== nb) return na - nb;
        return Math.abs((b.audio_only_dist ?? 0) - (b.vision_only_dist ?? 0)) - Math.abs((a.audio_only_dist ?? 0) - (a.vision_only_dist ?? 0));
      })[0];
    if (target) {
      const p = new THREE.Vector3(...target.xyz);
      flyTo(p.clone().add(new THREE.Vector3(5.0, 3.2, 5.2)), p);
      state.selectedObs = target;
      state.stressMuteAudio = false;
      state.stressHideImage = false;
      setInspectorTab("node");
    }
  });

  document.getElementById("tour-discovery").addEventListener("click", () => {
    setTourActive("tour-discovery");
    const run = currentRun();
    if (state.mode !== "galaxy") setMode("galaxy");
    const firstCluster = run.naturalist?.clusters?.[0]?.cluster_id;
    if (firstCluster) return focusCluster(firstCluster);
    else {
      const cand = run.observations.find((o) => o.xyz && classifyLive(o).status === "UNKNOWN_CANDIDATE");
      if (cand) {
        const p = new THREE.Vector3(...cand.xyz);
        flyTo(p.clone().add(new THREE.Vector3(5.0, 3.2, 5.2)), p);
        state.selectedObs = cand;
        setInspectorTab("node");
        return;
      }
    }
    setInspectorTab("clusters");
  });

  const tourEnroll = document.getElementById("tour-enroll");
  if (tourEnroll) {
    tourEnroll.addEventListener("click", () => {
      setTourActive("tour-enroll");
      setInspectorTab("clusters");
    });
  }

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (viewer.open) return;
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    const keyMap = { "1": "galaxy", "2": "niche", "3": "shift", "4": "quality" };
    if (keyMap[e.key]) setMode(keyMap[e.key]);
    else if (e.key.toLowerCase() === "r") { const d = getCameraDefaults(state.mode); flyTo(d.pos, d.target); }
    else if (e.key === " ") {
      e.preventDefault();
      state.layers.orbit = !state.layers.orbit;
      controls.autoRotate = state.layers.orbit;
      document.getElementById("chk-orbit").checked = state.layers.orbit;
    }
  });

  // Raycasting
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const setPtr = (e) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
  };

  renderer.domElement.addEventListener("pointermove", (e) => {
    if (tap && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) > 8) tap = null;
    if (e.pointerType === "touch") return;
    setPtr(e);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(clickableObjects, false);
    if (hits.length > 0) {
      const ud = hits[0].object.userData;
      renderer.domElement.style.cursor = "pointer";
      tooltipEl.classList.remove("hidden");
      tooltipEl.style.left = `${Math.min(window.innerWidth - 295, e.clientX + 14)}px`;
      tooltipEl.style.top = `${Math.min(window.innerHeight - 130, e.clientY + 14)}px`;
      if (ud.kind === "obs") {
        const o = ud.obs;
        tooltipEl.innerHTML = `<div class="tt-title">${o.obs_id} · ${ud.liveStatus}</div><div class="tt-row">${o.modality_mode} | dist: ${o.min_cosine_distance ?? "null"}</div><div class="tt-row">freq: ${o.peak_freq_hz ? Math.round(o.peak_freq_hz) + " Hz" : "null"} | snr: ${o.snr_db !== null ? o.snr_db.toFixed(1) + " dB" : "null"}</div>`;
      } else if (ud.kind === "shift") {
        const b = ud.bar;
        tooltipEl.innerHTML = `<div class="tt-title">${b.dimension} · ${b.shifted ? "SHIFTED" : "OK"}</div><div class="tt-row">${b.ratio_to_tolerance.toFixed(2)}× tol | ${b.detail}</div>`;
      }
    } else {
      renderer.domElement.style.cursor = "grab";
      tooltipEl.classList.add("hidden");
    }
  });

  // Only select on a completed tap. Orbit and pinch gestures share the canvas.
  let tap = null;
  renderer.domElement.addEventListener("pointerdown", (e) => {
    tap = e.isPrimary && e.button === 0 ? {id:e.pointerId, x:e.clientX, y:e.clientY} : null;
  });
  renderer.domElement.addEventListener("pointercancel", () => { tap = null; });
  renderer.domElement.addEventListener("pointerup", (e) => {
    const start = tap;
    tap = null;
    if (!start || start.id !== e.pointerId || Math.hypot(e.clientX-start.x, e.clientY-start.y)>8) return;
    setPtr(e);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(clickableObjects, false);
    if (hits.length > 0 && hits[0].object.userData.kind === "obs") {
      state.selectedObs = hits[0].object.userData.obs;
      state.stressMuteAudio = false;
      state.stressHideImage = false;
      setInspectorTab("node");
    } else if (state.mode === "galaxy" && state.layers.halos) {
      const hit = raycaster.intersectObjects(orbitalClusters.map(o => o.aura), false)[0];
      if (hit) focusCluster(hit.object.userData.cid);
      else if (compactView.matches) rightDrawer.classList.add("collapsed");
    }
  });

  // Dynamic HUD offset measurement
  function syncHudOffsets() {
    const topEl = document.getElementById("hud-top");
    if (topEl) document.documentElement.style.setProperty("--hud-top", `${Math.ceil(topEl.getBoundingClientRect().height) + 16}px`);
  }
  // Fixed CSS layout manages HUD offsets directly (no ResizeObserver loop).

  // Drawers start cleanly collapsed on the full-viewport Signal Galaxy view.
  renderInspector();

  // Animation loop
  const timer = new THREE.Timer();
  timer.connect(document);
  const projVec = new THREE.Vector3();

  function animate() {
    timer.update();
    if (viewer.open) return;
    const dt = Math.min(0.05, timer.getDelta());
    const elapsed = timer.getElapsed();
    spores.rotation.y += dt * 0.018;
    for (const pm of pulsingMeshes) {
      pm.mesh.scale.setScalar(pm.baseScale * (1.0 + 0.12 * Math.sin(elapsed * 2.4 + pm.phase)));
    }
    for (const oc of orbitalClusters) {
      oc.cage.rotation.y += dt * oc.speed;
      oc.cage.rotation.x += dt * oc.speed * 0.35;
      oc.ring1.rotation.z += dt * oc.speed * 1.4;
      oc.ring2.rotation.z -= dt * oc.speed * 0.95;
      oc.aura.material.opacity = 0.09 + 0.05 * Math.sin(elapsed * 2.0 + oc.phase);
    }
    if (state.camPosGoal && state.camTargetGoal) {
      camera.position.lerp(state.camPosGoal, 0.09);
      controls.target.lerp(state.camTargetGoal, 0.09);
      if (camera.position.distanceTo(state.camPosGoal) < 0.08) {
        state.camPosGoal = null;
        state.camTargetGoal = null;
      }
    }
    controls.update(dt);
    renderer.render(scene, camera);

    if (state.layers.labels) {
      const w = window.innerWidth;
      const h = window.innerHeight;
      for (const a of floatingAnchors) {
        projVec.copy(a.pos).project(camera);
        const underHeader = compactView.matches && (-projVec.y * 0.5 + 0.5) * h < 142;
        if (projVec.z >= -1 && projVec.z <= 1 && !underHeader) {
          a.element.hidden = false;
          a.element.style.left = `${(projVec.x * 0.5 + 0.5) * w}px`;
          a.element.style.top = `${(-projVec.y * 0.5 + 0.5) * h}px`;
        } else {
          a.element.hidden = true;
        }
      }
    }
  }

  // Center the scene in the portion of the phone screen left above/beside the inspector.
  function frameScene() {
    const w = window.innerWidth, h = window.innerHeight;
    camera.aspect = w / h;
    if (compactView.matches && !rightDrawer.classList.contains("collapsed")) {
      const landscape = matchMedia("(max-height:500px) and (orientation:landscape) and (pointer:coarse)").matches;
      const x = landscape ? (rightDrawer.offsetWidth + 8) / 2 : 0;
      const y = landscape ? 0 : (h - rightDrawer.offsetTop - 120) / 2;
      camera.setViewOffset(w, h, x, y, w, h);
    } else camera.clearViewOffset();
  }
  new MutationObserver(frameScene).observe(rightDrawer, {attributes:true, attributeFilter:["class"]});
  window.addEventListener("resize", () => {
    frameScene();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  const initialRun = currentRun();
  const initCam = getCameraDefaults(state.mode);
  camera.position.copy(initCam.pos);
  controls.target.copy(initCam.target);
  syncSlidersFromCalibrated(initialRun);
  renderBadges(initialRun);
  rebuildScene();
  renderInspector();
  syncHudOffsets();
  renderer.setAnimationLoop(animate);
}

boot().catch((err) => showFatalError(err.message));
