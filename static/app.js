"use strict";

const $ = (selector) => document.querySelector(selector);
const CLUSTER_COLORS = [
  "#1d6f72", "#b8860b", "#3d4e8a", "#8a3f6b", "#6b7a2a", "#5b93b8", "#7a5236", "#6c717b",
];
const RETRIEVER_NAMES = { bm25: "BM25", semantic: "Semantic", hybrid: "Hybrid RRF" };
const EXAMPLES = [
  "Mengapa collections.deque lebih baik daripada list untuk antrean?",
  "Apa fungsi parameter k1 dan b pada BM25?",
  "Bagaimana cara membuat rendang yang empuk?",
];

const state = {
  lastQuery: null, // respons /api/query terakhir, untuk disorot di peta
  activeClaim: -1,
  map: null,
  mapCluster: null,
  mapPoint: null,
  batches: [],
  batchIndex: 0,
};

/* Utilitas */

/** Membuat elemen. Teks selalu lewat textContent, tidak pernah lewat innerHTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

function svg(tag, props = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(props)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Server tidak dapat dihubungi. Pastikan app.py masih berjalan.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Permintaan gagal (${response.status}).`);
  return data;
}

let noticeTimer;
function notify(message) {
  clearTimeout(noticeTimer);
  $("#notice").textContent = message;
  $("#notice").hidden = false;
  noticeTimer = setTimeout(() => { $("#notice").hidden = true; }, 6000);
}

async function busy(button, label, task) {
  const original = button.textContent;
  button.disabled = true;
  button.textContent = label;
  try {
    return await task();
  } catch (error) {
    notify(error.message);
    return null;
  } finally {
    button.disabled = false;
    button.textContent = original;
  }
}

const number = (value, digits = 3) =>
  value.toLocaleString("id-ID", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const percent = (value) => `${Math.round(value * 100)}%`;
const checkedValue = (name) => $(`input[name="${name}"]:checked`).value;
const citation = (item) => `[${item.doc_key}, p.${item.page_num}]`;
const escapeRegex = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/* Tab */

const tabs = [...document.querySelectorAll('[role="tab"]')];

function showTab(tab, focus = false) {
  for (const item of tabs) {
    const selected = item === tab;
    item.setAttribute("aria-selected", String(selected));
    item.tabIndex = selected ? 0 : -1;
    document.getElementById(item.getAttribute("aria-controls")).hidden = !selected;
  }
  if (focus) tab.focus();
  history.replaceState(null, "", `#${tab.id.slice(4)}`);
  if (tab.id === "tab-map") loadMap();
  if (tab.id === "tab-eval") loadRuns();
}

tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => showTab(tab));
  tab.addEventListener("keydown", (event) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (step) showTab(tabs[(index + step + tabs.length) % tabs.length], true);
  });
});

/* Korpus */

async function loadStats() {
  try {
    const stats = await api("/api/stats");
    const chunks = stats.strategies.reduce((sum, s) => sum + s.chunks, 0);
    $("#corpus-summary").textContent = `${stats.documents.length} dokumen, ${chunks} chunk`;
  } catch (error) {
    $("#corpus-summary").textContent = "korpus tidak terbaca";
    notify(error.message);
  }
}

$("#ingest").addEventListener("click", (event) =>
  busy(event.currentTarget, "Memuat", async () => {
    const { totals } = await api("/api/ingest", {});
    const changed = totals.new + totals.updated;
    const failed = totals.failed ? ` ${totals.failed} dokumen gagal dibaca.` : "";
    notify((changed ? `${changed} dokumen diperbarui.` : "Korpus sudah terbaru.") + failed);
    if (changed) {
      state.map = null;
      state.lastQuery = null;
    }
    await loadStats();
  }));

/* Tanya & Lacak */

const question = $("#question");

function fitQuestion() {
  question.style.height = "auto";
  question.style.height = `${question.scrollHeight}px`;
}

question.addEventListener("input", fitQuestion);
window.addEventListener("resize", fitQuestion);
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("#query-form").requestSubmit();
  }
});

$("#query-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const button = event.currentTarget.querySelector(".primary");
  if (button.disabled) return;
  busy(button, "Melacak", async () => {
    const data = await api("/api/query", {
      question: question.value,
      retriever: checkedValue("retriever"),
      strategy: checkedValue("strategy"),
      top_k: Number($("#top-k").value),
    });
    state.lastQuery = data;
    state.activeClaim = data.answer.claims.length ? 0 : -1;
    renderQuery();
  });
});

for (const name of ["retriever", "strategy"]) {
  document.querySelectorAll(`input[name="${name}"]`).forEach((input) =>
    input.addEventListener("change", () => {
      if (state.lastQuery && question.value.trim()) $("#query-form").requestSubmit();
    }));
}

function renderEmptyQuery() {
  const ask = (text) => {
    question.value = text;
    fitQuestion();
    $("#query-form").requestSubmit();
  };
  $("#answer-heading").textContent = "Coba tanyakan";
  $("#answer").replaceChildren(
    el("ul", { class: "examples" }, ...EXAMPLES.map((text) =>
      el("li", {}, el("button", { type: "button", onclick: () => ask(text) }, text)))),
  );
  $("#evidence").replaceChildren(
    el("li", { class: "quiet" }, "Potongan dokumen yang dipakai akan muncul di sini, lengkap dengan skornya."),
  );
}

function renderQuery() {
  renderAnswer();
  renderEvidence();
}

function renderAnswer() {
  const { answer, latency_ms: latency } = state.lastQuery;
  const nodes = [];
  if (answer.is_refusal) {
    nodes.push(
      el("p", { class: "refusal" }, answer.text),
      el("p", { class: "quiet" }, `Alasan: ${answer.refusal_reason}.`),
    );
  } else {
    answer.claims.forEach((claim, index) => {
      const active = index === state.activeClaim;
      nodes.push(el("p", { class: active ? "claim active" : "claim" },
        `${claim.text} `,
        el("button", {
          class: "cite",
          type: "button",
          "data-claim": index,
          "aria-pressed": String(active),
          onclick: () => selectClaim(index),
        }, citation(claim))));
    });
  }
  const readout = el("dl", { class: "readout" });
  const add = (label, value) => readout.append(el("div", {}, el("dt", {}, label), el("dd", {}, value)));
  if (answer.groundedness) add("Groundedness", number(answer.groundedness.score, 2));
  add("Latensi", `${number(latency, 1)} ms`);
  nodes.push(readout);
  $("#answer-heading").textContent = "Jawaban";
  $("#answer").replaceChildren(...nodes);
}

function selectClaim(index) {
  state.activeClaim = index;
  renderQuery();
  $(`[data-claim="${index}"]`).focus({ preventScroll: true });
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  $(".source.active")?.scrollIntoView({ block: "nearest", behavior: reduced ? "auto" : "smooth" });
}

function renderEvidence() {
  const { results, answer, retriever } = state.lastQuery;
  const claim = answer.claims[state.activeClaim];
  const maxBm25 = Math.max(...results.map((r) => r.bm25_score ?? 0), 1e-9);
  $("#score-key").hidden = retriever !== "hybrid" || !results.length;
  if (!results.length) {
    $("#evidence").replaceChildren(
      el("li", { class: "quiet" }, "Tidak ada chunk yang memuat kata dari pertanyaan ini."),
    );
    return;
  }
  $("#evidence").replaceChildren(...results.map((result, index) => {
    const active = claim?.chunk_id === result.chunk_id;
    const passage = el("p", { class: active ? "passage" : "passage clamped" },
      ...highlight(readable(result.text), result.matched_terms, active ? claim.text : null));
    const toggle = el("button", {
      class: "link-button",
      type: "button",
      "aria-expanded": String(active),
      onclick: () => {
        const clamped = passage.classList.toggle("clamped");
        toggle.textContent = clamped ? "Baca utuh" : "Ringkas";
        toggle.setAttribute("aria-expanded", String(!clamped));
      },
    }, active ? "Ringkas" : "Baca utuh");

    return el("li", { class: active ? "source active" : "source" },
      el("span", { class: "rank" }, String(index + 1)),
      el("div", { class: "source-body" },
        el("p", { class: "source-name" }, `${result.doc_key}, p.${result.page_num}`),
        scoreBars(result, retriever, maxBm25),
        passage,
        el("div", { class: "source-foot" },
          el("span", {}, `${percent(result.query_term_coverage)} kata kunci cocok`),
          toggle)));
  }));
}

function scoreBars(result, retriever, maxBm25) {
  const bar = (segments) => {
    const track = el("div", { class: "bar" });
    for (const [kind, share] of segments) {
      const segment = el("i", { class: kind });
      segment.style.width = `${Math.max(0, Math.min(1, share)) * 100}%`;
      track.append(segment);
    }
    return track;
  };
  const score = (label, value, segments) => el("div", {},
    el("div", { class: "score-top" }, label, el("b", {}, value)), bar(segments));
  const ranked = (value, rank, digits) => (value === null ? "0" : `${number(value, digits)} #${rank}`);

  const bars = [];
  if (retriever !== "semantic") {
    bars.push(score("BM25", ranked(result.bm25_score, result.bm25_rank, 2),
      [["bm25", (result.bm25_score ?? 0) / maxBm25]]));
  }
  if (retriever !== "bm25") {
    bars.push(score("Semantic", ranked(result.semantic_score, result.semantic_rank, 2),
      [["semantic", result.semantic_score ?? 0]]));
  }
  if (retriever === "hybrid") {
    // Sumbangan 1 / (60 + peringkat), relatif terhadap nilai maksimum 2 / 61.
    const part = (rank) => (rank ? 61 / (60 + rank) / 2 : 0);
    bars.push(score("RRF", number(result.score, 4),
      [["bm25", part(result.bm25_rank)], ["semantic", part(result.semantic_rank)]]));
  }
  return el("div", { class: "scores" }, ...bars);
}

/**
 * Rapikan teks sumber untuk dibaca: sambung baris PDF yang terpotong lebar halaman,
 * dan buang penanda heading serta tebal Markdown. Baris pendek (judul, kode) dibiarkan.
 */
function readable(text) {
  return text
    .replace(/^#{1,6}\s+/gm, "")
    .replaceAll("**", "")
    .replace(/^(.{60,})\n(?=\S)/gm, "$1 ");
}

/** Teks dengan kata cocok ditandai, dan kalimat yang dikutip jawaban digarisbawahi. */
function highlight(text, terms, quoted) {
  const markTerms = (part) => {
    if (!terms.length || !part) return [part];
    const words = [...terms].sort((a, b) => b.length - a.length).map(escapeRegex).join("|");
    const pattern = new RegExp(`(?<![\\p{L}\\p{N}_])(${words})(?![\\p{L}\\p{N}_])`, "giu");
    return part.split(pattern).map((piece, i) => (i % 2 ? el("mark", {}, piece) : piece));
  };
  if (quoted) {
    const pattern = quoted.split(/\s+/).map(escapeRegex).join("\\s+");
    const match = text.match(new RegExp(pattern, "u"));
    if (match) {
      return [
        ...markTerms(text.slice(0, match.index)),
        el("mark", { class: "quoted" }, ...markTerms(match[0])),
        ...markTerms(text.slice(match.index + match[0].length)),
      ];
    }
  }
  return markTerms(text);
}

/* Peta Pengetahuan */

const MAP = { width: 900, height: 600, pad: 44 };

async function loadMap() {
  const strategy = checkedValue("map-strategy");
  if (state.map?.strategy !== strategy) {
    try {
      state.map = await api(`/api/knowledge-map?strategy=${encodeURIComponent(strategy)}`);
    } catch (error) {
      notify(error.message);
      return;
    }
    state.mapCluster = null;
    state.mapPoint = null;
  }
  renderMap();
}

document.querySelectorAll('input[name="map-strategy"]').forEach((input) =>
  input.addEventListener("change", loadMap));

function renderMap() {
  const { points, clusters, strategy, explained_variance: variance } = state.map;
  const query = state.lastQuery?.strategy === strategy ? state.lastQuery : null;
  const retrieved = new Set(query?.results.map((r) => r.chunk_id));
  const scale = (values, size) => {
    const low = Math.min(...values);
    const range = Math.max(...values) - low || 1;
    return (v) => MAP.pad + ((v - low) / range) * (size - 2 * MAP.pad);
  };
  const x = scale(points.map((p) => p.x), MAP.width);
  const y = scale(points.map((p) => -p.y), MAP.height);
  const focusable = state.mapPoint ?? points[0].chunk_id;

  const nodes = points.map((point, index) => {
    const selected = point.chunk_id === state.mapPoint;
    const hit = retrieved.has(point.chunk_id);
    const dim = state.mapCluster !== null && point.cluster_id !== state.mapCluster;
    const node = svg("g", {
      class: `point${selected ? " selected" : ""}${dim ? " dim" : ""}`,
      transform: `translate(${x(point.x).toFixed(1)} ${y(-point.y).toFixed(1)})`,
      role: "button",
      tabindex: point.chunk_id === focusable ? 0 : -1,
      "aria-pressed": selected,
      "aria-label": `${point.doc_key} halaman ${point.page_num}, topik ${point.cluster_label}${hit ? ", hasil pencarian terakhir" : ""}`,
      "data-index": index,
    },
    svg("circle", { class: "hit", r: 20 }),
    svg("circle", { class: "dot", r: 9, fill: CLUSTER_COLORS[point.cluster_id % CLUSTER_COLORS.length] }));
    if (hit) node.append(svg("circle", { class: "ring", r: 15 }));
    return node;
  });
  $("#map").replaceChildren(
    svg("line", { class: "axis", x1: MAP.pad, x2: MAP.width - MAP.pad, y1: y(0), y2: y(0) }),
    svg("line", { class: "axis", y1: MAP.pad, y2: MAP.height - MAP.pad, x1: x(0), x2: x(0) }),
    ...nodes,
  );

  $("#map-note").textContent =
    `Dua sumbu ini menangkap ${percent(variance)} varians, jadi jarak hanya perkiraan.`
    + (retrieved.size ? " Lingkaran merah: hasil pencarian terakhir." : "");
  $("#legend").replaceChildren(...clusters.map((label, id) => {
    const dot = el("span", { class: "dot" });
    dot.style.background = CLUSTER_COLORS[id % CLUSTER_COLORS.length];
    return el("li", {}, el("button", {
      type: "button",
      "aria-pressed": String(state.mapCluster === id),
      "data-cluster": id,
      onclick: () => {
        state.mapCluster = state.mapCluster === id ? null : id;
        renderMap();
        $(`[data-cluster="${id}"]`).focus();
      },
    }, dot, label, el("span", { class: "mono" }, String(points.filter((p) => p.cluster_id === id).length))));
  }));
  renderMapDetail(points.find((p) => p.chunk_id === state.mapPoint));
}

function renderMapDetail(point) {
  if (!point) {
    $("#map-detail").replaceChildren(el("p", { class: "quiet" }, "Pilih satu titik untuk membaca isinya."));
    return;
  }
  $("#map-detail").replaceChildren(
    el("p", { class: "source-name" }, `${point.doc_key}, p.${point.page_num}`),
    el("p", { class: "quiet" }, point.cluster_label),
    el("p", { class: "passage", tabindex: 0 }, readable(point.text)),
  );
}

function selectPoint(index) {
  state.mapPoint = state.map.points[index].chunk_id;
  renderMap();
  $(`#map [data-index="${index}"]`).focus({ preventScroll: true });
}

$("#map").addEventListener("click", (event) => {
  const node = event.target.closest(".point");
  if (node) selectPoint(Number(node.dataset.index));
});
$("#map").addEventListener("keydown", (event) => {
  const node = event.target.closest(".point");
  if (!node) return;
  const index = Number(node.dataset.index);
  const count = state.map.points.length;
  const target = {
    Enter: index, " ": index,
    ArrowRight: (index + 1) % count, ArrowDown: (index + 1) % count,
    ArrowLeft: (index - 1 + count) % count, ArrowUp: (index - 1 + count) % count,
  }[event.key];
  if (target === undefined) return;
  event.preventDefault();
  selectPoint(target);
});

/* Lab Evaluasi */

async function loadRuns() {
  try {
    state.batches = (await api("/api/eval/runs")).batches;
    state.batchIndex = 0;
    renderEval();
  } catch (error) {
    notify(error.message);
  }
}

$("#eval-form").addEventListener("submit", (event) => {
  event.preventDefault();
  busy(event.currentTarget.querySelector(".primary"), "Menjalankan benchmark", async () => {
    await api("/api/eval/run", {
      top_k: Number($("#eval-top-k").value),
      ablation: $("#eval-ablation").checked,
    });
    await loadRuns();
  });
});

const runLabel = (run) =>
  `${RETRIEVER_NAMES[run.retriever_type]}${run.lsa_components ? `, LSA ${run.lsa_components}` : ""}`;

function renderEval() {
  const batch = state.batches[state.batchIndex];
  if (!batch) {
    $("#eval-lead").textContent = "Belum ada benchmark. Jalankan yang pertama untuk membandingkan retriever dan strategi chunking.";
    $("#eval-table").replaceChildren();
    $("#history").replaceChildren(el("li", { class: "quiet" }, "Masih kosong."));
    return;
  }
  const best = batch.runs[0];
  $("#eval-lead").textContent =
    `${runLabel(best)} dengan chunking ${best.chunk_strategy} memimpin dengan MRR ${number(best.mrr)}.`;

  const k = batch.top_k;
  const metric = (value, kind) => {
    const fill = el("i", { class: kind });
    fill.style.width = `${value * 100}%`;
    return el("td", { class: "metric" }, el("div", {}, el("span", { class: "bar" }, fill), number(value)));
  };
  const plain = (value) => (value === null
    ? el("td", { class: "unmeasured" }, "belum diukur")
    : el("td", {}, number(value)));
  const headers = ["Retriever", "Chunking", `Recall@${k}`, "MRR", `Precision@${k}`,
    "Ditolak benar", "Keliru tolak", "Groundedness", "Bukti terjawab", "Latensi"];
  $("#eval-table").replaceChildren(el("table", {},
    el("thead", {}, el("tr", {}, ...headers.map((h) => el("th", { scope: "col" }, h)))),
    el("tbody", {}, ...batch.runs.map((run) => el("tr", {},
      el("td", {}, runLabel(run)),
      el("td", {}, run.chunk_strategy),
      metric(run.recall_at_k, "semantic"),
      metric(run.mrr, "bm25"),
      plain(run.precision_at_k),
      plain(run.rejection_rate),
      plain(run.false_refusal_rate),
      plain(run.avg_groundedness),
      plain(run.answer_evidence_recall),
      el("td", {}, `${number(run.avg_latency_ms, 2)} ms`))))));

  const time = new Intl.DateTimeFormat("id-ID", { dateStyle: "medium", timeStyle: "short" });
  $("#history").replaceChildren(...state.batches.slice(0, 8).map((item, index) =>
    el("li", {}, el("button", {
      type: "button",
      "aria-current": index === state.batchIndex ? "true" : undefined,
      onclick: () => { state.batchIndex = index; renderEval(); },
    },
    time.format(new Date(item.created_at)),
    el("span", { class: "mono" }, `K=${item.top_k}, ${item.runs.length} konfigurasi`)))));
}

/* Mulai */

renderEmptyQuery();
fitQuestion();
document.fonts?.ready.then(fitQuestion);
loadStats();
showTab(tabs.find((tab) => `#${tab.id.slice(4)}` === location.hash) ?? tabs[0]);
