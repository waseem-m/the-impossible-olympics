import { $, palette, gold, ice, Field, graphics, decode, clamp } from "./render.js";
import { Chart, ageLabel, metrics, chartModel, choice, groupBy, mean } from "./plot.js";
import { builder, modal, details, guide } from "./present.js";

const list = (selector) => [...document.querySelectorAll(selector)];
const uniq = (xs) => Array.from(new Set(xs));
const recommended = { evo: "walkernominal", lab: "gap11.75", crit: "width1ordinary" };
const gaps = ["gap11.75", "gap13.0", "gap13.5", "gap13.75"];
const url = new URL(location.href);
async function api(path, params) {
  if (window.portable) return window.portable(path, params);
  const r = await fetch(
    "/api/" + path,
    params === undefined
      ? {}
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params) },
  );
  if (!r.ok) throw Error((await r.json().catch(() => ({}))).error || "Unavailable replay");
  return r.json();
}
const cache = new Map();
let bytes = 0;
async function tapes(rows, valid = () => true) {
  const jobs = uniq(rows.filter((r) => r.status === "ready").map((r) => r.job)),
    loaded = new Map();
  const add = (key, v) => {
    if (!cache.has(key)) {
      cache.set(key, v);
      bytes += v.values.byteLength;
    }
    loaded.set(key, v);
  };
  let todo = jobs.filter((k) => !cache.has(k));
  for (let k of jobs) if (cache.has(k)) add(k, cache.get(k));
  const worker = async () => {
    while (todo.length && valid()) {
      const keys = todo.splice(0, 28),
        a = await api("pack", keys);
      a.forEach((v, i) => add(keys[i], decode(v)));
    }
  };
  await Promise.all([worker(), worker(), worker()]);
  while (bytes > 200 * 1024 * 1024) {
    const [key, v] = cache.entries().next().value;
    cache.delete(key);
    bytes -= v.values.byteLength;
  }
  return loaded;
}
let catalog,
  evidence,
  playlist,
  mode = "evo",
  ages = [],
  index = 0,
  rows = [],
  current,
  field,
  focus = [];
let ticket = 0,
  auto = false,
  playing = false,
  t = 0,
  last = 0,
  hold = 0,
  dirty = true,
  split = false,
  chapter = -1,
  watching,
  focusHistory = [],
  waiting = false;
const chart = new Chart(activate);
const visible = (id, v) => {
  $(id).hidden = !v;
};
function message(text) {
  $("load").textContent = text;
  visible("load", !!text);
}
function error(e) {
  console.error(e);
  pause();
  message("Race unavailable · " + e.message + "  /  Choose another field or refresh.");
}
function busy() {
  return $("load").hidden === false;
}
function play(v) {
  playing = v;
  $("play").textContent = v ? "Ⅱ" : "▶";
  last = 0;
  hold = 0;
  dirty = true;
}
function automation(v) {
  auto = v;
  $("auto").classList.toggle("active", v);
  $("auto").textContent = v ? "Ⅱ Stop sequence" : "▶ All ages";
  hold = 0;
}
function pause() {
  automation(false);
  play(false);
}
function toggle() {
  if (!field || busy()) return;
  if (playing || auto) {
    pause();
    return;
  }
  if (t >= field.end) t = 0;
  play(true);
}
function seek(value) {
  pause();
  if (!field) return;
  t = clamp(value, 0, field.end);
  dirty = true;
}
function timeString(t) {
  return t.toFixed(2) + " s";
}
const age = () => ages[index];
const selectedMode = () => mode === "crit" && $("sample").value !== "fixed";
const isTraining = () => ages.length > 1 && !selectedMode();
const parentName = (p) => (p === "Fast" ? "Fast Living" : p);
function label(r) {
  if (r.width) return parentName(r.parent) + " · " + r.width + " / " + String(r.seed).slice(-1);
  if (r.group === "memory") return r.method + " " + r.seed;
  const name = r.name
    .replace("memory.", "")
    .replace("biped-living ", "Living ")
    .replace(/@\d+$/, "")
    .replace(/-[0-9a-f]{10,}$/, "");
  return name.length > 17 ? name.slice(0, 16) + "…" : name;
}
function fieldName(r) {
  return (
    label(r) +
    (r.width ? " · seed " + r.seed : "") +
    (r.age != null && r.group !== "frozen" ? " · " + r.age.toLocaleString() : "") +
    (playlist.repeated ? " · reset " + r.course.key : "")
  );
}
function updateURL() {
  if (window.portable) return;
  const link = new URL(location.href);
  link.searchParams.set("field", playlist.key);
  if (isTraining()) link.searchParams.set("age", age());
  else link.searchParams.delete("age");
  history.replaceState(null, "", link);
}
function filters() {
  const c = mode === "crit",
    fam = $("parent").value,
    study = $("study").value;

  rows = playlist.members.filter(
    (r) => !c || ((!fam || r.parent === fam) && !(study !== "III" && r.study === "III")
         && !(study === "I" && r.age > 12582912)),
  );
  if (c && fam) rows.push(...playlist.members.filter((r) => ["Mix2B", "Living"].includes(r.id)));
  ages = playlist.history
    ? uniq(rows.filter((r) => !c || r.width).map((r) => r.age)).sort((a, b) => a - b)
    : [];
  index = clamp(index, 0, Math.max(0, ages.length - 1));
  visible("training", isTraining());
  $("age").max = Math.max(0, ages.length - 1);
  visible("critics", c);
  visible("panel", c);
  visible("split", c || !!playlist.history);
  $("previous").disabled = !playlist.history;
  visible("gaps", !!playlist.spot);
  list("#gaps button").forEach((b) => b.classList.toggle("active", b.dataset.key === playlist.key));
  $("sample")
    .querySelectorAll("option")
    .forEach((o) => (o.disabled = ["selected","nominees","qualified","deployment"].includes(o.value) && !evidence.selection[study]));
  if ($("sample").selectedOptions[0].disabled) $("sample").value = "fixed";
  visible("training", isTraining());
  if (c && $("panel").value === "confirm" && !evidence[study + "1"]) $("panel").value = "validation";
  $("panel").querySelector("[value=confirm]").disabled = !evidence[study + "1"];
  $("study").options[1].disabled = !playlist.members.some((r) => r.study === "III");
  if (c && study === "III" && !selectedMode()) {
    const agesByCareer = groupBy(
      rows.filter((r) => r.width),
      (r) => r.career,
    );
    ages = ages.filter((a) => [...agesByCareer.values()].every((series) => series.some((r) => r.age === a)));
    rows = rows.filter((r) => !r.width || ages.includes(r.age));
    index = clamp(index, 0, Math.max(0, ages.length - 1));
    $("age").max = Math.max(0, ages.length - 1);
    visible("training", isTraining());
  }
  measures();
}
function measures() {
  const opt =
    mode === "crit" && $("panel").value !== "race"
      ? [
          "rate",
          "speed",
          "progress",
          "pace",
          "frontier",
          ...($("panel").value === "confirm"
            ? []
            : ["loss", "auc", "drawdown", "late", "rmse", "bias", "explained_variance", "actor_delta_l2"]),
        ]
      : ["progress", "rate", "speed", "metres", "time"];
  choice(
    $("measure"),
    opt.map((v) => [v, metrics[v]]),
    $("measure").value,
  );
}
function candidates(a = age()) {
  if (mode === "crit") {
    const v = $("sample").value;
    if (v === "frozen") return rows.filter((r) => !r.width);
    if (v !== "fixed") {
      const chosen = evidence.selection[$("study").value]?.[v] || [];
      return rows.filter((r) => chosen.includes(r.id));
    }
    return rows.filter((r) => r.width && r.age === a);
  }
  return ages.length ? rows.filter((r) => r.age === a) : rows;
}
function ghosts(items) {
  if (!$("previous").classList.contains("active")) return [];
  if (mode === "crit") {
    return rows.filter((r) => !r.width && items.some((v) => v.width && v.parent === r.id));
  }
  return index > 0 ? candidates(ages[index - 1]) : [];
}
function classification(items) {
  let kind = $("group").value;
  if (kind === "auto" && playlist.history === "memory" && uniq(items.map((r) => r.method)).length === 1)
    kind = "seed";
  if (kind === "auto")
    kind = items.some((r) => r.width)
      ? "width"
      : items.length < 4
        ? "name"
        : playlist.repeated
          ? "parent"
          : "method";
  let key = (r) => String((kind === "width" && !r.width ? r.name : r[kind]) ?? r.group);
  let labels = uniq(items.map(key)).sort((a, b) =>
    kind === "age" || kind === "width" ? Number(a) - Number(b) : 0,
  );
  const many = labels.length > 3;
  return (r) => {
    let i = labels.indexOf(key(r));
    if (i === -1) i = 0;
    let b = many ? Math.min(2, Math.floor((i * 3) / labels.length)) : i;
    let title = key(r);
    if (many && kind === "method" && playlist.history === "memory") {
      b = ["direct", "progressive"].includes(r.method) ? 0 : ["plain", "review"].includes(r.method) ? 1 : 2;
      title = ["Direct + progressive", "Plain + review", "Coach + recent + late"][b];
    } else if (many) {
      const set = labels.filter((x, j) => Math.floor((j * 3) / labels.length) === b);
      title =
        kind === "age"
          ? ageLabel(+set[0]) + "–" + ageLabel(+set.at(-1))
          : set.length === 1
            ? set[0]
            : "Band " + (b + 1) + " · " + set.length + " groups";
    } else if (kind === "width" && r.width) title = "Critic " + r.width;
    else if (kind === "age") title = ageLabel(r.age);
    else if (kind === "name") title = label(r);
    let hue = palette[b];
    if (kind === "width" && r.width) hue = palette[[64, 128, 256].indexOf(r.width)];
    if (playlist.history === "cats" && kind === "name")
      hue = palette[["Blitz", "Atlas", "Jolt"].indexOf(r.name)];
    return { b, title, hue };
  };
}
function setBands() {
  if (!field) return;
  const grouping = classification(field.main),
    bands = [],
    colors = [],
    counts = [];
  for (const a of field.list) {
    const g = grouping(a);
    if (a.ghost) {
      const buddy = field.main.find((r) => r.career === a.career || r.parent === a.id);
      a.band = buddy ? grouping(buddy).b : g.b;
      a.hue = "#ffffff";
    } else {
      a.band = g.b;
      a.hue = g.hue;
      bands[g.b] = g.title;
      colors[g.b] = g.hue;
      counts[g.b] = (counts[g.b] || 0) + 1;
    }
    a.rgb = [1, 3, 5].map((i) => parseInt(a.hue.slice(i, i + 2), 16) / 255);
  }
  field.bands = bands;
  field.colors = colors;
  $("legend").replaceChildren(
    ...bands.map((title, i) => {
      const node = document.createElement("span");
      node.style.color = colors[i];
      node.textContent = "●  " + title + "  ·  " + counts[i];
      return node;
    }),
  );
  dirty = true;
}
function pin(uids, follow = true) {
  focus = uniq(uids).slice(-3);
  focusHistory = focus.map((k) => field.main.find((r) => r.uid === k)?.career).filter(Boolean);
  $("pick").value = focus.at(-1) || field.main[0]?.uid;
  if (follow) $("camera").value = "follow";
  dirty = true;
  drawChart();
  describe();
}
function activate(p, overlap) {
  // Every hit resolves to a specific member, never an adjacent age or a higher-scoring neighbour.
  const candidates = uniq(overlap.flatMap((pt) => pt.ids || [pt.r]));
  function load(r) {
    pause();
    if (mode === "crit" && r.group === "frozen") {
      $("sample").value = "frozen";
      filters();
    } else if (ages.length) {
      $("sample").value = "fixed";
      filters();
      index = ages.indexOf(r.age);
    }
    return show({ pick: r.uid, run: true }).catch(error);
  }
  if (candidates.length === 1) return load(candidates[0]);
  // Coincident points and seed means expose the individual choices. The first click
  // immediately loads the matching field. Selecting a member pins it without a new simulation.
  const ids = candidates;
  load(p.r).then(() => {
    if (ids.length > 1) {
      $("hint").textContent = "Shared point · choose a run to highlight ";
      const menu = document.createElement("select");
      choice(
        menu,
        ids.map((r) => [r.uid, fieldName(r)]),
        p.r.uid,
      );
      menu.onchange = () => load(ids.find((r) => r.uid === menu.value));
      $("hint").append(menu);
    }
  });
}
function drawChart() {
  if (!field || !current || $("below").hidden) return;
  const stage = mode === "crit" ? $("panel").value : "race",
    kind = $("measure").value;
  const n = field.course.line === 48 ? 2 : 1;
  const key = (stage === "confirm" ? $("study").value : stage) + n;
  let graphRows = rows;
  if (mode === "crit" && stage === "race") graphRows = selectedMode() ? current : rows.filter((r) => r.width);
  if (stage === "confirm")
    graphRows = selectedMode()
      ? current
      : rows.filter((r) => [12582912, 25165824].includes(r.age) || !r.width);
  const band = classification(graphRows);
  const model = chartModel({
    field,
    rows: graphRows,
    ages: selectedMode() && stage === "race" ? [] : ages,
    table: evidence[key],
    diagnostics: evidence.diagnostics,
    kind,
    mode,
    stage,
    split,
    band,
  });
  chart.draw(model, selectedMode() ? null : age(), focus);
  const diag = ["bias", "rmse", "explained_variance", "actor_delta_l2"].includes(kind);
  $("graphTitle").textContent = diag
    ? "Training probes"
    : stage === "confirm"
      ? "Sealed · " + $("study").value
      : stage === "race"
        ? "Exhibition"
        : "Learning curve";
  $("hint").textContent = $("hide").checked
    ? "Outcomes hidden until reveal."
    : (diag
        ? "Saved critic probes · shared across race lengths. "
        : stage === "race"
          ? "Illustrative replay sample. "
          : stage === "confirm"
            ? "Independent, locked entrants only. "
            : split
              ? "Individual seeds. "
              : "Mean across available seeds · bars show range. ") +
      (kind === "frontier"
        ? "Right = faster · up = more finishes. "
        : kind === "late"
          ? "Last 4 available rates per seed, including the parent in the first window. "
        : ["auc", "drawdown", "loss"].includes(kind)
          ? "Each seed starts at its frozen parent. "
        : kind === "pace"
          ? "Gaps require 3 seeds with ≥20 joint finishes each. "
          : !model.simple
            ? "X = continuation or training decisions. "
            : "X = field order. ") +
      "Click a point to replay.";
  $("chart").style.visibility = $("hide").checked ? "hidden" : "visible";
  $("split").textContent = split ? "Means" : "Seeds";
}
function describe() {
  if (!field) return;
  const a = field.main.find((r) => focus.at(-1) === r.uid) || field.main[0],
    all = field.main;
  const seeds = uniq(all.map((r) => r.seed).filter(Number.isInteger)),
    policies = uniq(all.map((r) => r.identity));
  $("population").textContent = all.length + " entries · " + policies.length + " policy IDs";
  const careers = uniq(all.map((r) => r.career)).length;
  const starts = uniq(all.map((r) => r.course.key)).length;
  let msg =
    careers +
    " careers · " +
    (seeds.length ? seeds.length + " training seed" + (seeds.length === 1 ? "" : "s") : "archived seeds") +
    " · " +
    starts +
    " start" +
    (starts === 1 ? "" : "s");
  if (playlist.repeated) msg += " · matched resets";
  if (playlist.history === "walker") msg += " · shared initialization, survival rewards 1 and 3";
  if (playlist.history === "cats") msg += " · shared initialization";
  if (playlist.history === "memory") msg += " · shared weights at age zero within each seed";
  if (playlist.history === "original") msg += " · original 12.8 s policy clock";
  if (mode === "crit")
    msg +=
      " · " +
      ($("sample").value === "frozen"
        ? "frozen references"
        : selectedMode()
          ? "validation picks"
          : "continuation budget") +
      " · shared ancestry";
  if (mode === "crit" && !selectedMode() && ages.length < evidence.grid.length)
    msg += " · " + ages.length + " / " + evidence.grid.length + " matched ages available";
  const avail = field.main.filter((r) => r.finish);
  if (!$("hide").checked) {
    msg +=
      " • " +
      avail.length +
      "/" +
      all.length +
      " finished" +
      (avail.length
        ? " · " + mean(avail.map((a) => a.course.line / a.time)).toFixed(2) + " m/s among finishers"
        : "");
    if (playlist.spot)
      msg += " • Archive " + field.main.map((r) => r.name + " " + r.archive.join("/")).join(" / ");
  }
  $("summary").textContent = msg;
  $("foot").textContent =
    (playlist.archive ? "Archived protocol · " : playlist.custom ? "Custom course · " : "") +
    (a ? fieldName(a) + " · " + a.sha.slice(0, 10) : "") +
    (playlist.history === "walker" ? " · historical picks at rounds 832 and 1,280" : "");
  $("status").textContent =
    "MuJoCo   /   50 Hz replay   /   " +
    graphics() +
    "   /   " +
    field.course.line +
    " m   /   " +
    field.course.cap +
    " s cap   /   " +
    field.course.tier;
  $("results").disabled = $("hide").checked;
}
function redraw() {
  if (!field || busy()) return;
  const opts = {
    stack: $("stack").classList.contains("active"),
    camera: $("camera").value,
    focus,
    opacity: +$("opacity").value / 100,
    fails: $("fails").checked,
    trails: $("trails").checked,
    density: $("density").checked,
    blind: $("hide").checked,
    title: playlist.spot
      ? "The spacing reversal"
      : playlist.history === "walker"
        ? "Learning to walk"
        : playlist.history === "cats"
          ? "Three training paths"
          : mode === "crit"
            ? "Critic capacity"
            : field.course.body + " " + field.course.sport,
    sub:
      (playlist.spot
        ? "MIDDLE BAR  /  " + playlist.spot.toFixed(2) + " m"
        : isTraining() || (mode === "crit" && !selectedMode())
          ? age().toLocaleString() + " DECISIONS"
          : mode === "crit"
            ? $("sample").selectedOptions[0].text
            : field.main.length + " ENTRIES") +
      "    •    " +
      field.course.line +
      " m",
    bands: field.bands,
    bandColors: field.colors,
  };
  field.draw(t, opts);
  $("clock").textContent = timeString(t);
  $("seek").value = t;
  dirty = false;
}
async function show({ pick, run = false, keep = false } = {}) {
  const my = ++ticket;
  waiting = true;
  play(false);
  let items = candidates(),
    previous = ghosts(items);
  if (!items.length) {
    message("These checkpoints are awaiting a completed study selection.");
    return;
  }
  const need = [...items, ...previous];
  if (need.some((r) => r.status !== "ready")) {
    const failed = need.filter((r) => r.status === "failed").length;
    message(
      failed
        ? failed + " missing replays. This field is unavailable."
        : "Preparing this field · " +
            need.filter((r) => r.status === "ready").length +
            " / " +
            need.length +
            " ready. You can choose another race.",
    );
    if (!failed) monitor();
    return;
  }
  if (need.some((r) => !cache.has(r.job))) message("Loading " + need.length + " synchronized trajectories…");
  const decoded = await tapes(need);
  if (my !== ticket) return;
  const racers = need.map((r, i) => {
    const tape = decoded.get(r.job);
    if (!playlist.archive && tape.identity !== r.identity) throw Error("Mismatched policy identity");
    return { ...tape, ...r, label: label(r), ghost: i >= items.length };
  });
  const courses = uniq(
    racers.map((a) => JSON.stringify([a.course.bars, a.course.zones, a.course.line, a.course.cap])),
  );
  for (const group of groupBy(racers, (r) => r.course.key).values()) {
    if (uniq(group.map((a) => a.start + a.physics)).length !== 1) throw Error("Unequal starting conditions");
  }
  if (courses.length !== 1) throw Error("Mismatched courses");
  current = items;
  field = new Field(racers);
  if (!$("opacity").dataset.touched)
    $("opacity").value = items.length < 35 ? 61 : items.length < 150 ? 37 : 23;
  t = keep ? Math.min(t, field.end) : 0;
  $("seek").max = field.end;
  $("duration").textContent = timeString(field.end);
  $("age").value = index;
  $("step").textContent = isTraining() ? index + 1 + " / " + ages.length + " · " + ageLabel(age()) : "";
  if (pick) focusHistory = [items.find((r) => r.uid === pick)?.career];
  const highlighted = focusHistory
    .map((career) => items.find((a) => a.career === career)?.uid)
    .filter(Boolean);
  focus = pick ? [pick] : highlighted;
  choice(
    $("pick"),
    items.map((r) => [r.uid, fieldName(r)]),
    focus.at(-1),
  );
  setBands();
  message("");
  waiting = false;
  describe();
  drawChart();
  updateURL();
  redraw();
  play(run);
  if (isTraining()) {
    const ahead = candidates(ages[index + 1] ?? ages[0]);
    // Give the next race first access. Warm all graph points for timelines
    // that fit comfortably in the bounded decoded cache, including the Academy.
    const estimate = rows.reduce((n, r) => n + (2 + 50 * (r.elapsed || 0)) * 33 * 4, 0);
    const preload = estimate < 145 * 1024 * 1024 ? [...ahead, ...rows] : ahead;
    setTimeout(() => {
      if (ticket === my) tapes(preload, () => ticket === my).catch(console.warn);
    }, 75);
  }
}
function monitor() {
  clearTimeout(watching);
  const token = ticket;
  watching = setTimeout(async () => {
    if (token !== ticket) return;
    try {
      await refresh();
      if (token === ticket) await openRace(playlist.key, { idx: index, stay: true });
    } catch (e) {
      error(e);
    }
  }, 12000);
}
function setMenu(m, key) {
  const options = catalog.lists
    .filter((q) => q.mode === m)
    .sort((a, b) => Number(!!a.archive) - Number(!!b.archive) || Number(!a.ready) - Number(!b.ready));
  choice(
    $("race"),
    options.map((q) => [q.key, q.title + (q.ready === q.size ? "" : "  (" + q.ready + "/" + q.size + ")")]),
    key,
  );
  list("[data-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
}
async function openRace(key, { idx, stay = false } = {}) {
  const my = ++ticket;
  pause();
  clearTimeout(watching);
  message("Opening race…");
  const doc = await api("field/" + key);
  if (my !== ticket) return;
  playlist = doc;
  mode = doc.mode;
  setMenu(mode, key);
  playlist.members.forEach((m, j) => (m.uid = m.id + ":" + j));
  if (!stay) {
    split = mode === "crit";
    focus = [];
    focusHistory = [];
    $("camera").value = "auto";
    $("group").value = "auto";
    $("previous").classList.remove("active");
    $("sample").value = "fixed";
    $("parent").value = "";
    $("study").value = evidence.selection.III ? "III" : evidence.selection.II || !evidence.selection.I ? "II" : "I";
    $("panel").value = "dev";
    $("measure").value = mode === "crit" ? "rate" : "progress";
  }
  filters();
  index = idx ?? (mode === "crit" ? Math.max(0, ages.indexOf(12582912)) : 0);
  if (!stay && url.searchParams.get("field") === key && url.searchParams.has("age")) {
    index = Math.max(0, ages.indexOf(+url.searchParams.get("age")));
    url.searchParams.delete("age");
  }

  if (isTraining() && !stay && !candidates().every((a) => a.status === "ready")) {
    const next = ages.findIndex(
      (a) => candidates(a).length && candidates(a).every((r) => r.status === "ready"),
    );
    if (next >= 0) index = next;
  }
  await show();
}
async function refresh() {
  [catalog, evidence] = await Promise.all([api("catalog"), api("evidence")]);
  const q = catalog.counts;
  if (catalog.cutoff) {
    const ms = 1000 * catalog.cutoff - Date.now();
    const playback = () => {
      visible("custom", false);
      $("queue").textContent = "Prepared replays only";
    };
    if (catalog.offline || ms <= 0) {
      playback();
      if (playlist) setMenu(mode, playlist.key);
      return;
    }
    clearTimeout(refresh.expiry);
    if (ms < 2147483647) refresh.expiry = setTimeout(playback, ms);
  }
  $("queue").textContent =
    (q.ready || 0).toLocaleString() +
    " cached · " +
    ((q.busy || 0) + (q.pending || 0)) +
    " queued" +
    (q.failed ? " · " + q.failed + " failed" : "");
  if (playlist) setMenu(mode, playlist.key);
}
function selectMode(m) {
  const key = recommended[m],
    opts = catalog.lists.filter((q) => q.mode === m);
  const loaded = (q) => q.ready === q.size;
  openRace(opts.find((q) => q.key === key && loaded(q))?.key || opts.find(loaded)?.key || key).catch(error);
}
function change(j) {
  pause();
  index = clamp(j, 0, ages.length - 1);
  show({ keep: $("format").value === "freeze" }).catch(error);
}
function runAll() {
  if (!isTraining() || busy()) return;
  if (auto) {
    pause();
    return;
  }
  automation(true);
  if (index === ages.length - 1 || t >= field.end) index = 0;
  const frozen = $("format").value === "freeze";
  show({ run: !frozen, keep: frozen }).catch(error);
}
function tick(now) {
  if (field && !waiting && !busy()) {
    const dt = last ? (now - last) / 1000 : 0;
    const single = $("format").value === "freeze" && auto;
    const end =
      auto && $("format").value === "cut" ? Math.min(field.end, Math.max(0.5, +$("slice").value)) : field.end;
    if (playing && !single) {
      t = Math.min(end, t + dt * parseFloat($("speed").value));
      dirty = true;
    }
    if (auto && (single || t >= end)) {
      if (!hold) hold = now;
      if (now - hold > (single ? 950 : 650)) {
        hold = 0;
        if (index + 1 >= ages.length && !$("loop").checked) pause();
        else {
          index = (index + 1) % ages.length;
          show({ run: !single, keep: single }).catch(error);
        }
      }
    } else if (playing && t >= end) play(false);
    if (dirty) redraw();
  }
  last = now;
  requestAnimationFrame(tick);
}
const chapters = [
  [
    "walkernominal",
    "Learning to walk",
    "Random initialization. What happens when the survival bonus triples?",
  ],
  [
    "catsordinary",
    "Three training paths",
    "Shared start, different practice. Follow an athlete through the physics changes.",
  ],
  [
    "memAcademy",
    "A field of learners",
    "Seven methods, sixteen paired seeds. Press V for a single shared lane.",
  ],
  ...gaps.map((k, i) => [
    k,
    "Predict the winner",
    "Middle hurdle at " + [11.75, 13, 13.5, 13.75][i] + " m. Reveal the results after the race.",
  ]),
  ["biped-running-1-hard", "Changing physics", "The same patches affect the athletes at different times."],
  [
    "width2hard",
    "Critic capacity",
    "The actor runs. The critic shaped its training. Compare at equal budgets.",
  ],
  ["width1ordinary", "The final field", "Compare validation choices and the completion–speed frontier."],
];
function blind(v) {
  $("hide").checked = v;
  visible("reveal", v);
  dirty = true;
  describe();
  drawChart();
}
async function chapterAt(i) {
  if (i >= chapters.length) {
    chapter = -1;
    visible("story", false);
    blind(false);
    return;
  }
  chapter = i;
  visible("story", true);
  const [key, title, body] = chapters[i];
  $("hide").checked = gaps.includes(key);
  $("story").querySelector("strong").textContent = title;
  $("story").querySelector("span").textContent = body;
  await openRace(key);
  blind(gaps.includes(key));
  if (busy()) return;
  if (i <= 2) {
    $("format").value = "cut";
    $("slice").value = i === 2 ? 4 : 2;
    $("speed").value = "4×";
    runAll();
  } else if (i === chapters.length - 1) {
    $("measure").value = "frontier";
    $("panel").value = "validation";
    $("sample").value = "selected";
    filters();
    await show();
  } else {
    $("speed").value = "1×";
    if (!playlist.spot) play(true);
  }
}
function wire() {
  // Keep race time faithful even when rendering drops a frame. A hidden tab
  // resumes at its last pose rather than skipping the rest of a demonstration.
  document.addEventListener("visibilitychange", () => {
    last = 0;
  });
  if (window.portable) {
    visible("custom", false);
    visible("refresh", false);
  }
  list("[data-mode]").forEach((b) => (b.onclick = () => selectMode(b.dataset.mode)));
  $("race").onchange = (e) => openRace(e.target.value).catch(error);
  for (const k of gaps) {
    let b = document.createElement("button");
    b.textContent = Number(k.slice(3)).toFixed(2) + " m";
    b.dataset.key = k;
    b.onclick = () => openRace(k).catch(error);
    $("gaps").append(b);
  }
  for (let id of ["parent", "study", "sample"]) {
    $(id).onchange = () => {
      pause();
      const a = age();
      filters();
      index = Math.max(0, ages.indexOf(a));
      show().catch(error);
    };
  }
  $("panel").onchange = () => {
    measures();
    drawChart();
  };
  $("measure").onchange = drawChart;
  $("split").onclick = () => {
    split = !split;
    drawChart();
  };
  $("play").onclick = toggle;
  $("rewind").onclick = () => seek(0);
  $("seek").oninput = (e) => seek(+e.target.value);
  $("age").oninput = (e) => change(+e.target.value);
  $("next").onclick = () => change(index + 1);
  $("prev").onclick = () => change(index - 1);
  $("auto").onclick = runAll;
  $("format").onchange = () => {
    pause();
    visible("seconds", $("format").value === "cut");
  };
  $("format").onchange();
  $("stack").onclick = () => {
    $("stack").classList.toggle("active");
    dirty = true;
  };
  $("previous").onclick = () => {
    if (!$("previous").disabled) {
      $("previous").classList.toggle("active");
      show({ keep: true, run: playing }).catch(error);
    }
  };
  $("front").onclick = (e) => {
    if (!field) return;
    visible("options", false);
    const a = field.hit((e.offsetX * 1920) / e.target.clientWidth, (e.offsetY * 1920) / e.target.clientWidth);
    if (a) pin(e.shiftKey ? [...focus, a.uid] : [a.uid]);
    else toggle();
  };
  $("pin").onclick = () => pin([...focus, $("pick").value]);
  $("clear").onclick = () => {
    $("camera").value = "auto";
    pin([], false);
  };
  $("photo").onclick = () => {
    if (!field || waiting) return;
    const pinned =
      field.main.find((a) => focus.includes(a.uid)) ||
      field.main.find((a) => a.failure === "contact") ||
      field.main[0];
    pin([pinned.uid]);
    seek(Math.max(0, pinned.elapsed - 1.35));
    $("speed").value = "0.25×";
    play(true);
  };
  for (let id of ["camera", "opacity", "density", "trails", "fails"]) $(id).oninput = () => (dirty = true);
  $("opacity").addEventListener("input", () => ($("opacity").dataset.touched = "1"));
  $("group").onchange = () => {
    setBands();
    drawChart();
  };
  $("hide").onchange = () => blind($("hide").checked);
  $("reveal").onclick = () => blind(false);
  $("tune").onclick = () => ($("options").hidden = !$("options").hidden);
  $("clean").onclick = () => {
    document.body.classList.toggle("cinema");
    dirty = true;
    drawChart();
  };
  $("full").onclick = () =>
    document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  $("results").onclick = () => {
    pause();
    details(field.main, playlist, rows, evidence, mode);
  };
  $("refresh").onclick = async () => {
    const key = playlist.key;
    await refresh();
    await openRace(key, { idx: index, stay: true });
  };
  $("help").onclick = () => {
    pause();
    guide();
  };
  $("director").onclick = () => chapterAt(0).catch(error);
  $("nextStory").onclick = () => chapterAt(chapter + 1).catch(error);
  $("exitStory").onclick = () => chapterAt(chapters.length);
  $("custom").onclick = () => {
    pause();
    builder({
      api,
      catalog,
      field,
      playlist,
      ready: async (key) => {
        await refresh();
        await openRace(key);
      },
    }).catch(error);
  };
  addEventListener("keydown", (e) => {
    if (
      document.querySelector("dialog[open]") ||
      e.altKey ||
      e.ctrlKey ||
      e.metaKey ||
      e.target.matches("input[type=number],textarea")
    )
      return;
    const k = e.key.toLowerCase();
    const map = {
      " ": toggle,
      a: runAll,
      arrowleft: () => seek(t - 0.5),
      arrowright: () => seek(t + 0.5),
      "[": () => isTraining() && change(index - 1),
      "]": () => isTraining() && change(index + 1),
      r: () => seek(0),
      v: () => $("stack").click(),
      f: () => $("full").click(),
      g: () => $("previous").click(),
      c: () => $("clean").click(),
      1: () => selectMode("evo"),
      2: () => selectMode("lab"),
      3: () => selectMode("crit"),
      escape: () => {
        document.body.classList.remove("cinema");
        visible("options", false);
        dirty = true;
      },
    };
    if (map[k]) {
      e.preventDefault();
      map[k]();
    }
  });
  addEventListener("resize", () => {
    dirty = true;
    drawChart();
  });
}
async function start() {
  wire();
  requestAnimationFrame(tick);
  await refresh();
  const fieldKey = url.searchParams.get("field");
  if (evidence.corrected) {
    document.title = "Corrected Population Arena · v2";
    document.querySelector(".brand small").textContent = "CORRECTED ARENA · V2";
    for (const id of ["director","help"]) visible(id,false);
    list("[data-mode]").forEach(el => el.hidden = !catalog.lists.some(q=>q.mode===el.dataset.mode));
    $("study").add(new Option("I","I"));
    $("sample").querySelector("[value=selected]").textContent = "Registered pick / seed";
    $("sample").querySelector("[value=nominees]").textContent = "Registered width nominee · descriptive";
    $("sample").add(new Option("Validation-qualified nominees","deployment"));
    $("sample").add(new Option("Eligible or parent · distinct policies","qualified"));
  }
  if (fieldKey && catalog.lists.some((q) => q.key === fieldKey)) await openRace(fieldKey);
  else if (evidence.corrected) await openRace(catalog.lists.find(q=>q.key==="width1ordinary")?.key || catalog.lists[0].key);
  else if (catalog.lists.some((q) => q.mode === "evo" && q.ready === q.size)) selectMode("evo");
  else await openRace("archive-biped-hurdles-primary-1722500000");
  document.fonts.ready.then(() => {
    dirty = true;
    drawChart();
  });
  // Refresh availability in the menu only. No automatic changes to a playing field.
  setInterval(async () => {
    if (!window.portable && !document.hidden && !playing && !auto && !busy()) {
      try {
        const before = catalog.version;
        await refresh();
        if (catalog.version !== before)
          $("status").textContent = "New checkpoint data available · refresh library to load";
      } catch (e) {
        $("queue").textContent = "Offline · current field retained";
      }
    }
  }, 90000);
}
start().catch(error);
