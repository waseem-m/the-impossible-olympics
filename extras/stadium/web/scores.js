import { panels, tiers, label, rank, decisions } from "./discovery.mjs";

const $ = (id) => document.getElementById(id);
const pct = (n) => (100 * n).toFixed(1) + "%";
const speed = (n) => (n == null ? "—" : n.toFixed(3));
const inputs = ["minRate", "minSpeed", "minProgress", "minAge", "maxAge"];
const numeric = (id) => ($(id).value === "" ? null : $(id).valueAsNumber);
const limits = (id) => (numeric(id) === null ? null : Math.round(numeric(id) * 1e6));
const presetButtons = document.querySelectorAll("[data-preset]");
const recorded = "Independent · Critic III · recorded field";
const panelKey = () => ($("panel").value === "recorded" ? "III" : $("panel").value);
const shown = () => !$("scores").hidden;
const frontier = () => $("frontier").getAttribute("aria-pressed") === "true";
function setFrontier(on) {
  $("frontier").setAttribute("aria-pressed", String(on));
}
function note(text) {
  $("emptyScores").hidden = !text;
  $("emptyScores").textContent = text;
}
function mark(button = null) {
  presetButtons.forEach((b) => b.classList.toggle("selected", b === button));
}
function clear() {
  for (const id of inputs) $(id).value = "";
  $("sort").value = "rate";
  setFrontier(false);
  mark();
}

export function explorer({ data, tag, options, events, refresh, expand }) {
  let activeEvent = null,
    requested = null;
  const available = {};
  function configure() {
    const name = $("filter").value;
    activeEvent = name;
    if (!available[name]) {
      const line = events[name][1];
      available[name] = Object.entries(panels).filter(([k]) =>
        Object.values(data.tables).some((t) => t[k]?.[line]),
      );
    }
    if (name === "biped-hurdles" && available[name][0][0] === "III")
      available[name].unshift(["recorded", recorded]);
    const standard = available[name][0][0];
    options($("panel"), available[name], standard);
    setConditions(true);
  }
  function setConditions(reset = false) {
    const line = events[activeEvent][1];
    const distance = $("distance"),
      difficulty = $("difficulty");
    const primaryOnly = ["fixed-dev", "fixed-validation"].includes($("panel").value);
    let lengths = [["primary", line + " m · Primary"]];
    if (!primaryOnly) lengths.push(["extended", line * 2 + " m · Extended"], ["both", "Both distances"]);
    const conditions = tiers.filter((t) => !primaryOnly || t !== "hard").map((t) => [t, label(t)]);
    conditions.push(["all", primaryOnly ? "Ordinary + nominal" : "All three tiers"]);
    const d = reset ? requested?.distance : distance.value;
    const t = reset ? requested?.tier : difficulty.value;
    options(distance, lengths, lengths.some((row) => row[0] === d) ? d : "primary");
    options(difficulty, conditions, conditions.some((row) => row[0] === t) ? t : "ordinary");
    mark();
  }
  function visibility(on) {
    $("scores").hidden = !on;
    $("performance").setAttribute("aria-expanded", String(on));
    $("performance").textContent = on ? "Performance ▴" : "Performance ▾";
    $("filter").options[0].disabled = on;
  }
  function showFor(name) {
    visibility(true);
    $("filter").value = name;
    if (activeEvent !== name) {
      clear();
      configure();
    }
    expand();
  }
  function enter(lane) {
    note("");
    requested = lane;
    if (lane && activeEvent === lane.event && shown()) {
      showFor(lane.event);
    } else {
      visibility(false);
      activeEvent = null;
    }
  }
  $("performance").onclick = () => {
    if (!data) {
      note("No verified score index for this library. Refresh with ./play --index and reopen Stadium.");
      return;
    }
    if (shown()) {
      visibility(false);
      refresh();
    } else {
      showFor($("filter").value || "biped-hurdles");
    }
  };
  $("filter").addEventListener("change", () => {
    if (shown()) {
      clear();
      requested = null;
      configure();
    }
  });
  $("panel").onchange = () => {
    setConditions();
    refresh();
  };
  for (const id of ["distance", "difficulty", "sort"]) {
    $(id).onchange = () => {
      mark();
      refresh();
    };
  }
  for (const id of inputs)
    $(id).oninput = () => {
      mark();
      refresh();
    };
  $("frontier").onclick = () => {
    setFrontier(!frontier());
    refresh();
  };
  $("resetScores").onclick = () => {
    clear();
    setConditions(true);
    refresh();
  };
  for (const btn of presetButtons)
    btn.onclick = () => {
      const preset = btn.dataset.preset;
      const floor = $("minRate").value;
      $("sort").value = ["fast", "both"].includes(preset) ? "speed" : "rate";
      if (preset === "both" && !floor) $("minRate").value = "80";
      if (preset === "robust") $("difficulty").value = "all";
      setFrontier(false);
      mark(btn);
      refresh();
    };

  function filter(athletes) {
    note("");
    if (!shown()) return athletes.map((a) => ({ a }));
    const panel = panelKey(),
      line = events[activeEvent][1];
    const distances =
      $("distance").value === "both"
        ? [line, 2 * line]
        : [$("distance").value === "primary" ? line : 2 * line];
    const choice = $("difficulty");
    const conditions =
      choice.value === "all"
        ? Array.from(choice.options)
            .slice(0, -1)
            .map((t) => t.value)
        : [choice.value];
    const multi = distances.length * conditions.length > 1;
    const from = limits("minAge"),
      to = limits("maxAge");
    $("rankNote").textContent = [
      panel === "supplement"
        ? "Descriptive only · verified supplementary panel."
        : "Corrected evaluations · descriptive order only.",
      multi
        ? "Each course must qualify. Ranking uses the lowest value of each metric."
        : "Speed covers legal finishes only.",
      frontier() ? "Frontier within these filters." : "One row per deployment.",
      "Budgets count this training stage only.",
    ].join(" ");
    if (inputs.some((id) => !$(id).validity.valid) || (from !== null && to !== null && from > to)) {
      note(
        "Check the ranges. Use percentages from 0 to 100 and set the minimum budget no higher than the maximum.",
      );
      $("number").textContent = "Invalid range";
      return [];
    }
    const query = {
      event: activeEvent,
      panel,
      recorded: $("panel").value === "recorded",
      distances,
      conditions,
      from,
      to,
      frontier: frontier(),
      sort: $("sort").value,
      rate: numeric("minRate"),
      speed: numeric("minSpeed"),
      progress: numeric("minProgress"),
    };
    const { result, measured, missing, unpriced } = rank(athletes, data, query);
    $("number").textContent = result.length + " of " + measured + " measured policies";
    const absent = [];
    if (missing) absent.push(missing + " entries lack complete scores");
    if (unpriced) absent.push(unpriced + " lack a decision count");
    if (absent.length) $("rankNote").textContent += " " + absent.join(" · ") + ".";
    if (!result.length)
      note(
        !measured
          ? "No complete matches. Try another evaluation, distance or roster."
          : "No policy meets these filters. Lower a threshold or reset. Speed and frontier searches require legal finishes.",
      );
    return result;
  }

  function card(score) {
    const div = tag("div", undefined, "scoreCard");
    const stats = tag("div", undefined, "stats");
    const multi = score.rows.length > 1;
    for (const [name, value] of [
      ["Completion", pct(score.rate)],
      ["Finisher m/s", speed(score.speed)],
      ["Progress", pct(score.progress)],
    ]) {
      const item = tag("div");
      item.append(tag("small", (multi ? "Min " : "") + name), tag("strong", value));
      stats.append(item);
    }
    div.append(stats);
    for (const r of score.rows) {
      const row = tag("div", undefined, "scoreRow");
      row.append(
        tag("span", r.metres + " m · " + label(r.tier)),
        tag("span", r.won + "/" + r.n + " finished" + (multi ? " · " + speed(r.speed) + " m/s" : "")),
      );
      div.append(row);
    }
    const name = $("panel").value === "recorded" ? recorded : panels[panelKey()];
    div.append(tag("small", name + (score.rows.some((r) => r.reference) ? " · reference" : "")));
    return div;
  }
  function details(a) {
    if (!data) return [];
    const table = data.tables[data.links[a.id]];
    const budget = decisions(a);
    const heading = tag("h3", "Evaluation results");
    const age = tag(
      "p",
      budget === null
        ? "Stage decisions unavailable"
        : budget.toLocaleString() + " decisions in this training stage",
    );
    if (!table) return [heading, age, tag("p", "No compatible verified results in this snapshot.")];
    const result = [
      heading,
      age,
      tag(
        "p",
        "Corrected evaluations · " +
          data.asOf +
          " (Israel). Completion and progress include failures. Speed is the mean over legal finishes. Each panel has its own scenarios.",
      ),
    ];
    const active = shown() && table[panelKey()] ? panelKey() : Object.keys(panels).find((k) => table[k]);
    for (const [key, title] of Object.entries(panels)) {
      if (!table[key]) continue;
      const section = tag("details", undefined, "evidence");
      section.open = key === active;
      section.append(tag("summary", title));
      const grid = tag("table");
      const tr = grid.createTHead().insertRow();
      for (const h of ["Course", "Legal", "Rate", "m/s", "Progress"]) tr.append(tag("th", h));
      const tbody = grid.createTBody();
      for (const [m, group] of Object.entries(table[key]))
        for (const t of tiers) {
          const r = group[t];
          if (!r) continue;
          const row = tbody.insertRow();
          for (const v of [
            m + " m · " + label(t),
            r.won + "/" + r.n,
            pct(r.won / r.n),
            speed(r.speed),
            pct(r.progress),
          ])
            row.insertCell().textContent = v;
        }
      section.append(grid);
      const ref = Object.entries(table[key])
        .filter(([, g]) => g.ordinary?.reference)
        .map(([m]) => m + " m");
      if (ref.length)
        section.append(tag("small", "Comparison only at " + ref.join(" and ") + ". No promotion claim."));
      if (key === "supplement")
        section.append(
          tag(
            "small",
            "Supplementary matched evaluation · fixed-distance-v2 · presentation-v1. Descriptive only.",
          ),
        );
      result.push(section);
    }
    return result;
  }
  return { enter, filter, card, details, shown };
}
