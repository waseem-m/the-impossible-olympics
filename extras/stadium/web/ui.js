import { explorer } from "./scores.js";
import { decisions } from "./discovery.mjs";
import { colors, laws, draw, hero } from "./stadium.js";
const $ = (id) => document.getElementById(id);
function tag(t, text, cls) {
  const el = document.createElement(t);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function button(text, fn, cls) {
  const b = tag("button", text, cls);
  b.onclick = fn;
  return b;
}
function options(el, rows, v) {
  el.replaceChildren(...rows.map(([value, key]) => new Option(key, value)));
  if (v != null) el.value = v;
}
function notice(text) {
  $("notice").hidden = false;
  $("notice").textContent = text;
  clearTimeout(notice.timer);
  notice.timer = setTimeout(() => ($("notice").hidden = true), 4500);
}
function dialog(title, ...nodes) {
  $("inside").replaceChildren(tag("h3", title), ...nodes);
  $("dialog").showModal();
  $("inside").scrollTop = 0;
}
async function api(url, p) {
  const r = await fetch(
    url,
    p ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(p) } : {},
  );
  if (!r.ok) throw Error((await r.json()).error || "Unavailable");
  return r.json();
}
const [app, scoreData, saved] = await Promise.all([
    api("/library"),
    api("/performance").catch(() => null),
    api("/favourites").catch(() => null),
  ]),
  byId = new Map(app.roster.map((a) => [a.id, a]));
let favourites = new Set(saved);
if (!saved) notice("Favourites could not be loaded. Reopen Stadium to try again.");
// Feature the original bonus heat without changing video IDs or the guided tour.
const iceRace = app.films.indexOf("Reward hacking on ice");
const events = {
  "biped-running": ["Biped running", 50, 40],
  "biped-hurdles": ["Biped hurdles", 24, 12],
  "cat-running": ["Cat running", 110, 40],
  "cat-hurdles": ["Cat hurdles", 80, 30],
};
const curated = {
  "biped-running": ["Leap", "Switch", "Flux", "Glide"],
  "biped-hurdles": ["Living", "Fast Living", "Mix2-B", "Living2", "Mix2", "Spring", "horizon/wide/1536"],
  "cat-running": ["Blitz", "cat-running 67112-T6", "cat-running 67112-T8", "cat-running 67112-random"],
  "cat-hurdles": ["Vault", "cat-sd1 75204-copy", "finish/seven/1024", "sprint/pace/896"],
};
const stars = [];
for (const [event, names] of Object.entries(curated)) {
  for (const name of names) {
    const a = app.roster
      .filter((a) => a.event === event && a.name === name)
      .sort(
        (a, b) =>
          Number(b.version === "Corrected") - Number(a.version === "Corrected") ||
          b.shows.length - a.shows.length,
      )[0];
    if (a) stars.push(a);
  }
}
stars.push(...app.roster.filter((a) => a.nominee).sort((a, b) => a.name.localeCompare(b.name)));
app.roster.sort(
  (a, b) =>
    Number(!!b.nominee) - Number(!!a.nominee) ||
    Number(b.version === "Corrected") - Number(a.version === "Corrected") ||
    a.name.localeCompare(b.name) ||
    (a.age || 0) - (b.age || 0),
);
const defaultIDs = (e) =>
  stars
    .filter((a) => a.event === e)
    .slice(0, 3)
    .map((a) => a.id);
function title(a) {
  const n = a.name === "horizon/wide/1536" ? "Wide · Horizon" : a.name.replace(/@\d+$/, "");
  return (
    n +
    (a.age && decisions(a) !== null
      ? " · " + (a.age / 1e6).toFixed(3).replace(/0$/, "") + "M"
      : a.age
        ? " · #" + a.age
        : "")
  );
}
let page = "",
  event = "biped-running",
  ids = defaultIDs(event),
  course = null,
  edit = null,
  sequence = 0,
  slot = null,
  rosterView = "stars",
  limit = 36;
let live = null,
  loading = false;
const pages = {
  welcome: "",
  setup: "Live Arena",
  duel: "Beat the Rival",
  trackView: "Race",
  library: "Library",
  tour: "Guided tour",
  films: "Highlights",
  studio: "Population Arena",
};
let releasing = Promise.resolve();
function releaseRace() {
  const old = live;
  if (!old) return;
  live = null;
  clearTimeout(old.timer);
  releasing = old.chain.then(() => api("/race/action", { op: "stop", token: old.token })).catch(() => {});
}
function open(section) {
  if (loading) return;
  if ($("dialog").open) $("dialog").close();
  if (page === "trackView") releaseRace();
  if (page === "studio") $("population").src = "about:blank";
  if (page === "films") $("film").pause();
  page = section;
  for (const id in pages) $(id).hidden = id !== section;
  $("backHome").hidden = !pages[page];
  $("crumb").hidden = !pages[page];
  $("crumb").textContent = pages[page];
  window.scrollTo(0, 0);
  if (page === "setup") {
    if (!$("events").childElementCount) choose(event, true);
    else lineup();
  }
}
function studio(key = "walkernominal", athlete) {
  if (loading) return;
  open("studio");
  const params = new URLSearchParams({ field: key });
  if (athlete) {
    params.set("entry", athlete.id);
    if (athlete.age != null) params.set("age", athlete.age);
  }
  $("population").src = "/studio?" + params;
}
function fullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen().catch(() => notice("Use F11 to enter fullscreen."));
}
function route(name) {
  if (loading) return;
  if (name === "studio") return studio();
  if (name === "library") return library();
  if (name === "films") return movie(iceRace >= 0 ? iceRace : 0);
  open(name);
}
$("home").onclick = $("backHome").onclick = () => route("welcome");
$("full").onclick = fullscreen;
$("libraryNav").onclick = () => route("library");
$("tourNav").onclick = () => route("tour");
$("videoNav").onclick = () => route("films");
$("help").onclick = () => {
  if (live && !live.paused) action("pause");
  dialog(
    "Stadium controls",
    tag("p", "H   Home      •      F   Fullscreen      •      1 / 2 / 3   Choose mode from Home"),
    tag(
      "p",
      "Live Arena — Set fall detection before racing. Space starts or pauses. R retries. Pause to edit distant hurdles. During a run, choose a physics override and restore the schedule at any time.",
    ),
    tag(
      "p",
      "Athletes — Star a checkpoint to save it on this laptop. Choose Favourites in the library or when changing a lane.",
    ),
    tag(
      "p",
      "Population — Space plays. A cycles through training. [ and ] step between ages. V overlays all runners. G adds a ghost. Click a curve point to open its demonstration.",
    ),
    tag("p", "Rival — Space starts, then commits your call. P pauses. R retries the same start."),
    tag("p", "All live races are exhibitions. Recorded races retain their original protocol."),
  );
};
document.querySelectorAll("[data-route]").forEach((b) => (b.onclick = () => route(b.dataset.route)));
$("cap").textContent =
  app.lists.length + " prepared fields  ·  " + app.roster.length.toLocaleString() + " library entries";
$("teaser").textContent = "REPLAY   /   FAST LIVING   +   24 M HURDLES";
hero($("cover")).catch(() => {
  $("teaser").hidden = true;
});

function showStar(btn) {
  const on = favourites.has(btn.dataset.id);
  btn.textContent = on ? "★" : "☆";
  btn.setAttribute("aria-pressed", String(on));
  btn.title = on ? "Remove from favourites" : "Add to favourites";
}
function favouriteButton(a) {
  const btn = button(
    "",
    async () => {
      btn.disabled = true;
      try {
        favourites = new Set(await api("/favourites", { id: a.id, starred: !favourites.has(a.id) }));
        document.querySelectorAll(".favourite").forEach(showStar);
        if (page === "library" && rosterView === "favourites") search();
      } catch {
        notice("Could not save favourites. Check Stadium’s local storage.");
      } finally {
        btn.disabled = false;
      }
    },
    "favourite",
  );
  btn.dataset.id = a.id;
  btn.setAttribute("aria-label", "Favourite " + title(a) + " · " + a.sha.slice(0, 10));
  showStar(btn);
  return btn;
}
function lineup() {
  $("lineup").replaceChildren(
    ...ids.map((id, i) => {
      const a = byId.get(id),
        el = tag("div", undefined, "lane");
      const btn = button(i + 1 + "   " + title(a), () => library(i));
      btn.style.setProperty("--accent", colors[i]);
      btn.append(tag("small", a.version + " · " + a.sha.slice(0, 9) + "   /   change athlete"));
      el.append(btn, favouriteButton(a));
      if (ids.length > 1)
        el.append(
          button("×", () => {
            ids.splice(i, 1);
            lineup();
          }),
        );
      return el;
    }),
  );
  $("addLane").hidden = ids.length >= 3;
}
$("addLane").onclick = () => library(ids.length);
function setFalls(on) {
  $("falls").setAttribute("aria-checked", String(on));
  $("fallState").textContent = on ? "On" : "Off";
  $("raceRules").textContent = on
    ? "First legal finish wins. A fall or hurdle contact disqualifies that lane."
    : "Falls and inverted running are allowed in every lane. Finish lines, time limits and hurdle clearance rules still apply.";
}
setFalls(true);
$("falls").onclick = () => setFalls($("falls").getAttribute("aria-checked") !== "true");
function choose(e, keep = false) {
  event = e;
  if (!keep) ids = defaultIDs(e);
  const [name, line] = events[e];
  const n = $("length").value || 1;
  options(
    $("length"),
    [
      [1, line + " m · Primary"],
      [2, 2 * line + " m · Extended"],
    ],
    n,
  );
  $("events").replaceChildren(
    ...Object.entries(events).map(([k, [v]]) => button(v, () => choose(k), k === e ? "selected" : "")),
  );
  lineup();
  return generate();
}
function settings() {
  const [body, sport] = event.split("-");
  return {
    body,
    sport,
    length: +$("length").value,
    tier: $("tier").value,
    index: $("key").valueAsNumber,
    edit,
  };
}
async function generate() {
  edit = null;
  course = null;
  $("go").disabled = true;
  const seq = ++sequence;
  try {
    const c = await api("/race/course", settings());
    if (seq !== sequence) return;
    course = c;
    builder();
    preview();
    $("go").disabled = false;
    return c;
  } catch (e) {
    if (seq === sequence) notice(e.message);
  }
}
function lawsEditor(box, rows, bar, locked = false) {
  const line = tag("div", undefined, "line");
  const labels = bar
    ? ["#", "Position · m", "Height · cm"]
    : ["#", "From · m", "To · m", "Effect", "Factor", ""];
  labels.forEach((s, i) => line.append(tag(i ? "small" : "span", s)));
  box.replaceChildren(line);
  rows.forEach((values, i) => {
    const row = tag("div", undefined, "line");
    row.append(tag("span", String(i + 1)));
    values.forEach((v, j) => {
      const select = !bar && j === 2,
        inp = tag(select ? "select" : "input");
      if (select)
        options(
          inp,
          [
            [1, laws[1]],
            [2, laws[2]],
            [3, "Low drive"],
          ],
          v,
        );
      else {
        inp.type = "number";
        inp.step = bar && j === 1 ? "1" : "0.01";
        inp.value = +v.toFixed(6);
      }
      inp.setAttribute("aria-label", labels[j + 1] + " " + (i + 1));
      inp.onchange = () => {
        values[j] = +inp.value;
        if (!locked) {
          edit = rows;
          preview();
        }
      };
      row.append(inp);
    });
    if (!bar)
      row.append(
        button("×", () => {
          rows.splice(i, 1);
          edit = rows;
          builder();
          preview();
        }),
      );
    box.append(row);
  });
}
const fullTrack = [
  ["gravityOnly", 1, 0.25],
  ["iceOnly", 2, 0.18],
  ["motorOnly", 3, 0.35],
];
for (const [id, law, factor] of fullTrack) {
  $(id).onclick = () => {
    if (!course || course.bars) return;
    edit = [[0, course.line, law, factor]];
    builder();
    preview();
  };
}
function builder() {
  const bar = !!course.bars;
  const rows = edit || structuredClone(course.bars || course.zones);
  lawsEditor($("builder"), rows, bar);
  $("newZone").hidden = bar || rows.length >= 8;
  $("fullTrack").hidden = bar;
  $("newZone").onclick = () => {
    const a = rows.length ? rows.at(-1)[1] + 0.5 : course.line * 0.15;
    if (a + course.line * 0.05 > course.line) return notice("Shorten the last zone to make room.");
    rows.push([a, Math.min(course.line, a + course.line * 0.1), 2, 0.18]);
    edit = rows;
    builder();
    preview();
  };
  $("rule").textContent = bar
    ? "Keep at least 3 m between hurdles and 2 m before the finish. Height range 10–" +
      (course.body === "cat" ? 46 : 38) +
      " cm."
    : "Each zone must cover at least 5% without overlapping. Factor 1 is normal. Low motor drive weakens " +
      (course.body === "cat" ? "the rear motors." : "the left leg.");
}
function preview() {
  if (!course) return;
  const rows = edit || course.bars || course.zones;
  if (!course.bars) {
    const [start, end, effect] = rows.length === 1 ? rows[0] : [];
    for (const [id, law] of fullTrack) {
      const active = start === 0 && end === course.line && effect === law;
      $(id).classList.toggle("selected", active);
      $(id).setAttribute("aria-pressed", String(active));
    }
  }
  const c = $("preview").getContext("2d"),
    s = 840 / course.line;
  c.textAlign = "left";
  c.clearRect(0, 0, 900, 150);
  c.fillStyle = "#295071";
  c.fillRect(30, 98, 840, 3);
  for (const [x, y, k] of rows) {
    if (course.bars) {
      c.fillStyle = "#ff9566";
      c.fillRect(x * s + 26, 98 - y * 1.95, 8, y * 1.95);
    } else {
      c.fillStyle = ["", "#a091ff", "#60dbfb", "#fe906e"][k];
      c.fillRect(x * s + 30, 45, (y - x) * s, 52);
    }
  }
  c.fillStyle = "#d8ebf6";
  c.font = "bold 22px Race";
  c.fillText("0 m", 24, 132);
  c.textAlign = "right";
  c.fillText(course.line + " m", 875, 132);
  c.textAlign = "left";
  $("conditions").textContent =
    course.line + " m   /   " + course.cap + " s limit" + (edit ? "   /   Custom" : "");
}
$("length").onchange = $("tier").onchange = $("key").onchange = $("reset").onclick = generate;
$("random").onclick = () => {
  $("key").value = Math.floor(Math.random() * 10000);
  generate();
};
function library(i = null) {
  slot = i;
  rosterView = "stars";
  limit = 36;
  $("find").value = "";
  $("version").value = "";
  $("wide").value = "";
  $("filter").value = i === null ? "" : event;
  $("filter").disabled = i !== null;
  $("libraryTitle").textContent = i === null ? "Athlete library" : "Select lane " + (i + 1);
  discovery.enter(
    i === null
      ? null
      : { event, distance: $("length").value === "2" ? "extended" : "primary", tier: $("tier").value },
  );
  open("library");
  search();
}
function info(a) {
  const play = button(
    slot !== null ? "Choose for lane " + (slot + 1) : "Set up live race",
    () => use(a),
    "primary",
  );
  const lines = [
    tag("p", events[a.event][0] + " · " + a.version + " history"),
    tag(
      "p",
      "Method  /  " +
        a.method +
        "   •   seed " +
        (a.seed ?? "unlisted") +
        "   •   " +
        a.schema +
        (a.clock ? " · " + a.clock + " commands" : ""),
    ),
    tag("p", "Parent  /  " + (a.parent || "No parent listed")),
    tag("small", "SHA-256  " + a.sha),
    tag("p", "Live exhibitions use the fall setting in Setup. Recorded fields keep their original rules."),
    play,
    favouriteButton(a),
  ];
  const additional = [];
  if (a.confirmed && Object.keys(a.confirmed).length) {
    additional.push(tag("h3", "Critic III · Independent confirmation"));
    for (const [line, table] of Object.entries(a.confirmed)) {
      for (const tier of ["ordinary", "hard"]) {
        const q = table[tier];
        if (!q) continue;
        additional.push(
          tag(
            "p",
            line +
              " m · " +
              tier +
              " · " +
              q.won +
              "/" +
              q.n +
              " legal finishes · " +
              (q.speed == null ? "No finisher speed" : q.speed.toFixed(2) + " m/s among finishers") +
              (q.pace != null && q.joint >= 20
                ? " · " + (100 * q.pace).toFixed(1) + "% vs parent (" + q.joint + " joint)"
                : ""),
          ),
        );
      }
    }
  }
  if (a.shows.length) {
    const fields = tag("select");
    options(
      fields,
      a.shows.map((k) => [k, app.lists.find((f) => f.key === k).title]),
    );
    if (discovery.shown()) {
      const n = $("distance").value === "extended" ? 2 : 1;
      const preferred = "width" + n + $("difficulty").value;
      if (a.shows.includes(preferred)) fields.value = preferred;
    }
    const group = tag("div", undefined, "row");
    group.append(
      fields,
      button("Open recorded field", () => studio(fields.value, a)),
    );
    lines.push(group);
  }
  dialog(title(a), ...lines, ...discovery.details(a), ...additional);
}
function use(a) {
  if (slot === null) {
    event = a.event;
    ids = [a.id];
    if (discovery.shown()) {
      // Carry over a single distance and tier, never a private scenario key.
      $("length").value = $("distance").value === "extended" ? "2" : "1";
      $("tier").value = $("difficulty").value === "all" ? "ordinary" : $("difficulty").value;
    }
    choose(event, true);
  } else ids[slot] = a.id;
  slot = null;
  open("setup");
}
function search() {
  const text = $("find").value.toLowerCase().trim(),
    e = $("filter").value,
    w = $("wide").value,
    v = $("version").value;
  for (const id of ["stars", "all", "favourites"]) {
    $(id).classList.toggle("selected", rosterView === id);
    $(id).setAttribute("aria-pressed", String(rosterView === id));
  }
  const matched = (rosterView === "stars" ? stars : app.roster).filter(
    (a) =>
      (rosterView !== "favourites" || favourites.has(a.id)) &&
      (!e || a.event === e) &&
      (!v || a.version === v) &&
      (!w || a.width == w) &&
      (!text ||
        [a.name, ...a.aliases, a.age, a.seed, a.method, a.sha, a.parent, a.group]
          .join(" ")
          .toLowerCase()
          .includes(text)),
  );
  const rows = discovery.filter(matched);
  $("emptyFavourites").hidden = rosterView !== "favourites" || discovery.shown() || rows.length > 0;
  $("emptyFavourites").textContent = favourites.size
    ? "No favourites match this event and these filters."
    : "Star an athlete in All compatible or the starting lineup to see it here.";
  if (!discovery.shown()) $("number").textContent = rows.length === 1 ? "1 entry" : rows.length + " entries";
  $("results").replaceChildren(
    ...rows.slice(0, limit).map((row) => {
      const a = row.a;
      const el = tag("div"),
        controls = tag("div", undefined, "row");
      controls.append(
        button("Details", () => info(a)),
        button(slot === null ? "Race ↗" : "Choose", () => use(a), "primary"),
        favouriteButton(a),
      );
      el.append(
        tag("b", events[a.event][0].toUpperCase()),
        tag("h3", title(a)),
        tag(
          "small",
          a.version +
            " · " +
            a.sha.slice(0, 10) +
            " · " +
            a.shows.length +
            " fields" +
            (a.nominee ? " · III nominee" : ""),
        ),
        tag("p", (a.width ? "Critic " + a.width + "  /  " : "") + a.method + (a.seed ? " · " + a.seed : "")),
        ...(row.rows ? [discovery.card(row)] : []),
        controls,
      );
      return el;
    }),
  );
  $("more").hidden = rows.length <= limit;
}
const discovery = explorer({
  data: scoreData,
  tag,
  options,
  events,
  refresh: () => {
    limit = 36;
    search();
  },
  expand: () => {
    if (rosterView === "stars") rosterView = "all";
    limit = 36;
    search();
  },
});
options($("filter"), [["", "All events"], ...Object.entries(events).map(([k, v]) => [k, v[0]])]);
$("find").oninput = () => {
  if ($("find").value && rosterView === "stars") rosterView = "all";
  limit = 36;
  search();
};
for (const sel of ["filter", "version", "wide"])
  $(sel).onchange = () => {
    if ($("wide").value && rosterView === "stars") rosterView = "all";
    limit = 36;
    search();
  };
for (const id of ["stars", "all", "favourites"]) {
  $(id).onclick = () => {
    rosterView = id;
    if (id === "stars") {
      $("find").value = "";
      $("wide").value = "";
    }
    limit = 36;
    search();
  };
}
$("more").onclick = () => {
  limit += 36;
  search();
};
$("leaveLibrary").onclick = () => open(slot === null ? "welcome" : "setup");
window.addEventListener("message", async (e) => {
  if (e.origin !== location.origin || e.source !== $("population").contentWindow || page !== "studio") return;
  if (e.data.key === "h") open("welcome");
  if (e.data.key === "f") fullscreen();
  const a = byId.get(e.data.use),
    c = e.data.course;
  if (!a || !c) return;
  ids = [a.id];
  $("length").value = c.line === events[a.event][1] ? 1 : 2;
  const exhibition = c.key - 1722500000;
  $("key").value = exhibition >= 0 && exhibition < 10000 ? exhibition : 0;
  $("tier").value = ["ordinary", "nominal", "hard"].includes(c.tier) ? c.tier : "ordinary";
  open("setup");
  const selected = await choose(a.event, true);
  if (!selected || course !== selected || page !== "setup") return;
  if (c.tier === "spacing" || (c.bars && JSON.stringify(course.bars) !== JSON.stringify(c.bars))) {
    edit = structuredClone(c.bars);
    builder();
    preview();
  }
  notice("Checkpoint selected. Check fall detection and the exhibition start before racing.");
});
options(
  $("seed"),
  Array.from({ length: 12 }, (_, i) => [7101 + i, "PPO · " + (7101 + i)]),
);
$("shuffle").onclick = () => ($("rivalKey").value = 374014 + Math.floor(Math.random() * 986));
function movie(i) {
  open("films");
  $("film").src = "/video/" + i;
  $("filmTitle").textContent = i === iceRace ? "Atlas vs Blitz and Jolt" : app.films[i];
  const menu = app.films.map((v, k) => button(v, () => movie(k), i === k ? "selected" : ""));
  if (iceRace >= 0) {
    const [bonus] = menu.splice(iceRace, 1);
    bonus.replaceChildren("Atlas wins upside down", tag("small", app.films[iceRace]));
    menu.unshift(bonus);
  }
  $("movies").replaceChildren(...menu);
}
const stops = [
  [
    "Learning to walk",
    "How does the survival reward change a walker’s gait? Press A to follow training from initialization.",
    () => studio(),
  ],
  [
    "Changing the laws of physics",
    "Compare Leap, Switch and Flux. Switch to ice as the race unfolds.",
    () => {
      choose("biped-running");
      route("setup");
    },
  ],
  [
    "One hurdle changes everything",
    "Predict the winner before moving the middle hurdle from 11.75 to 13, 13.5 and 13.75 metres.",
    () => studio("gap11.75"),
  ],
  [
    "The athlete and its teacher",
    "Can a previous checkpoint restore a skill? Watch the historical comeback film.",
    () => movie(1),
  ],
  [
    "Does a better critic matter?",
    "Compare critic widths over training. Click any learning-curve point to see that checkpoint.",
    () => studio("width2hard"),
  ],
  [
    "Human versus PPO",
    "Ask the audience when to weaken Relay. Retry the same challenge with Switch.",
    () => route("duel"),
  ],
];
$("stops").replaceChildren(
  ...stops.map(([name, tip, fn], i) => {
    const el = button("", fn);
    el.append(
      tag("b", "0" + (i + 1) + " / " + ["REPLAY", "LIVE", "REPLAY", "VIDEO", "REPLAY", "LIVE"][i]),
      tag("h3", name),
      tag("p", tip),
      tag("span", "Open   ↗"),
    );
    return el;
  }),
);

async function start(spec) {
  if (loading) return;
  loading = true;
  const btn = spec.mode === "rival" ? $("challenge") : $("go"),
    label = btn.textContent;
  btn.textContent = "Loading policies…";
  btn.disabled = true;
  try {
    releaseRace();
    await releasing;
    const out = await api("/race/start", spec);
    loading = false;
    open("trackView");
    const rival = spec.mode === "rival";
    live = {
      spec,
      rival,
      token: out.token,
      manual: [],
      initialBars: out.course.bars,
      frames: [out.frame],
      frame: out.frame,
      paused: true,
      zoom: 1,
      auto: true,
      rate: 1,
      c: out.course,
      names: rival ? ["Audience", "PPO rival"] : spec.ids.map((id) => title(byId.get(id))),
      chain: Promise.resolve(),
    };
    $("caption").textContent = rival
      ? (spec.runner === "all" ? "Switch" : "Relay") + "   /   Timing challenge"
      : out.course.line + " m · " + events[event][0];
    raceBadge(live);
    $("speed").value = 1;
    $("speed").disabled = rival;
    options($("camera"), [["-1", "Follow field"], ...live.names.map((v, i) => [i, v])]);
    $("camera").disabled = rival;
    $("scrub").hidden = true;
    $("replay").hidden = $("clean").hidden = true;
    $("play").textContent = "Start  ·  Space";
    $("play").disabled = false;
    interventions();
    render();
  } catch (e) {
    loading = false;
    if (page === "trackView") open(spec.mode === "rival" ? "duel" : "setup");
    notice(e.message);
  } finally {
    loading = false;
    btn.textContent = label;
    btn.disabled = false;
  }
}
$("go").onclick = () => {
  if (course)
    start({
      ...settings(),
      ids: [...ids],
      mode: "live",
      fall_detection: $("falls").getAttribute("aria-checked") === "true",
    });
  else notice("Check the start and course first.");
};
$("challenge").onclick = () =>
  start({
    mode: "rival",
    runner: $("runner").value,
    seed: +$("seed").value,
    key: $("rivalKey").valueAsNumber,
  });
function raceBadge(l) {
  const off = !l.rival && l.c.fall_detection === false;
  $("badge").classList.toggle("practice", off);
  $("badge").textContent =
    (l.replaying ? "REPLAY" : "LIVE") +
    "   /   " +
    (l.rival ? "ORIGINAL 20 S GAME" : off ? "FALL DETECTION OFF" : "CORRECTED EXHIBITION");
}
function interventions() {
  const div = $("intervene");
  div.replaceChildren();
  const l = live;
  if (l.replaying) {
    div.append(tag("small", "REPLAY   /   Same recorded race. Use the timeline to review the outcome."));
    return;
  }
  if (l.rival) {
    const call = button("Make the call   ·   Space", () => action("call"), "primary");
    call.id = "call";
    div.append(call, tag("small", "One call between 1 and 9 s. The shorter distance wins."));
    return;
  }
  if (l.c.bars) {
    div.append(
      button("Edit upcoming hurdles", async () => {
        if (!l.paused) await action("pause");
        if (live !== l || l.frame.done) return;
        const box = tag("div"),
          bars = structuredClone(l.c.bars);
        lawsEditor(box, bars, true, true);
        const warning = tag("p", "Only hurdles more than 3 m ahead of every active runner can change.");
        dialog(
          "Edit distant hurdles",
          warning,
          box,
          button(
            "Apply layout",
            async () => {
              if (await action("edit", { change: { bars } }, warning)) $("dialog").close();
            },
            "primary",
          ),
        );
      }),
      tag("small", "Edits pause the race. Contact ends the lane."),
    );
    return;
  }
  const strength = tag("input"),
    value = tag("small");
  Object.assign(strength, { type: "range", min: 20, max: 100, value: 35 });
  strength.setAttribute("aria-label", "Intervention strength");
  strength.oninput = () => (value.textContent = strength.value + "%");
  strength.oninput();
  div.append(
    tag("small", "Override all lanes"),
    ...laws.map((name, law) =>
      button(name, () => {
        action("edit", { change: { law, strength: law ? +strength.value / 100 : 1 } });
      }),
    ),
    strength,
    value,
    button("Restore schedule", () => action("edit", { change: { law: -1, strength: 1 } })),
  );
}
function action(op, extra = {}, warning = null) {
  const l = live;
  if (!l || l.replaying) return;
  const fn = async () => {
    if (live !== l || l.replaying) return;
    try {
      const result = await api("/race/action", { op, token: l.token, ...extra });
      if (live !== l) return;
      const f = result.frame;
      if (f.ms !== l.frame.ms || op === "call" || op === "edit") {
        f.bars = result.course.bars;
        f.change = result.manual.at(-1);
        l.frames.push(f);
      }
      l.frame = f;
      l.paused = result.paused;
      l.c = result.course;
      l.manual = result.manual;
      if (f.done) {
        l.paused = true;
        clearTimeout(l.timer);
      }
      render();
      return true;
    } catch (e) {
      if (warning) warning.textContent = e.message;
      else notice(e.message);
      if (op === "tick") l.paused = true;
      return false;
    }
  };
  return (l.chain = l.chain.then(fn, fn));
}
async function poll(l) {
  if (!l || l !== live || l.paused || l.replaying || l.frame.done) return;
  await action("tick");
  if (l === live && !l.paused) l.timer = setTimeout(() => poll(l), l.c.body === "cat" ? 29 : 14);
}
async function toggle() {
  const l = live;
  if (!l) return;
  if (l.replaying) {
    if (l.pos >= l.frames.length - 1) l.pos = 0;
    l.paused = !l.paused;
    render();
    if (!l.paused) playTape(l);
    return;
  }
  if (l.frame.done) return replay();
  clearTimeout(l.timer);
  await action(l.paused ? "play" : "pause");
  if (!l.paused) poll(l);
}
async function replay() {
  const l = live;
  if (!l || !l.frame.done) return;
  if (l.rival && !l.reviewed) {
    $("play").disabled = true;
    try {
      const review = await api("/race/action", { op: "review", token: l.token });
      if (live !== l) return;
      if (review.history) l.frames = review.history;
      l.reviewed = true;
    } catch (e) {
      notice(e.message);
      return;
    } finally {
      if (live === l) $("play").disabled = false;
    }
  }
  l.replaying = true;
  l.paused = true;
  l.pos = 0;
  $("seek").max = l.frames.length - 1;
  $("scrub").hidden = false;
  $("speed").disabled = false;
  raceBadge(l);
  $("replay").hidden = true;
  interventions();
  toggle();
}
function playTape(l) {
  const from = l.frames[l.pos].ms,
    start = performance.now(),
    id = (l.playID = Symbol());
  function loop() {
    if (l !== live || l.paused || l.playID !== id) return;
    const t = from + (performance.now() - start) * Number($("speed").value);
    while (l.pos < l.frames.length - 1 && l.frames[l.pos + 1].ms <= t) l.pos++;
    l.paused = l.pos === l.frames.length - 1;
    render();
    if (!l.paused) requestAnimationFrame(loop);
  }
  loop();
}
function render() {
  if (!live) return;
  const l = live,
    f = l.replaying ? l.frames[l.pos] : l.frame,
    c = l.c;
  if (l.replaying) $("seek").value = l.pos;
  const r = l.rival;
  const cam = $("camera");
  cam.disabled = r && f.open;
  draw(
    $("scene"),
    f,
    { ...c, bars: l.replaying ? f.bars || l.initialBars || c.bars : c.bars },
    r && f.open ? -1 : Number(cam.value),
    l.zoom,
    r,
  );
  $("clock").textContent = (f.ms / 1000).toFixed(3) + " s";
  $("play").textContent =
    !l.replaying && f.done ? "Replay" : l.paused ? (f.ms ? "Resume" : "Start  ·  Space") : "Pause";
  $("board").replaceChildren(
    ...f.lanes.map((a, i) => {
      const box = tag("div", i + 1 + "   " + l.names[i].slice(0, 38), "strip");
      box.style.setProperty("--c", colors[i]);
      const x = a.result,
        done =
          x &&
          (r
            ? x.failure
              ? "Fell"
              : "Bell"
            : x.finish
              ? "Finish  " + x.time.toFixed(3) + " s"
              : x.failure.replaceAll("_", " "));
      const timing = r
        ? a.call == null
          ? "Waiting"
          : "Call " +
            (a.call / 1000).toFixed(1) +
            " s  ·  " +
            (a.ms < a.call + 2000 ? "Warning" : a.law ? "Weak leg" : "Recovered")
        : c.bars
          ? (x ? x.prefix + " legal" : a.passed + " passed") + "/" + c.bars.length
          : laws[a.law];
      box.append(
        tag(
          "small",
          (x ? x.metres : a.x).toFixed(2) + " m  ·  " + (done || a.v.toFixed(2) + " m/s") + "  ·  " + timing,
        ),
      );
      return box;
    }),
  );
  $("mini").replaceChildren(
    ...f.lanes.map((a, i) => {
      const dot = tag("i");
      dot.style.left = Math.min(100, Math.max(0, (r ? a.ms / 20000 : a.x / c.line) * 100)) + "%";
      dot.style.background = colors[i];
      return dot;
    }),
  );
  if (!l.replaying) {
    $("intervene").hidden = f.done;
    $("replay").hidden = true;
    $("clean").hidden = !f.done || !l.manual.length;
    if (r) {
      $("call").disabled = l.paused || !f.open;
      $("call").textContent = f.open ? "Make the call   ·   Space" : "Call locked";
    }
  } else $("intervene").hidden = false;
  let wording = "";
  if (f.done) {
    if (r) {
      const dist = f.lanes.map((a) => a.result.metres.toFixed(3) + " m").join(" vs ");
      wording =
        (f.winner === "tie" ? "Tie" : f.winner === "audience" ? "Audience wins" : "PPO wins") +
        "  ·  " +
        dist;
    } else {
      const wins = f.lanes
        .map((a, i) => [a.result.time, i])
        .filter(([t]) => t != null)
        .sort((a, b) => a[0] - b[0]);
      wording = wins.length
        ? (wins[0][0] === wins[1]?.[0] ? "Tie" : l.names[wins[0][1]] + " wins") +
          "  ·  " +
          wins[0][0].toFixed(3) +
          " s"
        : "No legal finish";
    }
  } else if (r)
    wording = l.replaying
      ? "Both calls shown · original timing game"
      : f.open
        ? "Press Space during the race to make your call"
        : f.target
          ? "Call locked at " + (f.target / 1000).toFixed(1) + " s"
          : "Decision window closed";
  else {
    const j = (l.replaying ? f.change : l.manual.at(-1))?.change;
    wording =
      (j?.law >= 0
        ? "Override  ·  " + laws[j.law] + " " + Math.round(j.strength * 100) + "%"
        : c.tier + "  ·  start " + (c.key - 1722500000)) +
      "   /   " +
      c.cap +
      " s limit";
  }
  $("message").textContent = wording;
}
$("play").onclick = toggle;
$("replay").onclick = replay;
$("retry").onclick = () => start(live.spec);
$("configure").onclick = () => open(live.rival ? "duel" : "setup");
$("clean").onclick = () => start(live.spec);
$("camera").onchange = render;
$("zoomIn").onclick = () => {
  live.zoom = Math.min(2.2, live.zoom * 1.25);
  render();
};
$("zoomOut").onclick = () => {
  live.zoom = Math.max(0.3, live.zoom / 1.25);
  render();
};
$("speed").onchange = () => {
  if (live.replaying) {
    if (!live.paused) playTape(live);
  } else action("rate", { rate: +$("speed").value });
};
$("seek").oninput = () => {
  live.paused = true;
  live.pos = +$("seek").value;
  render();
};
window.addEventListener("resize", render);
document.addEventListener("visibilitychange", () => {
  if (document.hidden && live && !live.paused) toggle();
});
window.addEventListener("keydown", (e) => {
  if (
    e.repeat ||
    e.target.matches("input,select,textarea") ||
    $("dialog").open ||
    e.altKey ||
    e.ctrlKey ||
    e.metaKey
  )
    return;
  const k = e.key.toLowerCase();
  if (k === "h") route("welcome");
  else if (k === "f") fullscreen();
  else if (page === "welcome" && ["1", "2", "3"].includes(k)) route(["setup", "studio", "duel"][+k - 1]);
  else if (live) {
    if (k === " ") {
      if (live.rival && !live.replaying && !live.paused) {
        if (live.frame.open) action("call");
      } else toggle();
    } else if (k === "p") toggle();
    else if (k === "r") $("retry").click();
    else if (k === "escape") live.paused ? $("configure").click() : toggle();
    else if (live.replaying && ["arrowright", "arrowleft"].includes(k)) {
      $("seek").value = live.pos + (k === "arrowright" ? 1 : -1);
      $("seek").oninput();
    } else return;
  } else if (k === "escape") route("welcome");
  else return;
  e.preventDefault();
});
open("welcome");
options($("length"), [
  [1, "Primary"],
  [2, "Extended"],
]);
