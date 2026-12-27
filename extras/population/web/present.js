import { $ } from "./render.js";
import { choice, groupBy, mean, ageLabel } from "./plot.js";
export function modal(title, subtitle) {
  const el = $("modal").querySelector("article");
  el.replaceChildren();
  for (const [tag, txt] of [
    ["h1", title],
    ["p", subtitle],
  ]) {
    const a = document.createElement(tag);
    a.textContent = txt;
    el.append(a);
  }
  $("modal").showModal();
  return el;
}
function table(el, columns, rows) {
  const grid = document.createElement("table");
  const tr = (r, head) => {
    let row = document.createElement("tr");
    for (let v of r) {
      let cell = document.createElement(head ? "th" : "td");
      cell.textContent = v;
      row.append(cell);
    }
    grid.append(row);
  };
  tr(columns, true);
  rows.forEach((r) => tr(r, false));
  el.append(grid);
}
function note(el, str) {
  const p = document.createElement("p");
  p.textContent = str;
  el.append(p);
}
const pct = (x) => (x == null ? "—" : (x * 100).toFixed(1) + "%");
export function details(list, playlist, rows, evidence, mode) {
  const course = list[0].course;
  const el = modal(
    playlist.title,
    "Replay outcomes include all attempts. DNF means a fall, collision, missed clearance or timeout. Time and pace apply to finishers only.",
  );
  const xs = list.map((a) => Math.min(1, a.metres / a.course.line)).sort((a, b) => a - b);
  const quantile = (p) => {
    const i = p * (xs.length - 1),
      j = Math.floor(i);
    return xs[j] + (i - j) * (xs[Math.ceil(i)] - xs[j]);
  };
  note(
    el,
    "Progress • median " +
      pct(quantile(0.5)) +
      " · lower tenth " +
      pct(quantile(0.1)) +
      " • " +
      [...groupBy(list, (a) => a.failure || "finished")]
        .map(([k, v]) => k.replaceAll("_", " ") + " " + v.length)
        .join(" · "),
  );
  if (course.zones)
    note(
      el,
      "Zones • " +
        (course.zones
          .map(
            ([a, b, w, v]) =>
              a.toFixed(1) +
              "–" +
              b.toFixed(1) +
              " m · " +
              ["", "gravity", "friction", "drive"][w] +
              " " +
              pct(v),
          )
          .join(" / ") || "Earth throughout"),
    );
  else note(el, "Obstacles • " + course.bars.map(([a, h]) => a.toFixed(2) + " m / " + h + " cm").join(" · "));
  if (playlist.spot)
    note(
      el,
      "Diagnostic key 1908000000. The two adjacent gaps change together. The 24 archived starts vary height order. The replay is one example.",
    );
  if (mode === "crit") {
    const stage = $("panel").value === "confirm" ? $("study").value : $("panel").value;
    const data = evidence[stage + (course.line / 24 === 1 ? "1" : "2")];
    if (data) {
      note(
        el,
        "Official " +
          $("panel").selectedOptions[0].text +
          " · " +
          course.tier +
          " · " +
          course.line +
          " m. Paired speed is relative to each frozen parent on at least 20 joint finishes.",
      );
      table(
        el,
        ["Checkpoint", "Decisions", "Finishes", "Pace m/s", "Joint", "Δ pace"],
        list.map((a) => {
          let p = data[a.id]?.[course.tier];
          return [
            a.name,
            a.age?.toLocaleString(),
            p ? p.won + "/" + p.n : "—",
            p?.speed?.toFixed(2) ?? "—",
            p?.joint ?? "—",
            pct(p?.pace),
          ];
        }),
      );
    }
    note(
      el,
      "Critic II covers 21 careers. III adds 6 with 256-wide critics. Seeds 209101–209103 repeat across treatments. The fixed view compares simultaneous budgets. Validation selects from each career’s 15 milestones. The critic helped optimize the actor and does not run during inference.",
    );
  }
  note(el, "Exhibition trajectories • " + list.length + " entries");
  table(
    el,
    ["Policy", "Checkpoint", "Start", "Outcome", "m", "Bars", "Time", "m/s"],
    list.map((a) => [
      a.name,
      a.sha.slice(0, 10),
      a.course.key,
      a.failure || "finish",
      a.metres.toFixed(2),
      a.prefix ?? "—",
      a.finish ? a.time.toFixed(3) : "—",
      a.finish ? (a.course.line / a.time).toFixed(2) : "—",
    ]),
  );
}
export function guide() {
  const el = modal(
    "The Impossible Olympics",
    "One stadium, independent MuJoCo simulations. Athletes share the course and cannot collide with each other.",
  );
  table(
    el,
    ["Key", "Action"],
    [
      ["Space / R", "Play or pause / restart"],
      ["A / [ / ]", "Play all ages / previous / next checkpoint"],
      ["← / →", "Seek half a second"],
      ["V / G", "Shared lane / ghost"],
      ["1 / 2 / 3", "Evolution / Robustness / Critic capacity"],
      ["F / C", "Fullscreen / cinema"],
      ["Click a runner", "Follow it. Shift-click to highlight up to three."],
      ["Click a graph point", "Load its checkpoint on the selected exhibition course."],
      ["Esc", "Close this window or leave cinema"],
    ],
  );
  note(
    el,
    "The race and training clocks are independent. Full races and montage replay successive checkpoints from reset. Fixed instant holds the chosen physical time. Training decisions exclude inherited practice.",
  );
  note(
    el,
    "Walker and Cat pilots begin at random initialization. Each group shares its starting weights. HPO cohorts use common recorded ages. A career is one training run. Seed keys can be reused across methods. Repeated starts measure scenario variation, and checkpoints from one career are related.",
  );
  note(
    el,
    "Every episode is judged at solver resolution. The display uses 50 Hz recorded poses and the exact terminal frame. Failed runners stop, leaving a gold tick in a crowd. Official evidence and custom demonstrations appear separately. Select the original Live Arena launcher for mid-race interventions.",
  );
  note(
    el,
    "A higher completion rate can coincide with slower finishes. Compare speed on the jointly successful starts before drawing conclusions. The highlighted frontier is descriptive. A few continuation seeds do not establish a superior RL method.",
  );
}
export async function builder({ api, catalog, playlist, field, ready }) {
  const dialog = $("builder");
  $("warning").textContent = "";
  dialog.showModal();
  const actors = await api("roster");
  let selected = new Set(field?.main.map((r) => r.id)),
    options = [];
  const c = field?.course;
  if (c) {
    $("event").value = c.body + "-" + c.sport;
    $("distance").value = [100, 220, 48, 160].includes(c.line) ? "2" : "1";
  }
  $("search").value = "";
  $("edit").value = "";
  function cost() {
    let per = catalog.seconds || 0.55,
      slots = catalog.slots?.count || 0;
    $("cost").textContent =
      selected.size +
      " selected · " +
      (slots
        ? "about " + Math.ceil((per * selected.size) / slots) + " s at recent throughput plus queue time"
        : "will queue behind critic work") +
      ". Identical races reuse cached trajectories.";
  }
  function update() {
    const event = $("event").value;
    const f = $("search").value.toLowerCase();
    options = actors.filter(
      (a) =>
        (a.event ||
          a.body + "-" + (["memory", "critic", "frozen"].includes(a.group) ? "hurdles" : "running")) ===
        event,
    );
    const matches = options.filter((a) =>
      [a.name, a.method, a.age, a.width].join(" ").toLowerCase().includes(f),
    );
    choice(
      $("roster"),
      matches.map((a) => [
        a.id,
        a.name + " · " + (a.age == null ? "archived" : a.age.toLocaleString()) + " · " + a.sha.slice(0, 8),
      ]),
    );
    for (const o of $("roster").options) o.selected = selected.has(o.value);
    const bars = event.endsWith("hurdles");
    $("hintEdit").textContent = bars
      ? "Optional layout. One position (m) and height (cm) per line, comma-separated. Use " +
        (event.startsWith("cat") ? 7 : 3) * Number($("distance").value) +
        " bars. Leave blank for a generated course."
      : "Optional zones. Each line contains start (m), end (m), law (1 gravity / 2 friction / 3 drive), remaining fraction. Leave blank for a generated course.";
    $("edit").placeholder = bars ? "6, 12\n13.5, 22\n20, 32" : "10, 18, 1, 0.25\n24, 30, 2, 0.05";
    cost();
  }
  $("roster").onchange = () => {
    for (const o of $("roster").options) {
      if (o.selected) selected.add(o.value);
      else selected.delete(o.value);
    }
    cost();
  };
  $("search").oninput = update;
  $("all").onclick = () => {
    for (const o of $("roster").options) selected.add(o.value);
    update();
  };
  $("none").onclick = () => {
    selected.clear();
    update();
  };
  $("event").onchange = () => {
    selected.clear();
    $("edit").value = "";
    update();
  };
  $("distance").onchange = update;
  $("dice").onclick = () => {
    $("start").value = crypto.getRandomValues(new Uint32Array(1))[0] % 10000;
  };
  $("cancel").hidden = !playlist.custom;
  $("cancel").onclick = async () => {
    await api("cancel", playlist.key);
    dialog.close();
    await ready("gap13.0");
  };
  async function send(preview) {
    try {
      const [body, sport] = $("event").value.split("-");
      let ids = options.filter((a) => selected.has(a.id)).map((a) => a.id);
      if (preview) ids = ids.slice(0, 3);
      const layout = $("edit").value.trim();
      const edit = layout ? layout.split(/\n+/).map((x) => x.split(",").map(Number)) : null;
      if (edit?.some((row) => !row.every(Number.isFinite))) throw Error("Use decimal numbers.");
      const result = await api("custom", {
        body,
        sport,
        length: +$("distance").value,
        index: +$("start").value,
        tier: $("tier").value,
        ids,
        edit,
      });
      dialog.close();
      await ready(result.key);
    } catch (e) {
      $("warning").textContent = e.message;
    }
  }
  $("submit").onclick = () => send(false);
  $("trial").onclick = () => send(true);
  update();
}
