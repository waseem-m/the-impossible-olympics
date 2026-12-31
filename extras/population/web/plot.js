import { $, clamp, palette, gold, ice } from "./render.js";
export const mean = (xs) => {
  const ok = xs.filter(Number.isFinite);
  return ok.length ? ok.reduce((p, v) => p + v, 0) / ok.length : null;
};
export const ageLabel = (a) =>
  a === 0 ? "Start" : a >= 1000000 ? (a / 1e6).toFixed(2) + "M" : Math.round(a / 1000) + "k";
export function groupBy(rows, fn) {
  const out = new Map();
  for (const r of rows) {
    const k = fn(r);
    if (!out.has(k)) out.set(k, []);
    out.get(k).push(r);
  }
  return out;
}
export function choice(element, items, keep) {
  element.replaceChildren(...items.map(([v, s]) => new Option(s, v)));
  if (items.some(([v]) => String(v) === String(keep))) element.value = keep;
}
export function frontier(rows) {
  return rows
    .filter(
      (x) =>
        !rows.some((y) => y.speed >= x.speed && y.rate >= x.rate && (y.speed > x.speed || y.rate > x.rate)),
    )
    .sort((x, y) => x.speed - y.speed);
}
function printed(v, key) {
  if (!Number.isFinite(v)) return "—";
  return ["rate", "progress", "pace"].includes(key)
    ? (100 * v).toFixed(1) + "%"
    : v.toFixed(2) + (key === "speed" ? " m/s" : "");
}
export const metrics = {
  rate: "Completion",
  progress: "Progress",
  speed: "Finisher speed",
  pace: "Joint pace vs parent",
  frontier: "Pareto frontier",
  rmse: "Critic RMSE",
  explained_variance: "Explained variance",
  actor_delta_l2: "Actor change",
  bias: "Critic bias",
  metres: "Distance",
  time: "Finish time",
  loss: "Loss from peak",
  drawdown: "Max drawdown",
  auc: "Mean completion AUC",
  late: "Rolling 4-point SD",
};
export function curveStats(seq) {
  let high = -Infinity,
    loss = 0,
    total = 0;
  const xs = seq.filter((q) => q.rate != null).sort((a, b) => a.age - b.age);
  return xs.map(({ age, rate }, i) => {
    high = Math.max(high, rate);
    loss = Math.max(loss, high - rate);
    if (i) total += ((age - xs[i - 1].age) * (rate + xs[i - 1].rate)) / 2;
    const tail = xs.slice(Math.max(i - 3, 0), i + 1),
      mu = mean(tail.map((x) => x.rate));
    return {
      age,
      loss: high - rate,
      drawdown: loss,
      auc: age > xs[0].age ? total / (age - xs[0].age) : rate,
      late: i < 3 ? null : Math.sqrt(mean(tail.map((x) => (x.rate - mu) ** 2))),
    };
  });
}
export function supportedPace(group) {
  const seeds = [...group].sort((a, b) => a.r.seed - b.r.seed);
  const eligible = seeds.filter((p) => Number.isFinite(p.pace) && p.joint >= 20);
  const counts = seeds.map((p) => p.r.seed + "=" + (p.joint ?? "missing"));
  return {
    pace: eligible.length === 3 && seeds.length === 3 && new Set(seeds.map((p)=>p.r.seed)).size===3 ?
      mean(eligible.map((v) => v.pace)) : null,
    joint: counts.join(", "),
    support: eligible.length + "/3 eligible",
  };
}
export function chartModel({ field, rows, ages, table, diagnostics, kind, mode, stage, split, band }) {
  const historical = mode === "crit" && stage !== "race",
    scatter = kind === "frontier",
    simple = !ages.length;
  const diagnosticsView = ["rmse", "actor_delta_l2", "explained_variance", "bias"].includes(kind);
  let points = [],
    groups = [];
  if (historical) {
    for (let r of rows) {
      const a = table?.[r.id]?.[field.course.tier];
      const met = diagnosticsView ? diagnostics[r.id] : a;
      if (!met) continue;
      points.push({
        ...met,
        r,
        x: r.age,
        series: r.width ? r.career : r.name,
        color: r.width
          ? palette[[64, 128, 256].indexOf(r.width)]
          : [gold, ice, "#fff"][["Fast", "Living2", "Mix2"].indexOf(r.parent)] || "#aaa",
        label: r.name,
      });
    }
    if (!diagnosticsView && ["loss", "drawdown", "auc", "late"].includes(kind)) {
      let data = [];
      for (let group of groupBy(points, (p) => p.series).values()) {
        let ref = points.find((p) => p.r.id === group[0].r.parent);
        if (!ref || !group[0].r.width) continue;
        let series = [ref, ...group].sort((a, b) => a.x - b.x);
        let stats = curveStats(series.map((p) => ({ age: p.x, rate: p.rate })));
        series.forEach((p, i) => {
          if (i) data.push({ ...p, ...stats[i] });
        });
      }
      points = data;
    }
    if (!split && !scatter) {
      for (let group of groupBy(points, (p) =>
        p.r.width ? [p.r.parent, p.r.width, p.r.age].join("/") : p.r.id,
      ).values()) {
        let p = group[0],
          q = {
            ...p,
            series: p.r.width ? p.r.parent + p.r.width : p.series,
            ids: group.map((x) => x.r),
            label: p.r.width ? p.r.parent + " · " + p.r.width + " · " + group.length + " seeds" : p.r.name,
          };
        q[kind] = mean(group.map((x) => x[kind]));
        q.won = group.reduce((s, x) => s + (x.won || 0), 0);
        q.n = group.reduce((s, x) => s + (x.n || 0), 0);
        if (kind === "pace" && p.r.width) {
          Object.assign(q, supportedPace(group));
          q.label = p.r.parent + " · " + p.r.width + " · " + q.support;
        }
        q.spread = group.map((x) => x[kind]).filter(Number.isFinite);
        groups.push(q);
      }
      points = groups;
    }
  } else {
    const sample = rows.filter((r) => r.status === "ready");
    const buckets = groupBy(sample, (r) =>
      simple ? r.uid : (split ? r.career : band(r).title) + "@" + r.age,
    );
    let j = 0;
    for (const part of buckets.values()) {
      const r = part[0],
        f = part.filter((x) => x.finish),
        g = band(r);
      points.push({
        r,
        ids: part,
        color: g.hue,
        x: simple ? ++j : r.age,
        series: simple ? "" : split ? r.career : g.title,
        label: simple || split ? r.name : g.title,
        won: f.length,
        n: part.length,
        rate: f.length / part.length,
        speed: mean(f.map((x) => x.course.line / x.time)),
        metres: mean(part.map((x) => x.metres)),
        time: mean(f.map((x) => x.time)),
        progress: mean(part.map((x) => Math.min(x.metres / x.course.line, 1))),
      });
    }
  }
  for (let p of points) {
    p.y = p[scatter ? "rate" : kind];
    if (scatter) p.x = p.speed;
  }
  return {
    points: points.filter((p) => Number.isFinite(p.y) && Number.isFinite(p.x)),
    simple,
    scatter,
    kind,
    historical,
  };
}

export class Chart {
  constructor(activate) {
    this.canvas = $("chart");
    this.hit = [];
    this.canvas.onpointermove = (e) => {
      const list = this.nearest(e),
        tool = $("tooltip");
      tool.hidden = !list.length;
      if (!list.length) return;
      tool.textContent =
        list
          .slice(0, 3)
          .map((p) => p.tip)
          .join("\n") + (list.length > 3 ? "\n+" + (list.length - 3) + " overlapping points" : "");
      tool.style.left = clamp(e.offsetX, 0, this.canvas.clientWidth - 265) + "px";
      tool.style.bottom = Math.max(10, this.canvas.clientHeight - e.offsetY + 20) + "px";
    };
    this.canvas.onpointerleave = () => ($("tooltip").hidden = true);
    this.canvas.onclick = (e) => {
      let list = this.nearest(e);
      if (!list.length) return;
      $("tooltip").hidden = true;
      activate(list[0], list);
    };
  }
  nearest(e) {
    return this.hit
      .map((p) => ({ ...p, dist: Math.hypot(p.u - e.offsetX, p.v - e.offsetY) }))
      .filter((p) => p.dist <= 11)
      .sort((a, b) => a.dist - b.dist);
  }
  draw(model, age, focus) {
    const { points, simple, scatter, kind, historical } = model,
      el = this.canvas;
    const w = el.clientWidth,
      h = el.clientHeight;
    if (!w || !h) return;
    el.width = 2 * w;
    el.height = 2 * h;
    const c = el.getContext("2d");
    c.scale(2, 2);
    this.hit = [];
    c.font = "700 12px Race,sans-serif";
    c.textBaseline = "middle";
    c.fillStyle = "#a9bfd7";
    if (!points.length) {
      c.fillText("No matching observations. Missing values are never counted as zero.", 8, h / 2);
      return;
    }
    const rate = scatter || ["rate", "progress", "auc"].includes(kind);
    const xs = points.map((p) => p.x),
      ys = points.map((p) => p.y);
    const l = 47,
      t = 12,
      b = h - 25,
      r = w - 21;
    const minX = scatter ? Math.max(0, Math.min(...xs) - 0.04) : 0,
      maxX = Math.max(...xs, minX + 0.1) + (scatter ? 0.04 : 0);
    const minY = rate ? 0 : Math.min(0, ...ys),
      maxY = rate ? 1 : Math.max(...ys, minY + 0.001);
    const X = (x) => l + ((r - l) * (x - minX)) / (maxX - minX),
      Y = (y) => b - ((b - t) * (y - minY)) / (maxY - minY);
    function line(x, y, u, v, col, weight = 1) {
      c.beginPath();
      c.strokeStyle = col;
      c.lineWidth = weight;
      c.moveTo(x, y);
      c.lineTo(u, v);
      c.stroke();
    }
    c.textAlign = "right";
    for (let j of [0, 0.5, 1]) {
      const y = lerp(minY, maxY, j);
      c.fillText(
        rate
          ? Math.round(y * 100) + "%"
          : kind === "pace"
            ? (100 * y).toFixed(1) + "%"
            : Number(y.toPrecision(3)),
        l - 7,
        Y(y),
      );
      line(l, Y(y), r, Y(y), "#294461");
    }
    c.textAlign = "center";
    for (let j of simple && maxX <= 5
      ? Array.from({ length: maxX }, (_, k) => (k + 1) / maxX)
      : [0, 0.25, 0.5, 0.75, 1]) {
      const x = lerp(minX, maxX, j);
      c.fillText(scatter ? x.toFixed(2) : simple ? Math.round(x) : ageLabel(x), X(x), b + 15);
    }
    if (!simple && !scatter && Number.isFinite(age) && age <= maxX)
      line(X(age), t, X(age), b, "#ffce58a0", 2);
    function connect(ps, col, width) {
      ps.sort((a, b) => a.x - b.x);
      for (let j = 1; j < ps.length; j++)
        line(X(ps[j - 1].x), Y(ps[j - 1].y), X(ps[j].x), Y(ps[j].y), col, width);
    }
    if (scatter) connect(frontier(points), gold, 2);
    else if (!simple) {
      for (let ps of groupBy(points, (p) => p.series).values()) {
        const p = ps[0];
        if (historical && !p.r.width) line(l, Y(p.y), r, Y(p.y), p.color + "68");
        else connect(ps, p.color + (ps.length > 1 ? "bb" : "55"), 1.6);
      }
    }
    for (let p of points) {
      let u = X(p.x),
        v = Y(p.y);
      if (p.spread?.length > 1)
        line(u, Y(Math.min(...p.spread)), u, Y(Math.max(...p.spread)), p.color + "77", 2);
      if (simple && !scatter)
        line(u, b, u, v, p.color + "6a", Math.min(16, ((r - l) / points.length) * 0.48));
      const selected = focus.includes(p.r.uid) || (!simple && !scatter && p.x === age);
      c.fillStyle = p.color;
      c.beginPath();
      c.arc(u, v, selected ? 5 : 3.5, 0, 7);
      c.fill();
      c.strokeStyle = selected ? "#fff" : "#05172b";
      c.stroke();
      const val = scatter ? printed(p.speed, "speed") + " · " + printed(p.rate, "rate") : printed(p.y, kind);
      this.hit.push({
        ...p,
        u,
        v,
        tip:
          p.label +
          "  •  " +
          (p.r.age != null ? ageLabel(p.r.age) + "  •  " : "") +
          val +
          (p.n ? "  (" + p.won + "/" + p.n + ")" : "") +
          (p.joint !== undefined && kind === "pace" ? " · " + p.joint + " joint" : ""),
      });
    }
  }
}
const lerp = (a, b, t) => a + (b - a) * t;
