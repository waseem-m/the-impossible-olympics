// The unit of comparison is one inference configuration on one matched panel.
// Neither UI selection nor racing can add an observation to these tables.
export const panels = {
  III: "Independent · Critic III · full field",
  II: "Independent · Critic II",
  I: "Independent · Critic I",
  Final: "Independent · Final Robustness",
  "fixed-independent": "Independent · Fixed distance",
  "hurdles-validation": "Validation · Hurdle archive",
  "fixed-validation": "Validation · Fixed distance",
  "hurdles-dev": "Development · Hurdle archive",
  "fixed-dev": "Development · Fixed distance",
  supplement: "Supplementary matched evaluation",
};
export const tiers = ["ordinary", "hard", "nominal"];
export const label = (s) => s[0].toUpperCase() + s.slice(1);

// Ages describe this career or continuation. A frozen comparison anchor at age
// zero may already have millions of inherited decisions. Unknown units stay blank.
const decisionGroups = new Set([
  "critic",
  "continuation",
  "hpo-hurdle",
  "hpo-running",
  "hpo-switch",
  "hpo-wide",
  "walker",
  "cats",
  "original",
  "demo",
  "frozen-geometry-pilot",
]);
export function decisions(a) {
  return decisionGroups.has(a.group) && Number.isSafeInteger(a.age) ? a.age : null;
}

export function cells(table, distances, conditions) {
  const result = [];
  for (const metres of distances)
    for (const tier of conditions) {
      const point = table?.[metres]?.[tier];
      if (!point) return null;
      result.push({ ...point, metres, tier, rate: point.won / point.n });
    }
  return result;
}

function summarise(rows) {
  // A floor must hold in every selected cell. Never average unmatched starts
  // or silently drop a condition with no successful race.
  const min = (k) => Math.min(...rows.map((s) => s[k]));
  return {
    rows,
    rate: min("rate"),
    progress: min("progress"),
    speed: rows.every((r) => r.speed !== null) ? min("speed") : null,
  };
}

export function frontier(scores) {
  const ordered = scores.filter((s) => s.speed !== null).sort((a, b) => b.rate - a.rate || b.speed - a.speed);
  let fastest = -Infinity,
    last = null;
  return ordered.filter((s) => {
    const tied = last && last.rate === s.rate && last.speed === s.speed;
    if (s.speed <= fastest && !tied) return false;
    last = s;
    fastest = s.speed;
    return true;
  });
}

function compare(a, b, key) {
  if (a[key] === null || b[key] === null) return (a[key] === null) - (b[key] === null);
  return b[key] - a[key];
}

export function rank(athletes, data, q) {
  const ranked = [],
    seen = new Set();
  let missing = 0,
    unpriced = 0;
  for (const a of athletes) {
    if (a.event !== q.event || (q.recorded && !a.confirmed?.[24])) continue;
    const budget = decisions(a);
    if (q.from !== null || q.to !== null) {
      if (budget === null) {
        unpriced++;
        continue;
      }
      if ((q.from !== null && budget < q.from) || (q.to !== null && budget > q.to)) continue;
    }
    const key = data.links[a.id];
    if (seen.has(key)) continue;
    const rows = cells(data.tables[key]?.[q.panel], q.distances, q.conditions);
    if (!rows) {
      missing++;
      continue;
    }
    seen.add(key);
    const s = summarise(rows);
    if (q.rate !== null && rows.some((r) => 100 * r.won < q.rate * r.n)) continue;
    if (q.progress !== null && s.progress < q.progress / 100) continue;
    if (q.speed !== null && (s.speed === null || s.speed < q.speed)) continue;
    if (q.sort === "speed" && s.speed === null) continue;
    ranked.push({ a, budget, ...s });
  }
  const result = q.frontier ? frontier(ranked) : ranked;
  result.sort((a, b) => {
    if (q.sort === "name") return a.a.name.localeCompare(b.a.name) || a.a.id.localeCompare(b.a.id);
    return (
      compare(a, b, q.sort) ||
      compare(a, b, "rate") ||
      compare(a, b, "speed") ||
      a.a.name.localeCompare(b.a.name) ||
      a.a.id.localeCompare(b.a.id)
    );
  });
  return { result, measured: seen.size, missing, unpriced };
}
