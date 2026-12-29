import { test } from "node:test";
import assert from "node:assert/strict";
import { rank, frontier, decisions } from "./web/discovery.mjs";

const event = "biped-hurdles";
const person = (id, props = {}) => ({ id, event, name: id, age: 1000000, group: "critic", ...props });
const row = (won, speed, progress = 0.84) => ({ won, n: 100, speed, progress });
const athletes = [person("fast"), person("steady"), person("falls"), person("blank"), person("alias")];
const data = {
  links: { fast: "A", steady: "B", falls: "C", alias: "B" },
  tables: {
    A: { III: { 24: { ordinary: row(80, 5), hard: row(40, 6) }, 48: { ordinary: row(65, 5.1) } } },
    B: {
      III: { 24: { ordinary: row(90, 4), hard: row(70, 3.9) }, 48: { ordinary: row(80, 4) } },
      I: { 24: { ordinary: row(49, 4) } },
    },
    C: { III: { 24: { ordinary: row(0, null, -0.02) } } },
  },
};
const query = {
  panel: "III",
  event,
  distances: [24],
  conditions: ["ordinary"],
  sort: "rate",
  rate: null,
  speed: null,
  progress: null,
  from: null,
  to: null,
};
function ids(q, cohort = athletes) {
  return rank(cohort, data, { ...query, ...q }).result.map((r) => r.a.id);
}
test("no cross-panel, cross-event or missing-score substitutions", () => {
  assert.deepEqual(ids({}), ["steady", "fast", "falls"]);
  assert.deepEqual(ids({ panel: "I", rate: 50 }), []);
  assert.deepEqual(ids({ event: "cat-running" }), []);
  assert.deepEqual(ids({ sort: "speed" }), ["fast", "steady"]);
  assert.deepEqual(ids({ speed: 0 }), ["steady", "fast"]);
  assert.deepEqual(ids({ progress: 0 }), ["steady", "fast"]);
  assert.deepEqual(ids({ rate: 80, speed: 5, progress: 84 }), ["fast"]);
  assert.deepEqual(ids({ rate: 80.0001, speed: 5 }), []);
  assert.deepEqual(ids({ recorded: true }, [person("fast"), person("alias", { confirmed: { 24: {} } })]), [
    "alias",
  ]);
});
test("budget is stage decisions only with inclusive boundaries", () => {
  assert.deepEqual(ids({ from: 1e6, to: 1e6 }), ["steady", "fast", "falls"]);
  assert.deepEqual(ids({ from: 1000001 }), []);
  for (const group of ["mix", "post-tier1-earth", "frozen"])
    assert.equal(decisions(person("x", { group })), null);
  assert.equal(decisions(person("x", { age: 0, group: "walker" })), 0);
  assert.deepEqual(ids({ from: 0 }, [person("fast", { age: null })]), []);
});
test("every requested condition must be present and pass", () => {
  assert.deepEqual(ids({ distances: [24, 48], rate: 80 }), ["steady"]);
  assert.deepEqual(ids({ conditions: ["ordinary", "hard"], sort: "speed", rate: 50 }), ["steady"]);
  assert.deepEqual(ids({ distances: [24, 48], conditions: ["ordinary", "hard"] }), []);
  assert.deepEqual(ids({ distances: [24, 48], sort: "speed", speed: 5 }), ["fast"]);
});
test("strict two-objective dominance retains equal points and excludes missing speed", () => {
  const rows = [
    [1, 4],
    [1, 4],
    [1, 3],
    [0.9, 4],
    [0.8, 5],
    [0.6, 3],
    [0.2, null],
  ].map(([rate, speed]) => ({ rate, speed }));
  assert.deepEqual(frontier(rows), [rows[0], rows[1], rows[4]]);
  assert.deepEqual(ids({ frontier: true }), ["steady", "fast"]);
});
