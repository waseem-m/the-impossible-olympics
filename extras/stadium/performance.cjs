// Browser checks for discovery and handoff. No live races or research jobs.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const base = process.argv[2];
assert(/^http:\/\/127\.0\.0\.1:\d+\/$/.test(base));
(async () => {
  const b = await chromium.launch({
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
    args: ["--disable-gpu", "--disable-webgl"],
  });
  try {
    const p = await b.newPage({ viewport: { width: 1366, height: 768 } });
    const errors = [];
    p.setDefaultTimeout(6000);
    p.on("pageerror", (e) => errors.push(e.message));
    await p.route("**/*", (r) => {
      const request = r.request(),
        path = request.url().slice(base.length);
      if (
        !request.url().startsWith(base) ||
        (request.method() === "POST" && !["api/pack", "race/course"].includes(path))
      ) {
        errors.push(request.url());
        return r.abort();
      }
      return r.continue();
    });
    const click = (id) => p.click("#" + id),
      set = (id, value) => p.selectOption("#" + id, value);
    const qty = async () => parseInt(await p.locator("#number").innerText(), 10);
    const cards = p.locator("#results>div");
    const btn = (selector) => p.locator(selector).first().click();
    await p.goto(base);
    await click("libraryNav");
    await click("performance");
    assert.equal(await qty(), 93);
    assert.equal(await p.locator("#panel").inputValue(), "recorded");
    assert(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await p.click('[data-preset="both"]');
    assert.equal(await qty(), 89);
    await set("distance", "extended");
    assert.equal(await qty(), 40);
    await set("difficulty", "hard");
    assert.equal(await qty(), 0);
    assert(await p.isVisible("#emptyScores"));
    await p.fill("#minRate", "70");
    assert((await qty()) > 0);
    await p.click('[data-preset="fast"]');
    assert.equal(await p.locator("#sort").inputValue(), "speed");
    await p.fill("#minRate", "");
    await click("frontier");
    assert.equal(await qty(), 5);
    await p.click('[data-preset="reliable"]');
    assert.equal(await qty(), 93);
    assert((await cards.first().innerText()).includes("115/144"));
    await btn("#results button");
    assert.equal(await p.locator("#inside details[open] tbody tr").count(), 6);
    assert.equal(await p.locator("#inside select").inputValue(), "width2hard");
    await p.locator("#inside").getByText("Open recorded field").click();
    const f = p.frameLocator("#population");
    await f.locator('#camera option[value="follow"]:checked').waitFor({ state: "attached" });
    assert.equal(await f.locator("#race").inputValue(), "width2hard");
    await click("libraryNav");
    await click("performance");
    await set("distance", "extended");
    await set("difficulty", "hard");
    await btn("#results button.primary");
    await p.waitForSelector("#setup:visible");
    assert.equal(await p.locator("#length").inputValue(), "2");
    assert.equal(await p.locator("#tier").inputValue(), "hard");
    await click("addLane");
    assert(await p.isDisabled("#filter"));
    await set("wide", "256");
    await p.fill("#minAge", "12.582912");
    await p.fill("#maxAge", "12.582912");
    assert((await qty()) > 0);
    await p.fill("#minAge", "13");
    assert.equal(await cards.count(), 0);
    await p.fill("#minAge", "12");
    await btn("#results .primary");
    assert.equal(await p.locator("#lineup .lane").count(), 2);
    await click("libraryNav");
    await click("performance");
    await set("panel", "III");
    assert.equal(await qty(), 171);
    await set("panel", "hurdles-dev");
    await click("more");
    assert.equal(await cards.count(), 72);
    await set("panel", "hurdles-validation");
    await set("distance", "both");
    await p.click('[data-preset="robust"]');
    assert.equal(await cards.first().locator(".scoreRow").count(), 6);
    await p.fill("#minProgress", "80");
    await p.fill("#minSpeed", "2.5");
    assert((await qty()) > 0);
    await click("resetScores");
    await set("filter", "cat-running");
    await set("panel", "supplement");
    assert.equal(await qty(), 45);
    await set("filter", "cat-hurdles");
    await set("panel", "supplement");
    assert.equal(await qty(), 3);
    await set("filter", "biped-running");
    await set("panel", "fixed-dev");
    assert.equal(await p.locator("#difficulty option[value=hard]").count(), 0);
    assert.equal(await p.locator("#distance option[value=extended]").count(), 0);
    await p.fill("#find", "Leap");
    assert.equal(await qty(), 1);
    await click("performance");
    assert(await p.isHidden("#scores"));
    await p.route(base + "performance", (r) => r.fulfill({ json: null }));
    await p.reload();
    await click("libraryNav");
    await click("performance");
    assert(await p.isVisible("#emptyScores"));
    assert((await cards.count()) > 0);
    assert.deepEqual(errors, []);
    console.log(
      "Score filters, complete-panel coverage, recorded checkpoint and live lane selection passed.",
    );
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
