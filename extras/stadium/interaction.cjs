// Browser contracts for the complete local bundle. Run on a separate test port.
const { chromium } = require("playwright-core"),
  assert = require("node:assert/strict");
const base = process.argv[2];
assert(/^http:\/\/127\.0\.0\.1:\d+\/$/.test(base));
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
    args: ["--disable-gpu", "--disable-webgl"],
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
    p.setDefaultTimeout(10000);
    const errors = [],
      posts = [];
    p.on("response", (r) => {
      if (r.status() >= 400) console.log(r.status(), r.url(), r.request().postData()?.slice(0, 80));
    });
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });
    p.on("request", (r) => {
      if (r.method() === "POST") posts.push(r.url().slice(base.length));
    });
    await p.addInitScript(() => {
      // Count actual foreground refreshes and locate the chart's drawn markers.
      const proto = CanvasRenderingContext2D.prototype,
        clear = proto.clearRect,
        arc = proto.arc;
      window.framesDrawn = 0;
      window.points = [];
      proto.clearRect = function (...a) {
        if (this.canvas.id === "front") window.framesDrawn++;
        if (this.canvas.id === "chart") window.points = [];
        return clear.apply(this, a);
      };
      proto.arc = function (x, y, r, ...args) {
        if (this.canvas.id === "chart") window.points.push([x, y]);
        return arc.call(this, x, y, r, ...args);
      };
    });
    await p.goto(base);
    const click = (id) => p.click("#" + id);
    const waitFor = async (fn, t = 9000) => p.waitForFunction(fn, null, { timeout: t });
    await p.waitForSelector("#cap:not(:empty)");
    const f = p.frameLocator("#population");
    const pop = async (key) => {
      const t = performance.now();
      await f.locator("#race").selectOption(key);
      await f.locator("#load[hidden]").waitFor({ state: "attached" });
      await f
        .locator("#track")
        .evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
      const ms = performance.now() - t;
      console.log(key, Math.round(ms) + "ms", await f.locator("#version").textContent());
      return ms;
    };
    await p.locator("[data-route=studio]").click();
    await f.locator("#load[hidden]").waitFor({ state: "attached" });
    await f.locator("#format").selectOption("freeze");
    await f.locator("#auto").click();
    await p.waitForTimeout(1700);
    assert(+(await f.locator("#age").inputValue()) > 0);
    await f.locator("#auto").click();
    await pop("pophurdles2");
    await f.locator("#play").click();
    const fps = await f.locator("#front").evaluate(async () => {
      const k = window.framesDrawn,
        s = performance.now();
      await new Promise((r) => setTimeout(r, 2200));
      return ((window.framesDrawn - k) * 1000) / (performance.now() - s);
    });
    console.log("266 athletes, actual canvas redraws/s", fps);
    assert(fps >= 24);
    await f.locator("[data-mode=crit]").click();
    await f.locator("#load[hidden]").waitFor({ state: "attached" });
    await pop("width2hard");
    await f.locator("#panel").selectOption("validation");
    const chart = f.locator("#chart");
    const point = await chart.evaluate((el) => {
      const [x, y] = window.points.slice(-30).sort((a, b) => b[0] - a[0])[0];
      return { x, y };
    });
    const before = await f.locator("#age").inputValue();
    await chart.click({ position: point });
    await p.waitForTimeout(400);
    const after = await f.locator("#age").inputValue();
    console.log("chart click", before, after);
    assert.notEqual(before, after);
    for (const study of ["I", "II", "III"]) {
      await f.locator("#study").selectOption(study);
      for (const sample of ["selected", "qualified", "deployment", "frozen", "fixed"]) {
        await f.locator("#sample").selectOption(sample);
        await f.locator("#load[hidden]").waitFor({ state: "attached" });
        assert((await f.locator("#pick option").count()) > 0);
      }
    }
    await f.locator("[data-mode=lab]").click();
    await f.locator("#load[hidden]").waitFor({ state: "attached" });
    await pop("gap13.5");
    assert(await f.locator("#custom").isHidden());
    assert(
      posts.every((k) => k === "api/pack"),
      String([...new Set(posts)]),
    );
    await f.locator("#transfer").click();
    await p.waitForSelector("#setup:visible");
    await p.waitForTimeout(300);
    assert(!(await p.isVisible("#fullTrack")));
    assert.equal(await p.locator("#builder input").nth(2).inputValue(), "13.5");
    await click("go");
    await click("play");
    await p.waitForTimeout(550);
    await p.locator("#intervene button").click();
    await p.locator("#inside input").last().fill("23");
    await p.locator("#inside .primary").click();
    await p.locator("dialog").waitFor({ state: "hidden" });
    await click("play");
    await waitFor(() => document.querySelector("#play").textContent === "Replay", 16000);
    assert(await p.isVisible("#clean"));
    await click("clean");
    await waitFor(() => document.querySelector("#play").textContent.includes("Start"));
    await click("home");
    await p.locator("[data-route=setup]").click();
    await p.locator("#events button").first().click();
    await p.selectOption("#tier", "nominal");
    await p.waitForFunction(() => !document.querySelector("#go").disabled);
    await click("go");
    await p.waitForSelector("#trackView:visible");
    assert.equal(await p.locator(".strip").count(), 3);
    await click("play");
    const started = performance.now();
    await p.waitForTimeout(4000);
    const elapsed = (performance.now() - started) / 1000;
    const simulated = Number.parseFloat(await p.locator("#clock").textContent());
    console.log("Live three-lane pace", simulated, "s in", elapsed.toFixed(3), "s");
    assert(Math.abs(elapsed - simulated) < 0.25);
    await click("home");
    await p.locator("[data-route=setup]").click();
    await p.selectOption("#length", "1");
    await p.selectOption("#tier", "ordinary");
    await p.fill("#key", "969");
    await p.locator("#key").blur();
    await waitFor(() => !document.querySelector("#go").disabled);
    for (const [id, law, factor] of [
      ["iceOnly", 2, 0.18],
      ["gravityOnly", 1, 0.25],
      ["motorOnly", 3, 0.35],
    ]) {
      await click(id);
      assert.equal(await p.locator("#fullTrack [aria-pressed=true]").getAttribute("id"), id);
      const started = p.waitForResponse(base + "race/start");
      await click("go");
      const race = await (await started).json();
      assert.deepEqual(race.course.zones, [[0, 50, law, factor]]);
      assert.deepEqual(
        race.frame.lanes.map((lane) => lane.law),
        [law, law, law],
      );
      await p.waitForSelector("#trackView:visible");
      await click("home");
      await p.locator("[data-route=setup]").click();
    }
    await click("reset");
    await waitFor(() => !document.querySelector("#go").disabled);
    assert.equal(await p.locator("#fullTrack [aria-pressed=true]").count(), 0);
    await click("home");
    await click("libraryNav");
    await p.fill("#find", "Fast Living");
    await p.selectOption("#wide", "256");
    const details = p.locator("#results>div").filter({ hasText: "III nominee" }).first();
    await details.getByText("Details").click();
    assert((await p.locator("#inside").textContent()).includes("Independent confirmation"));
    const entryName = await p.locator("#inside h3").first().textContent();
    await p.locator("#inside").getByText("Open recorded field").click();
    await f.locator('#camera option[value="follow"]:checked').waitFor({ state: "attached" });
    const focusText = await f.locator("#pick option:checked").textContent();
    assert(focusText.includes(entryName.match(/20910[123]/)[0]), focusText);
    assert(focusText.includes("256"), focusText);
    console.log("Library to prepared checkpoint", focusText);

    await click("home");
    await p.locator("[data-route=duel]").click();
    await click("challenge");
    await click("play");
    await p.waitForTimeout(3100);
    await click("call");
    await waitFor(() => document.querySelector("#play").textContent === "Replay", 24000);
    await click("play");
    await waitFor(() => document.querySelector("#badge").textContent.includes("REPLAY"));
    assert.equal(await p.locator(".strip").count(), 2);
    await click("home");
    await p.setViewportSize({ width: 1366, height: 768 });
    await click("tourNav");
    await p.locator("#stops button").nth(4).click();
    await f.locator("#load[hidden]").waitFor({ state: "attached" });
    await f.locator("#status").filter({ hasText: "MuJoCo" }).waitFor();
    await f.locator("body").evaluate(async () => {
      await document.fonts.ready;
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    });
    console.log(
      "small projector",
      await f
        .locator("body")
        .evaluate(() => [innerWidth, document.body.scrollWidth, innerHeight, document.body.scrollHeight]),
    );
    assert(
      await f
        .locator("body")
        .evaluate(
          () =>
            document.documentElement.scrollWidth === innerWidth &&
            document.body.scrollHeight <= innerHeight + 1,
        ),
    );
    await click("home");
    await click("videoNav");
    assert.match(await p.locator("#movies button").first().textContent(), /^Atlas wins upside down/);
    assert.equal(await p.locator("#filmTitle").textContent(), "Atlas vs Blitz and Jolt");
    const { films } = await (await p.request.get(base + "library")).json();
    assert.equal(
      await p.locator("#film").getAttribute("src"),
      "/video/" + films.indexOf("Reward hacking on ice"),
    );
    assert.equal(await p.locator("#movies button").last().textContent(), "Atlas races three rewards");
    for (const b of await p.locator("#movies button").all()) {
      await b.click();
      await p.locator("#film").evaluate(async (v) => {
        await v.play();
        v.pause();
      });
    }
    // Never change the presenter's real favourites during a rehearsal.
    const saved = new Set();
    await p.route(base + "favourites", async (route) => {
      if (route.request().method() === "POST") {
        const { id, starred } = route.request().postDataJSON();
        if (starred) saved.add(id);
        else saved.delete(id);
      }
      await route.fulfill({ json: [...saved] });
    });
    await p.reload();
    await click("libraryNav");
    await p.fill("#find", "6a20156b99");
    await p.click("#results .favourite");
    await p.waitForSelector('#results .favourite[aria-pressed="true"]');
    await p.reload();
    await click("libraryNav");
    await click("favourites");
    assert.equal(await p.locator("#results>div").count(), 1);
    assert.match(await p.locator("#results h3").textContent(), /Atlas/);
    await p.click("#results .primary");
    assert.equal(await p.getAttribute("#falls", "aria-checked"), "true");
    await click("falls");
    await click("go");
    await p.waitForSelector("#trackView:visible");
    assert.match(await p.textContent("#badge"), /FALL DETECTION OFF/);
    await click("configure");
    await p.click("#lineup .lane button:first-child");
    await click("favourites");
    await p.click("#results button:text('Details')");
    await p.click("#inside .favourite");
    await p.waitForSelector('#inside .favourite[aria-pressed="false"]');
    await p.keyboard.press("Escape");
    assert.equal(await p.locator("#results>div").count(), 0);
    assert(await p.isVisible("#emptyFavourites"));
    if (process.argv.includes("--fields")) {
      const fields = (await (await p.request.get(base + "api/catalog")).json()).lists;
      for (const field of fields) {
        await p.goto(base + "studio?field=" + encodeURIComponent(field.key));
        await p.waitForFunction(
          (key) =>
            document.getElementById("race").value === key &&
            document.getElementById("load").hidden &&
            document.getElementById("status").textContent.includes("MuJoCo") &&
            document.getElementById("pick").options.length > 0,
          field.key,
        );
        assert.equal(await p.locator("#version").textContent(), field.version.toUpperCase() + " · REPLAY");
        assert(!(await p.locator("#custom").isVisible()));
      }
      console.log("Opened all", fields.length, "prepared fields");
    }
    assert.deepEqual(errors, []);
    console.log("Browser interaction checks passed.");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
