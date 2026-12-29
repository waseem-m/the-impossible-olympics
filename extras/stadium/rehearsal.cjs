// Run against the application only. No scores or screenshots enter campaign storage.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const { performance } = require("node:perf_hooks");
const base = process.argv[2],
  minutes = Number(process.argv[3] || 0);
assert(/^http:\/\/127\.0\.0\.1:\d+\/$/.test(base));
(async () => {
  const b = await chromium.launch({
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
    args: ["--disable-gpu", "--disable-webgl", "--disable-background-timer-throttling"],
  });
  try {
    const p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
    let cycles = 0,
      errors = [];
    p.setDefaultTimeout(15000);
    p.on("pageerror", (e) => errors.push(String(e)));
    p.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });
    p.on("request", (r) => {
      if (!r.url().startsWith(base) && !r.url().startsWith("data:")) errors.push(r.url());
    });
    await p.goto(base);
    const start = performance.now();
    const elapsed = () => Math.round((performance.now() - start) / 100) / 10;
    const btn = async (id) => p.locator("#" + id).click();
    const homepage = () => btn("home");
    const mode = async (m) => p.locator("[data-route=" + m + "]").click();
    const field = p.frameLocator("#population");
    const ready = async (k) => {
      await field.locator("#load[hidden]").waitFor({ state: "attached" });
      await field.locator('#race option:checked[value="' + k + '"]').waitFor({ state: "attached" });
      await field.locator("#load[hidden]").waitFor({ state: "attached" });
      assert((await field.locator("#status").textContent()).includes("MuJoCo"));
    };
    do {
      await mode("studio");
      await ready("walkernominal");
      await field.locator("#stack").click();
      await field.locator("#race").selectOption("pophurdles2");
      await ready("pophurdles2");
      await field.locator("#play").click();
      const rafHz = await field.locator("#track").evaluate(
        () =>
          new Promise((resolve) => {
            let n = 0,
              from = performance.now();
            function frame(t) {
              n++;
              if (t - from < 2200) requestAnimationFrame(frame);
              else resolve((n * 1000) / (t - from));
            }
            requestAnimationFrame(frame);
          }),
      );
      console.log({
        cycles,
        elapsed: elapsed(),
        rafHz,
        summary: await field.locator("#summary").textContent(),
      });
      await field.locator('[data-mode="lab"]').click();
      await ready("gap11.75");
      for (const k of ["gap13.0", "gap13.5", "gap13.75"]) {
        await field.locator('#gaps [data-key="' + k + '"]').click();
        await ready(k);
      }
      await field.locator('[data-mode="crit"]').click();
      await ready("width1ordinary");
      await field.locator("#race").selectOption("width2hard");
      await ready("width2hard");
      await field.locator("#panel").selectOption("validation");
      await field.locator("#sample").selectOption("qualified");
      await field.locator("#load[hidden]").waitFor({ state: "attached" });
      await field.locator("#panel").selectOption("confirm");
      await p.waitForTimeout(280);
      await homepage();
      await mode("setup");
      await p
        .locator("#events button")
        .nth(cycles % 4)
        .click();
      await p.selectOption("#length", cycles % 2 ? "1" : "2");
      await p.waitForTimeout(150);
      await btn("go");
      await btn("play");
      await p.waitForTimeout(1400);
      if (cycles % 2 === 0) {
        await p.locator("#intervene").getByText("Ice", { exact: true }).click();
        await p.waitForTimeout(420);
        await p.locator("#intervene").getByText("Restore schedule").click();
      }
      if (minutes) {
        await p.waitForFunction(() => document.querySelector("#play").textContent === "Replay", null, {
          timeout: 96000,
        });
        await btn("play");
        await p.waitForTimeout(500);
        assert((await p.locator("#badge").textContent()).includes("REPLAY"));
      }
      await homepage();
      await mode("duel");
      await p.selectOption("#runner", cycles % 2 ? "all" : "leg");
      await btn("challenge");
      await btn("play");
      await p.waitForTimeout(1450);
      assert.equal(await p.locator(".strip").count(), 1);
      await p.keyboard.press("Space");
      await p.locator(".strip").nth(1).waitFor();
      if (minutes)
        await p.waitForFunction(() => document.querySelector("#play").textContent === "Replay", null, {
          timeout: 25000,
        });
      await homepage();
      await btn("libraryNav");
      await p.fill("#find", "Fast Living");
      await p.locator("#results h3").first().waitFor();
      await btn("videoNav");
      await p.locator("video").evaluate((v) => v.play());
      await p.waitForTimeout(230);
      await homepage();
      assert.deepEqual(errors, []);
      console.log("cycle passed", ++cycles, elapsed());
    } while (elapsed() < minutes * 60);
    console.log("rehearsal passed", { cycles, elapsed: elapsed() });
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
