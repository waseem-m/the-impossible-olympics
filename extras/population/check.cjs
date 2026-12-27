// Browser integration tests use the real local library. Install Playwright Core outside Git.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const fs = require("node:fs"),
  path = require("node:path");
const work = path.resolve(__dirname, "../../../rl-population-local");
const target = process.argv[2] || "archive";
const origin = "http://127.0.0.1:8729/";
const shots = path.join(work, "checks");
fs.mkdirSync(shots, { recursive: true });
(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
    args: ["--enable-unsafe-swiftshader", "--disable-background-timer-throttling"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
    const errors = [],
      results = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text().slice(0, 500));
    });
    page.setDefaultTimeout(20000);
    const field = async (key, t = 1.6) => {
      const start = Date.now();
      await page.goto(origin + "?field=" + key);
      await page.waitForFunction(
        (k) =>
          document.querySelector("#load").hidden &&
          document.querySelector("#race").value === k &&
          document.querySelector("#status").textContent.includes("MuJoCo"),
        key,
      );
      await page.evaluate(async (t) => {
        await document.fonts.ready;
        const seek = document.querySelector("#seek");
        seek.value = t;
        seek.dispatchEvent(new Event("input"));
      }, t);
      await page.waitForTimeout(220);
      const data = await page.evaluate(() => ({
        field: document.querySelector("#race").value,
        entries: document.querySelector("#pick").length,
        summary: document.querySelector("#summary").textContent,
        status: document.querySelector("#status").textContent,
        width: document.documentElement.scrollWidth,
      }));
      assert.equal(data.width, 1920);
      assert.ok(data.entries > 0);
      results.push({ ...data, ms: Date.now() - start });
      await page.screenshot({ path: path.join(shots, key + ".jpg"), quality: 90 });
      return data;
    };
    async function stack() {
      const a = await page.locator("#clock").innerText();
      await page.keyboard.press("v");
      await page.waitForFunction(() => document.querySelector("#stack").classList.contains("active"));
      assert.equal(a, await page.locator("#clock").innerText());
    }
    async function frames() {
      await page.locator("#play").click();
      const fps = await page.evaluate(async () => {
        const now = () => new Promise((r) => requestAnimationFrame(r));
        let first = await now(),
          last = first,
          n = 0;
        while (last - first < 1600) {
          last = await now();
          n++;
        }
        return (1000 * n) / (last - first);
      });
      await page.locator("#play").click();
      results.at(-1).browserFPS = Number(fps.toFixed(1));
    }
    if (target === "archive") {
      await field("archive-biped-hurdles-primary-1722500000");
      await stack();
      await page.locator("#results").click();
      assert(await page.locator("#modal").isVisible());
      await page.keyboard.press("Escape");
      await field("archive-cat-running-primary-1722500001", 7);
      await page.locator("#custom").click();
      await page.waitForFunction(() => document.getElementById("roster").length > 0);
      await page.keyboard.press("Escape");
      await page.setViewportSize({ width: 1100, height: 720 });
      await page.waitForTimeout(200);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 1100);
    } else if (target === "portable") {
      await page.context().setOffline(true);
      await page.goto(pathToFileURL(path.join(work, "Population Arena.html")).href);
      await page.waitForFunction(() => document.querySelector("#status").textContent.includes("MuJoCo"));
      for (const key of ["walkernominal", "gap13.5", "width2hard", "memAcademy"]) {
        await page.keyboard.press(key === "gap13.5" ? "2" : key === "width2hard" ? "3" : "1");
        await page.waitForFunction(
          (k) => [...document.querySelector("#race").options].some((o) => o.value === k),
          key,
        );
        await page.selectOption("#race", key);
        await page.waitForFunction(
          (k) => document.querySelector("#race").value === k && document.querySelector("#load").hidden,
          key,
        );
        results.push({ offline: key });
      }
    } else if (target === "core") {
      const walker = await field("walkernominal", 0);
      assert.equal(walker.entries, 2);
      assert.equal(await page.locator("#age").getAttribute("max"), "24");
      await page.selectOption("#format", "freeze");
      await page.locator("#auto").click();
      await page.waitForFunction(() => Number(document.querySelector("#age").value) >= 1);
      await page.locator("#auto").click();
      await page.locator("#next").click();
      await page.waitForFunction(() => Number(document.querySelector("#age").value) >= 2);
      const keyBefore = await page.locator("#age").inputValue();
      const point = await page.evaluate(async () => {
        const chart = document.querySelector("#chart"),
          r = chart.getBoundingClientRect(),
          ctx = chart.getContext("2d");
        // Find a plotted violet, orange or cyan node beyond the midpoint, including coincident traces.
        const w = chart.width,
          h = chart.height,
          p = ctx.getImageData(0, 0, w, h).data;
        for (let x = w - 40; x > w * 0.55; x--)
          for (let y = 12; y < h - 35; y++) {
            let i = (w * y + x) * 4;
            if (
              (p[i] > 232 && p[i + 1] < 175 && p[i + 2] < 125) ||
              (p[i + 1] > 211 && p[i] < 110 && p[i + 2] > 200)
            )
              return [r.x + x / 2, r.y + y / 2];
          }
      });
      assert(point);
      await page.mouse.click(...point);
      await page.waitForFunction(
        (k) => document.querySelector("#age").value !== k && document.querySelector("#load").hidden,
        keyBefore,
      );
      assert(Number(await page.locator("#age").inputValue()) >= 12);
      await page.keyboard.press("g");
      await page.waitForFunction(() => document.querySelector("#previous").classList.contains("active"));
      for (const k of ["gap11.75", "gap13.0", "gap13.5", "gap13.75"])
        assert.equal((await field(k, 3.1)).entries, 2);
      const critic = await field("width1ordinary", 2.8);
      await page.selectOption("#study", "II");
      await page.waitForFunction(() => document.querySelector("#pick").length === 21);
      assert([21, 27].includes(critic.entries));
      await page.selectOption("#sample", "selected");
      await page.waitForFunction(
        () =>
          document.querySelector("#summary").textContent.includes("validation picks") &&
          document.querySelector("#pick").length === 21,
      );
      await page.selectOption("#parent", "Mix2");
      await page.waitForFunction(() => document.querySelector("#pick").length === 9);
      await page.selectOption("#sample", "frozen");
      await page.waitForFunction(() => document.querySelector("#pick").length === 3);
      await page.selectOption("#panel", "validation");
      await page.selectOption("#measure", "frontier");
      await page.selectOption("#sample", "fixed");
      await page.waitForFunction(() => document.querySelector("#pick").length === 9);
      await page.locator("#results").click();
      await page.waitForFunction(() => document.querySelector("#modal").innerText.includes("Joint"));
      await page.keyboard.press("Escape");
    } else if (target === "field") {
      const mem = await field("memAcademy", 0);
      assert.equal(mem.entries, 112);
      assert.match(mem.summary, /16 training seeds/);
      await page.evaluate(() => {
        const x = document.querySelector("#age");
        x.value = 23;
        x.dispatchEvent(new Event("input"));
      });
      await page.waitForFunction(
        () =>
          document.querySelector("#step").textContent.includes("24 / 24") &&
          document.querySelector("#load").hidden,
      );
      await stack();
      await frames();
      await page.screenshot({ path: path.join(shots, "superimposed.jpg"), quality: 90 });
      assert((await field("pophurdles2", 1)).entries >= 100);
      assert((await field("repeat4", 1.8)).entries >= 84);
      await frames();
    } else if (target === "scale") {
      for (const key of ["repeat40", "careercloud"]) {
        assert((await field(key, 1.1)).entries >= 800);
        await stack();
        await frames();
      }
    } else if (target === "matrix") {
      await field("width2hard", 2);
      assert.equal(await page.locator("#pick").count(), 1);
      await page.selectOption("#study", "III");
      await page.waitForFunction(() => document.querySelector("#pick").length === 27);
      await page.selectOption("#sample", "selected");
      await page.waitForFunction(() =>
        document.querySelector("#summary").textContent.includes("validation picks"),
      );
      await page.selectOption("#panel", "confirm");
      await page.locator("#results").click();
      await page.waitForFunction(() => document.querySelector("#modal").innerText.includes("Joint"));
    } else throw Error("Unknown test");
    assert.deepEqual(errors, []);
    fs.writeFileSync(
      path.join(shots, target + ".json"),
      JSON.stringify({ at: new Date(), results }, null, 2),
    );
    console.log(
      target + " passed",
      results.map((x) => [x.field || x.offline, x.entries, x.browserFPS]),
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
