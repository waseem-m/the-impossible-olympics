// Record the same browser renderer at deterministic race times, independent of display refresh.
const { chromium } = require("playwright-core"),
  path = require("node:path"),
  fs = require("node:fs");
const { spawn } = require("node:child_process"),
  { once } = require("node:events");
const work = path.resolve(__dirname, "../../../rl-population-local");
const out = path.join(work, "films");
fs.mkdirSync(out, { recursive: true });
const title = process.argv[2] || "Preview";
const cuts = {
  Preview: [
    ["archive-biped-hurdles-primary-1722500000", null, "Hurdles", "Archive • fixed-distance exhibition"],
  ],
  Evolution: [0, 262144, 786432, 1703936, 2621440, 3145728].map((n) => [
    "walkernominal",
    n,
    "Learning to walk",
    "Same random initialization   /   Survival rewards 1 and 3   /   Earth",
  ]),
  Spacing: ["11.75", "13.0", "13.5", "13.75"].map((x) => [
    "gap" + x,
    null,
    "The spacing reversal",
    "Living vs Fast Living   /   Middle hurdle at " + Number(x).toFixed(2) + " m   /   24 m race",
  ]),
  Critics: [786432, 6291456, 12582912, 25165824].map((n) => [
    "width2hard",
    n,
    "Critic capacity",
    "Mix2   /   64, 128 and 256-wide critics   /   Three matched seeds   /   48 m hard",
  ]),
  Population: [0, 3145728, 6291456, 9437184, 12582912].map((n) => [
    "memAcademy",
    n,
    "The Olympic Academy",
    "Seven methods   /   16 paired seeds   /   One shared track",
  ]),
};
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
    args: ["--enable-unsafe-swiftshader"],
  });
  let ff;
  try {
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
    // Supply an empty document so the interactive playback clock cannot advance during capture.
    await page.route("**/capture", (r) =>
      r.fulfill({
        contentType: "text/html",
        body: '<div id="stadium" style="width:1920px;height:864px"><canvas id="track" width=1920 height=864></canvas><canvas id="crowd" width=1920 height=864></canvas><canvas id="front" width=1920 height=864></canvas></div>',
      }),
    );
    await page.goto("http://127.0.0.1:8729/capture");
    await page.evaluate(async () => {
      const { Field, decode, palette } = await import("/render.js");
      const font = new FontFace("Race", "url(/Lato-BlackItalic.ttf)", { style: "italic", weight: "900" });
      document.fonts.add(await font.load());
      const screen = document.createElement("canvas");
      screen.width = 1920;
      screen.height = 1080;
      const paint = screen.getContext("2d");
      window.cut = async ([id, age, caption, note]) => {
        let f = await (await fetch("/api/field/" + id)).json();
        let rows = f.members.filter(
          (x) => (age === null || x.age === age) && (!id.startsWith("width") || x.parent === "Mix2"),
        );
        if (rows.length === 0 || rows.some((r) => r.status !== "ready")) throw Error("Missing scene " + id);
        let data = [];
        for (let j = 0; j < rows.length; j += 32) {
          const r = await fetch("/api/pack", {
            method: "POST",
            body: JSON.stringify(rows.slice(j, j + 32).map((a) => a.job)),
            headers: { "Content-Type": "application/json" },
          });
          data.push(...(await r.json()));
        }
        const list = rows.map((a, i) => {
          let band = a.width
            ? [64, 128, 256].indexOf(a.width)
            : a.group === "memory"
              ? ["direct", "progressive"].includes(a.method)
                ? 0
                : ["plain", "review"].includes(a.method)
                  ? 1
                  : 2
              : i;
          const hue = palette[band];
          return {
            ...a,
            ...decode(data[i]),
            uid: i,
            hue,
            band,
            label: a.name.slice(0, 18),
            rgb: [1, 3, 5].map((j) => parseInt(hue.slice(j, j + 2), 16) / 255),
          };
        });
        const race = new Field(list);
        const shared = id === "memAcademy";
        const opts = {
          title: caption,
          sub: age === null ? "MATCHED EXHIBITION" : age.toLocaleString("en-US") + " DECISIONS",
          stack: shared,
          opacity: shared ? 0.23 : 0.65,
          focus: [],
          camera: "auto",
          fails: true,
          bands: ["64", "128", "256"],
          bandColors: palette,
        };
        window.frame = (t) => {
          const result = race.draw(Math.min(t, race.end), opts);
          for (const name of ["track", "crowd", "front"])
            paint.drawImage(document.getElementById(name), 0, 0);
          paint.fillStyle = "#04172f";
          paint.fillRect(0, 864, 1920, 216);
          paint.fillStyle = "#f7fcff";
          paint.font = "italic 900 44px Race";
          paint.fillText(note, 64, 947, 1780);
          paint.fillStyle = "#64e1ff";
          paint.font = "italic 900 29px Race";
          const msg = f.spot
            ? "Across 24 starts    /    " +
              rows.map((a) => a.name + "   " + a.archive.join("/")).join("      •      ")
            : shared
              ? "112 career entries   /   Orange: direct & progressive   •   Blue: plain & review   •   Violet: coach, recent & late"
              : "One matched demonstration   /   Each actor controls its own MuJoCo simulation";
          paint.fillText(msg, 64, 1011, 1780);
          paint.fillStyle = "#ffcc53";
          paint.fillRect(0, 1072, 1920 * Math.min(1, t / race.end), 8);
          return screen.toDataURL("image/jpeg", 0.92).split(",")[1];
        };
        return { end: race.end, jobs: rows.map((r) => r.job) };
      };
    });
    const tmp = path.join(out, title + ".part.mp4");
    ff = spawn(
      "ffmpeg",
      [
        "-y",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-f",
        "image2pipe",
        "-framerate",
        "25",
        "-vcodec",
        "mjpeg",
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p4",
        "-cq",
        "17",
        "-movflags",
        "+faststart",
        tmp,
      ],
      { stdio: ["pipe", "ignore", "inherit"] },
    );
    const ended = once(ff, "close"),
      record = [];
    for (const shot of cuts[title]) {
      const { end, jobs } = await page.evaluate((shot) => window.cut(shot), shot);
      const last = Math.min(
        end,
        title === "Critics" ? 12 : title === "Evolution" || title === "Population" ? 5 : end,
      );
      const frames = Math.ceil((last + 0.55) * 25);
      record.push({ shot, jobs, end, last, frames });
      for (let i = 0; i < frames; i++) {
        const jpeg = await page.evaluate((t) => window.frame(t), Math.min(i / 25, last));
        if (!ff.stdin.write(Buffer.from(jpeg, "base64"))) await once(ff.stdin, "drain");
      }
    }
    ff.stdin.end();
    if ((await ended)[0]) throw Error("Encoding error");
    fs.renameSync(tmp, path.join(out, title + ".mp4"));
    fs.writeFileSync(path.join(out, title + ".json"), JSON.stringify(record));
    console.log(
      title,
      record.map((r) => r.frames),
    );
  } finally {
    if (ff && !ff.stdin.writableEnded) ff.stdin.end();
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
