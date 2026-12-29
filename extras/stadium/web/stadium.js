export const colors = ["#62e7ff", "#ffd25c", "#ff8b61"],
  laws = ["Earth", "Low gravity", "Ice", "Weak leg"];
const tiles = Array.from({ length: 4 }, (_, n) =>
  [0, 1].map((i) => {
    const t = new Image();
    t.src = "/art" + n + "-" + i + ".jpg";
    return t;
  }),
);
function size(el) {
  const w = el.clientWidth,
    h = el.clientHeight;
  if (el.width !== w || el.height !== h) {
    el.width = w;
    el.height = h;
  }
  return [el.getContext("2d"), w, h];
}
function stroke(g, x, y, a, b, c, w) {
  g.beginPath();
  g.moveTo(x, y);
  g.lineTo(a, b);
  g.strokeStyle = c;
  g.lineWidth = w;
  g.stroke();
}
function athlete(g, r, color, left, ground, s) {
  // Decorate the recorded capsule endpoints. The visor and ears have no collision geometry.
  const cat = r.pose.length === 8,
    start = cat ? 2 : 1,
    navy = "#07132b";
  const disc = (x, y, r, c) => {
    g.fillStyle = c;
    g.beginPath();
    g.arc(x, y, r, 0, 2 * Math.PI);
    g.fill();
  };
  const pose = r.pose.map(([x, y, a, b]) => [(x - left) * s, ground - y * s, (a - left) * s, ground - b * s]);
  g.lineCap = "round";
  for (const i of [3, 4, 5, 0, 1, 2].map((j) => start + j).concat(cat ? [0, 1] : [0])) {
    const [x, y, a, b] = pose[i],
      width = Math.max(2, 2 * r.radii[i] * s);
    const c = i >= start + 3 ? "#7395af" : color;
    const weak = r.law === 3 && (cat ? i >= 2 && i < 5 : i >= 4);
    stroke(g, x, y, a, b, navy, width + Math.max(2, s * 0.025));
    stroke(g, x, y, a, b, weak ? "#ff765a" : c, width);
    if (width > 4) stroke(g, x, y - width * 0.18, a, b - width * 0.18, "#ffffff50", width * 0.2);
    if (i >= start) {
      disc(x, y, 0.047 * s, navy);
      disc(x, y, 0.025 * s, "#d5f4ff");
    }
  }
  const [x, y, a, b] = pose[cat ? 1 : 0],
    size = Math.max(3, s * 0.14);
  g.save();
  g.translate(a, b);
  g.rotate(Math.atan2(b - y, a - x) + (cat ? 0 : Math.PI / 2));
  g.scale(size, size);
  if (cat)
    for (const k of [-0.55, 0.38]) {
      g.fillStyle = navy;
      g.beginPath();
      g.moveTo(k - 0.38, -0.48);
      g.lineTo(k - 0.28, -1.7);
      g.lineTo(k + 0.67, -0.62);
      g.fill();
    }
  disc(0, 0, 1.2, navy);
  disc(0, 0, 1, color);
  stroke(g, -0.24, -0.05, 0.72, -0.06, navy, 0.8);
  disc(0.5, -0.04, 0.17, "#fff19a");
  g.restore();
  g.lineCap = "butt";
}
function sky(g, w, h, horizon, law, left, s) {
  const [sky, ground] = tiles[law];
  if (sky.naturalWidth && ground.naturalWidth) {
    const dx = 90 + 70 * Math.sin(left * 0.02);
    g.drawImage(sky, -dx, 0, w + 180, horizon);
    const offset = Math.floor((((left * s) % w) + w) % w);
    for (const j of [0, 1]) g.drawImage(ground, j * w - offset, horizon, w, h - horizon);
  } else {
    g.fillStyle = "#142e53";
    g.fillRect(0, 0, w, h);
  }
}
function bar(g, x, y, h, s) {
  const bw = Math.max(4, 0.11 * s);
  g.fillStyle = "#08142c";
  g.fillRect(x - bw / 2 - 1, y - h - 1, bw + 2, h + 1);
  g.fillStyle = "#fff";
  g.fillRect(x - bw / 2, y - h, bw, h);
  for (let i = 0; i < h; i += bw * 1.8) {
    g.fillStyle = "#ff583e";
    g.fillRect(x - bw / 2, y - h + i, bw, Math.min(h - i, bw * 0.84));
  }
}
export function draw(el, frame, c, follow, zoom, rival) {
  const [g, w, h] = size(el);
  if (!w || !h) return;
  const rows = frame.lanes,
    n = rows.length,
    front = Math.max(...rows.map((r) => r.x)),
    back = Math.min(...rows.map((r) => r.x)),
    focus = rows[follow],
    mid = focus ? focus.x : (front + back) / 2,
    s = Math.max(3, Math.min(w / 12, h / (n + 2.5), focus ? Infinity : w / (front - back + 6)) * zoom),
    left = mid - (w * 0.43) / s,
    y0 = Math.round(h * 0.49),
    dh = (h - y0) / n,
    world = (focus || rows.find((r) => r.x === front)).law;
  sky(g, w, h, y0, world, left, s);
  for (const [a, b, law] of c.zones || []) {
    const x = (a - left) * s;
    g.fillStyle = ["", "#7146e84d", "#2ce7ff5c", "#ff82004a"][law];
    g.fillRect(x, y0, (b - a) * s, h - y0);
    stroke(g, x, y0, x, h, "#fff9", 2);
  }
  const font = Math.max(12, Math.min(18, w / 85));
  g.font = "900 " + font + "px Race";
  g.textAlign = "center";
  for (let x = Math.max(0, Math.floor(left)); x < left + w / s; x++) {
    if (!rival && x > c.line) break;
    let px = (x - left) * s;
    stroke(g, px, y0, px, h, x % 5 ? "#fff3" : "#fff7", x % 5 ? 1 : 2);
    if (x % (s > 68 ? 1 : s > 25 ? 5 : 10) == 0) {
      g.fillStyle = "#07172dda";
      g.fillRect(px - 25, y0 - 26, 50, 26);
      g.fillStyle = "#fff";
      g.fillText(x + " m", px, y0 - 7);
    }
  }
  if (!rival) {
    const fx = (c.line - left) * s;
    for (let j = 0; j < 2; j++)
      for (let i = 0; i < 32; i++) {
        g.fillStyle = (i + j) % 2 ? "#0a1832" : "white";
        g.fillRect(fx + j * 10, y0 + (i * (h - y0)) / 32, 10, (h - y0) / 32 + 1);
      }
  }
  for (let i = 0; i < n; i++) {
    const r = rows[i],
      ground = y0 + dh * (i + 0.78),
      x = (r.x - left) * s;
    stroke(g, 0, y0 + i * dh, w, y0 + i * dh, "#ffffffdb", 2);
    g.beginPath();
    g.ellipse(x, ground + 0.02 * s, 0.67 * s, 0.045 * s, 0, 0, 2 * Math.PI);
    g.fillStyle = "#03142a68";
    g.fill();
    for (const [a, b] of c.bars || []) bar(g, (a - left) * s, ground, (b * s) / 100, s);
    athlete(g, r, colors[i], left, ground, s);
    if (x < -10 || x > w + 10) {
      g.fillStyle = colors[i];
      g.fillText(x < 0 ? "◀" : "▶", x < 0 ? 18 : w - 18, ground);
    }
  }
}
export async function hero(canvas) {
  const f = await (await fetch("/api/field/gap13.75")).json(),
    b = f.members[1];
  const [r] = await (
    await fetch("/api/pack", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify([b.job]),
    })
  ).json();
  const q = new Int16Array(Uint8Array.from(atob(r.samples), (c) => c.charCodeAt(0)).buffer);
  const frames = [],
    n = 1 + 4 * r.radii.length;
  for (let k = 0, x = 0; k < q.length; k += n) {
    x += q[k] / 4000;
    frames.push({
      x,
      radii: r.radii,
      pose: r.radii.map((_, j) => {
        const o = k + 1 + j * 4;
        return [x + q[o] / 4000, q[o + 1] / 4000, x + q[o + 2] / 4000, q[o + 3] / 4000];
      }),
    });
  }
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  function paint(time) {
    requestAnimationFrame(paint);
    if (!canvas.clientWidth || document.hidden) return;
    const [g, w, h] = size(canvas),
      i = reduced ? frames.findIndex((r) => r.x >= 13.7) : Math.floor(time / 32) % frames.length;
    const s = Math.min(h * 0.375, w * 0.129),
      left = frames[i].x - (0.753 * w) / s;
    sky(g, w, h, h * 0.61, 1, left, s);
    const y = h * 0.835;
    for (let j = 0; j <= 24; j++) stroke(g, (j - left) * s, h * 0.61, (j - left) * s, h, "#fff3", 1);
    for (const [a, b] of r.course.bars) bar(g, (a - left) * s, y, (b * s) / 100, s);
    for (let j = 3; j >= 0; j--) {
      if (i < j * 5) continue;
      g.globalAlpha = j ? 0.32 / j : 1;
      athlete(g, frames[i - j * 5], colors[1], left, y, s);
    }
    g.globalAlpha = 1;
  }
  requestAnimationFrame(paint);
}
