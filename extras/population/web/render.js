export const $ = (id) => document.getElementById(id),
  clamp = (x, a, b) => Math.max(a, Math.min(b, x));
export const palette = ["#ff8643", "#4ee7ff", "#d59bff"],
  ice = "#6ce5ff",
  gold = "#ffd04e",
  navy = "#041732",
  white = "#f7fcff";
const W = 1920;
let H = 864;
const tile = Array.from({ length: 4 }, (_, k) =>
  [0, 1].map((i) => {
    let im = new Image();
    const file = "/art" + k + "-" + i + ".jpg";
    im.src = window.art?.[file] ?? file;
    return im;
  }),
);
const cn = (id) => $(id).getContext("2d"),
  bg = cn("track"),
  fg = cn("front");
function line(c, x, y, u, v, hue, w = 2) {
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(u, v);
  c.lineWidth = w;
  c.strokeStyle = hue;
  c.stroke();
}
function ellipse(c, x, y, a, b, color) {
  c.fillStyle = color;
  c.beginPath();
  c.ellipse(x, y, a, b, 0, 0, Math.PI * 2);
  c.fill();
}
function polygon(c, p, hue) {
  c.fillStyle = hue;
  c.beginPath();
  for (let i = 0; i < p.length; i += 2) c.lineTo(p[i], p[i + 1]);
  c.closePath();
  c.fill();
}
function ribbon(c, x, y, w, h, hue = navy) {
  polygon(c, [x + 11, y, x + w, y, x + w - 11, y + h, x, y + h], hue);
}
function text(c, x, y, s, size, color = white, align = "left", max = W) {
  c.fillStyle = color;
  c.textAlign = align;
  c.textBaseline = "middle";
  c.font = "italic 900 " + size + "px Race, sans-serif";
  c.fillText(s, x, y, max);
}
function lerp(x, y, z) {
  return x + (y - x) * z;
}
function fmt(a) {
  return a.finish ? "FINISH" : a.failure === "contact" ? "HIT" : a.failure === "fall" ? "FELL" : "DNF";
}

// Decode exactly once. Distances are deltas. All capsule vertices are root-relative.
export function decode(row) {
  const raw = atob(row.samples),
    v = new Int16Array(raw.length / 2),
    u = new Uint8Array(v.buffer);
  for (let i = 0; i < u.length; i++) u[i] = raw.charCodeAt(i);
  const n = 1 + 4 * row.radii.length,
    values = new Float32Array(v.length);
  if (v.length !== row.frames * n) throw Error("Damaged tape");
  let d = 0;
  for (let i = 0; i < v.length; i += n) {
    d += v[i];
    values[i] = d / 4000;
    for (let j = 1; j < n; j++) values[i + j] = v[i + j] / 4000;
  }
  delete row.samples;
  return { ...row, n, values };
}
function position(a, t) {
  const f = Math.min(a.frames - 2, Math.max(0, Math.floor(50 * t))),
    tail = f === a.frames - 2;
  const mix = clamp((t - 0.02 * f) / (tail ? Math.max(0.000001, a.elapsed - 0.02 * f) : 0.02), 0, 1);
  const off = a.n * f;
  a.off = off;
  a.mix = mix;
  return lerp(a.values[off], a.values[off + a.n], mix);
}
function pose(a, px, base, s) {
  const v = a.values,
    i = a.off,
    j = i + a.n,
    o = a.out;
  for (let k = 1; k < a.n; k += 2) {
    o[k - 1] = px + lerp(v[i + k], v[j + k], a.mix) * s;
    o[k] = base - lerp(v[i + k + 1], v[j + k + 1], a.mix) * s;
  }
  return o;
}

// Instanced antialiased capsules, one batch per frame. Fallback draws the same endpoints.
class Crowd {
  constructor() {
    const gl = $("crowd").getContext("webgl2", { alpha: true, antialias: false, premultipliedAlpha: true });
    this.g = gl;
    if (!gl) return;
    const p = gl.createProgram();
    function stage(t, src) {
      const shader = gl.createShader(t);
      gl.shaderSource(shader, "#version 300 es\n" + src);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(p, shader);
    }
    stage(
      gl.VERTEX_SHADER,
      `precision highp float;
 layout(location=0) in vec4 seg;layout(location=1) in vec4 color;layout(location=2) in float radius;
 uniform vec2 size;out vec4 col;out vec2 xy;flat out vec2 limits;
 void main(){
   vec2 a=seg.xy,b=seg.zw;float len=length(b-a);
   vec2 dir=len>0.0001?(b-a)/len:vec2(1,0);
   float w=radius+1.;
   xy=vec2(gl_VertexID>=2?len+w:-w, (gl_VertexID%2==0)?-w:w);
   vec2 q=a+dir*xy.x+vec2(-dir.y,dir.x)*xy.y;
   gl_Position=vec4(2.*q.x/size.x-1.,1.-2.*q.y/size.y,0,1);
   col=color;limits=vec2(len,radius);
 }`,
    );
    stage(
      gl.FRAGMENT_SHADER,
      `precision highp float;in vec4 col;in vec2 xy;flat in vec2 limits;out vec4 frag;
 void main(){float d=length(xy-vec2(clamp(xy.x,0.,limits.x),0.));
 float v=1.-smoothstep(limits.y-.7,limits.y+.7,d);
 vec3 c=mix(col.rgb,vec3(.02,.09,.18),.75*smoothstep(limits.y-1.6,limits.y-.6,d));
 frag=vec4(c,v*col.a);}`,
    );
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    gl.useProgram(p);
    this.size = gl.getUniformLocation(p, "size");
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    for (let k = 0; k < 3; k++) {
      gl.enableVertexAttribArray(k);
      gl.vertexAttribPointer(k, k === 2 ? 1 : 4, gl.FLOAT, false, 36, k * 16);
      gl.vertexAttribDivisor(k, 1);
    }
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    $("crowd").addEventListener("webglcontextlost", (ev) => {
      ev.preventDefault();
      this.g = null;
      $("crowd").hidden = true;
    });
  }
  start(n) {
    this.count = 0;
    if (!this.v || this.v.length < 72 * n) this.v = new Float32Array(n * 72);
  }
  add(a, opacity, s) {
    const v = this.v,
      p = a.out;
    if (!this.g) {
      fg.globalAlpha = opacity;
      for (let j = 0; j < p.length; j += 4)
        line(fg, p[j], p[j + 1], p[j + 2], p[j + 3], a.hue, Math.max(2.5, s * 0.105));
      fg.globalAlpha = 1;
      return;
    }
    for (let k = 0; k < p.length; k += 4) {
      let j = this.count * 9;
      v[j] = p[k];
      v[j + 1] = p[k + 1];
      v[j + 2] = p[k + 2];
      v[j + 3] = p[k + 3];
      v[j + 4] = a.rgb[0];
      v[j + 5] = a.rgb[1];
      v[j + 6] = a.rgb[2];
      v[j + 7] = opacity;
      v[j + 8] = Math.max(1.8, s * (k === 0 ? 0.082 : 0.056));
      this.count++;
    }
  }
  flush() {
    const g = this.g;
    if (!g) return;
    g.viewport(0, 0, W, H);
    g.uniform2f(this.size, W, H);
    g.clear(g.COLOR_BUFFER_BIT);
    if (this.count) {
      g.bufferData(g.ARRAY_BUFFER, this.v.subarray(0, 9 * this.count), g.STREAM_DRAW);
      g.drawArraysInstanced(g.TRIANGLE_STRIP, 0, 4, this.count);
    }
  }
}
const crowd = new Crowd();
export const graphics = () => (crowd.g ? "WebGL 2" : "Canvas 2D");
function detailed(a, s, weak) {
  const cat = a.course.body === "cat",
    p = a.out,
    c = fg;
  function bone(j, w, color) {
    const [x, y, u, v] = p.subarray(j * 4, j * 4 + 4);
    line(c, x, y, u, v, navy, w + 3.5);
    line(c, x, y, u, v, color, w);
  }
  const start = cat ? 2 : 1;
  for (let j of [3, 4, 5, 0, 1, 2]) {
    const k = start + j,
      w = Math.max(3.2, s * [0.115, 0.093, 0.1][j % 3]);
    bone(k, w, weak && ((cat && j < 3) || (!cat && j >= 3)) ? gold : j % 3 === 1 ? "#6c87a0" : a.hue);
  }
  bone(0, Math.max(4, s * (cat ? 0.155 : 0.18)), a.hue);
  if (cat) bone(1, Math.max(3.5, 0.124 * s), a.hue);
  for (let j = 0; j < 4; j += 2) {
    ellipse(c, p[j], p[j + 1], 0.09 * s, 0.09 * s, navy);
    ellipse(c, p[j], p[j + 1], 0.044 * s, 0.044 * s, white);
  }
  const [x, y, u, v] = p.subarray(cat ? 4 : 0, cat ? 8 : 4),
    r = Math.max(5.2, s * (cat ? 0.16 : 0.149));
  c.save();
  c.translate(u, v);
  c.rotate(Math.atan2(v - y, u - x) + (cat ? 0 : Math.PI / 2));
  c.scale(r, r);
  if (cat)
    for (let x of [-0.65, 0.28]) {
      polygon(c, [x - 0.38, -0.2, x - 0.28, -1.86, x + 0.67, -0.63], navy);
      polygon(c, [x - 0.13, -0.5, x - 0.1, -1.32, x + 0.34, -0.61], a.hue);
    }
  ellipse(c, 0, 0, 1.21, 1.21, navy);
  ellipse(c, 0, 0, 1, 1, a.hue);
  line(c, -0.24, -0.05, 0.72, -0.06, navy, 0.8);
  ellipse(c, 0.5, -0.04, 0.17, 0.17, gold);
  c.restore();
}

let background;
function stadium(left, s, world, grounds, course, y0) {
  const c = bg,
    [sky, ground] = tile[world];
  if (!sky.naturalWidth || !ground.naturalWidth) return;
  // At a fixed camera the entire illustrated layer is invariant. Leave that
  // canvas in the compositor rather than resampling two textures every frame.
  if (
    background?.course === course &&
    background.left === left &&
    background.s === s &&
    background.world === world &&
    background.height === H &&
    background.lanes === grounds.length
  )
    return;
  background = { course, left, s, world, height: H, lanes: grounds.length };
  const h = H - y0,
    dx = clamp(44 + left * 0.8, 0, 170);
  c.drawImage(sky, -dx, 0, W + 180, y0);
  const shift = (((left * s) % W) + W) % W;
  for (let j = 0; j < 2; j++) c.drawImage(ground, Math.round(-shift) + j * W, y0, W, h);
  const edge = [y0, ...grounds.slice(0, -1).map((y) => y + (h / grounds.length) * 0.2), H - 2];
  for (let y of edge) line(c, 0, y, W, y, white, 4);
  for (const [a, b, law] of course.zones || []) {
    const x = (a - left) * s;
    c.fillStyle = ["", "#5447d199", "#15d8ff88", "#ffbe4155"][law];
    c.fillRect(x, y0, (b - a) * s, h);
    for (let v of [x, (b - left) * s]) line(c, v, y0, v, H, "#ffffff99", 2);
    ribbon(c, x + 2, y0 - 39, (b - a) * s - 4, 31);
    text(
      c,
      x + ((b - a) * s) / 2,
      y0 - 23,
      ["", "MOON", "ICE", "DRIVE"][law],
      20,
      white,
      "center",
      Math.max(1, (b - a) * s - 18),
    );
  }
  const inc = s < 22 ? 10 : 5;
  for (let m = 0; m <= course.line; m += inc) {
    let x = (m - left) * s;
    if (x < 0 || x > W) continue;
    if (!m) line(c, x, y0, x, H, white, 8);
    for (const y of edge.slice(1)) line(c, x - 3, y - 13, x, y - 28, "#ffffffba", 4);
    if (
      (course.line - m) * s > 97 &&
      !course.zones?.some(([a, b]) => (m - a) * s > -40 && (m - b) * s < 40)
    ) {
      ribbon(c, x - 37, y0 - 39, 74, 30, navy + "de");
      text(c, x, y0 - 23, m + " m", 19, white, "center");
    }
  }
  const finish = (course.line - left) * s;
  if (finish < W + 22 && finish >= 0) {
    for (let j = 0; j < h / 12; j++)
      for (let k = 0; k < 2; k++) {
        c.fillStyle = (j + k) % 2 === 0 ? white : navy;
        c.fillRect(finish + k * 12, y0 + 12 * j, 12, 12);
      }
    ribbon(c, finish - 48, y0 - 36, 109, 34);
    text(c, finish + 6, y0 - 18, "FINISH", 20, gold, "center");
  }
  const shade = c.createLinearGradient(0, H - 44, 0, H);
  shade.addColorStop(0, "#04152800");
  shade.addColorStop(1, "#04152855");
  c.fillStyle = shade;
  c.fillRect(0, H - 44, W, 44);
  for (let y of grounds) {
    for (const [x0, cm] of course.bars || []) {
      const x = (x0 - left) * s,
        z = y - (cm * s) / 100,
        w = Math.max(4, 0.11 * s);
      line(c, x, y, x, z, navy, w + 4);
      line(c, x, y, x, z, gold, w);
      line(c, x - 6, z, x + 6, z, white, 3);
      if (y === grounds.at(-1)) {
        ribbon(c, x - 48, H - 24, 96, 23, navy + "dd");
        text(c, x, H - 12, x0.toFixed(2) + " m", 17, white, "center");
      }
    }
  }
}

function makeCamera(list, end) {
  const camera = [];
  let left = -7,
    span = 40;
  for (let i = 0; i <= Math.ceil(end * 25); i++) {
    let lo = Infinity,
      hi = -Infinity,
      min = Infinity;
    for (const a of list) {
      let d = position(a, i / 25);
      min = Math.min(min, d);
      if (a.elapsed >= i / 25) {
        lo = Math.min(lo, d);
        hi = Math.max(hi, d);
      }
    }
    if (lo === Infinity) {
      camera.push(camera.at(-1) || [-7, 40]);
      continue;
    }
    if (!Number.isFinite(lo)) lo = min;
    const width = Math.max(40, (hi - lo + 4) / 0.78);
    span = Math.max(width * 0.99, lerp(span, width, 0.09));
    left = clamp(
      lerp(left, Math.min(lo - span * 0.14, Math.max(-7, hi - 0.625 * span)), 0.18),
      hi - span * 0.88,
      lo - span * 0.1,
    );
    camera.push([left, span]);
  }
  return camera;
}
export class Field {
  constructor(list) {
    this.list = list;
    this.main = list.filter((a) => !a.ghost);
    this.course = this.main[0].course;
    this.end = Math.max(...list.map((a) => a.elapsed));
    this.camera = makeCamera(list, this.end);
    for (const a of list) {
      a.out = new Float32Array(a.n - 1);
    }
  }
  hit(x, y) {
    let selected = null,
      best = 55;
    for (const a of this.main) {
      let d = Math.hypot(a.px - x, (a.base - a.top) / 2 + a.top - y);
      if (d < best) {
        best = d;
        selected = a;
      }
    }
    return selected;
  }
  draw(t, opt) {
    const box = $("stadium").getBoundingClientRect();
    const ht = Math.round((box.height * W) / box.width);
    if (ht !== H && ht > 0) {
      H = ht;
      for (let id of ["track", "crowd", "front"]) $(id).height = H;
    }
    const c = fg,
      cse = this.course,
      main = this.main,
      all = this.list;
    c.clearRect(0, 0, W, H);
    c.lineCap = "round";
    const k = Math.floor(t * 25),
      a0 = this.camera[k],
      a1 = this.camera[k + 1] || a0;
    let [left, span] = a0.map((x, i) => lerp(x, a1[i], t * 25 - k));
    const lanes = opt.stack ? 1 : Math.max(...main.map((a) => a.band)) + 1;
    const y0 = Math.round(H * 0.424),
      height = (H - y0) / lanes;
    if (opt.camera === "course" || cse.line <= 24) {
      span = cse.line / 0.78;
      left = -span * 0.13;
    }
    const target = main.find((a) => opt.focus.includes(a.uid)) || main[0];
    if (opt.camera === "follow") {
      span = lanes === 1 ? 13 : Math.max(18, (2.35 * W) / height);
      left = position(target, t) - span * 0.43;
    }
    const s = W / span,
      grounds = Array.from({ length: lanes }, (_, i) => y0 + (i + 0.8) * height);
    let best = 0,
      finished = 0,
      dnf = 0,
      active = 0;
    for (let a of all) {
      a.d = position(a, t);
      a.px = (a.d - left) * s;
      a.base = grounds[opt.stack ? 0 : a.band] ?? grounds[0];
      a.done = t >= a.elapsed - 0.00001;
      if (!a.ghost) {
        if (!a.done) active++;
        else if (a.finish) finished++;
        else dnf++;
        if (!a.done || a.finish) best = Math.max(best, a.d);
      }
    }
    const law = (d) => cse.zones?.find(([x, y]) => x <= d && d < y)?.[2] || 0;
    const world = law(best);
    stadium(left, s, world, grounds, cse, y0);
    crowd.start(all.length);
    const faces = new Map(),
      details = [],
      markers = [],
      bins = new Uint16Array(96);
    for (let a of all) {
      const { px, base } = a;
      if (!a.ghost) bins[clamp(Math.floor((a.d * 95) / cse.line), 0, 95)]++;
      if (px < -s * 2 || px > W + 2 * s) continue;
      const full = !a.ghost && (opt.focus.includes(a.uid) || main.length <= 3);
      if (a.done && !a.finish && !full && opt.fails) {
        if (!a.ghost) markers.push(px, base);
        continue;
      }
      const p = pose(a, px, base, s);
      a.top = base;
      for (let j = 1; j < p.length; j += 2) a.top = Math.min(a.top, p[j]);
      if (full) {
        details.push(a);
        continue;
      }
      if (!opt.stack && !a.ghost && !a.done && !faces.has(a.band)) faces.set(a.band, a);
      crowd.add(a, a.ghost ? 0.32 : opt.opacity * (a.done && !a.finish ? 0.55 : 1), s);
    }
    crowd.flush();
    // A detailed exemplar per occupied band, always chosen by stable roster order.
    // No labels or opaque exemplars in the unfiltered superimposed view.
    if (!opt.focus.length)
      for (const a of faces.values()) {
        fg.globalAlpha = Math.min(0.9, opt.opacity * 2.6);
        detailed(a, s, law(a.d) === 3);
        fg.globalAlpha = 1;
      }
    if (markers.length) {
      c.fillStyle = "#ffcc78bc";
      for (let k = 0; k < markers.length; k += 2) c.fillRect(markers[k], markers[k + 1] + 5, 2, 9);
    }
    if (opt.trails)
      for (const a of details) {
        c.globalAlpha = 0.6;
        for (let j = 1; j <= 14 && t > j * 0.04; j++) {
          const x = (position(a, t - j * 0.04) - left) * s;
          ellipse(c, x, a.base - 4, 3, 3, a.hue);
        }
        position(a, t);
        c.globalAlpha = 1;
      }
    const occupied = [];
    for (const a of details) {
      ellipse(c, a.px, a.base + 3, 0.69 * s, Math.max(2, 0.06 * s), "#08112c65");
      detailed(a, s, law(a.d) === 3);
      let x = clamp(a.px, 132, W - 132),
        y = Math.max(105, a.top - 27);
      for (
        let k = 0;
        k < 4 && occupied.some(([xx, yy]) => Math.abs(x - xx) < 250 && Math.abs(y - yy) < 38);
        k++
      )
        y -= 39;
      occupied.push([x, y]);
      const word = a.done && !opt.blind ? fmt(a) : a.d.toFixed(1) + " m";
      ribbon(c, x - 125, y - 16, 250, 34);
      text(c, x - 109, y + 1, a.label, 20, a.hue, "left", 145);
      text(c, x + 106, y + 1, word, 18, white, "right", 70);
    }
    if (opt.density) {
      const max = Math.max(...bins, 1);
      c.fillStyle = "#72faffad";
      for (let j = 0; j < bins.length; j++)
        c.fillRect(((j * cse.line) / 96 - left) * s, y0 - 1, (cse.line * s) / 96 - 1, (-bins[j] * 90) / max);
    }
    ribbon(c, -20, 0, 558, 93);
    for (let k = 0; k < 3; k++)
      polygon(c, [24 + k * 24, 71, 47 + k * 24, 22, 65 + k * 24, 22, 42 + k * 24, 71], palette[k]);
    text(c, 129, 31, opt.title.toUpperCase(), 29, white, "left", 370);
    text(c, 129, 65, opt.sub, 21, gold, "left", 370);
    const count = opt.blind ? "PREDICTION OPEN" : finished + " IN    " + active + " LIVE    " + dnf + " OUT";
    ribbon(c, W - 487, 0, 530, 64);
    text(c, W - 455, 33, count, 22, ice, "left", 283);
    text(c, W - 29, 33, t.toFixed(2) + " s", 30, white, "right");
    if (world) {
      ribbon(c, W / 2 - 155, 0, 310, 49);
      text(c, W / 2, 25, "LEADER  /  " + ["", "LOW GRAVITY", "ICE", "WEAK DRIVE"][world], 21, gold, "center");
    }
    if (!opt.stack && main.length > 3)
      grounds.forEach((y, i) => {
        ribbon(c, -24, y - 39, 169, 35);
        text(c, 13, y - 21, opt.bands[i] || "", 19, opt.bandColors[i] || white, "left", 115);
      });
    return { active, finished, dnf };
  }
}
