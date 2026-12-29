// The existing portable player is a replay reader here. Only this allowlist is exposed.
const members = new Map();
window.portable = async (path, batch) => {
  if (!["catalog", "evidence", "pack"].includes(path) && !/^field\/[\w.-]+$/.test(path))
    throw Error("Prepared races only");
  const res = await fetch(
    "/api/" + path,
    batch
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(batch) }
      : {},
  );
  if (!res.ok) throw Error("Unavailable recording");
  const data = await res.json();
  if (data.members) {
    members.set(data.key, data.members);
    document.getElementById("version").textContent = data.version.toUpperCase() + " · REPLAY";
  }
  return data;
};
const style = document.createElement("style");
style.textContent = `
#director,#help,#custom,#refresh,#full,.brand {display:none!important}
header{padding:5px 2vw;min-height:0} #version{color:#ffcf52;font-size:12px;font-weight:900;letter-spacing:.13em}
#transfer{color:#63dffe}#queue{display:none} #race{max-width:28vw}
@media(min-width:1100px){body:not(.cinema) #stadium{height:clamp(220px,calc(100dvh - 470px),42vw)}}
@media(min-width:1100px) and (max-height:930px){body:not(.cinema) #stadium{height:clamp(175px,calc(100dvh - 422px),40vw)}}
`;
document.head.append(style);
const badge = document.createElement("span");
badge.id = "version";
document.querySelector("header").prepend(badge);
const link = document.createElement("button");
link.id = "transfer";
link.textContent = "Race selected athlete live ↗";
document.querySelector(".tools").appendChild(link);
link.onclick = () => {
  const key = document.querySelector("#race").value,
    uid = document.querySelector("#pick").value;
  const r = members.get(key)?.find((m, i) => uid === m.id + ":" + i);
  if (r?.live) parent.postMessage({ use: r.live, course: r.course }, location.origin);
};
window.addEventListener(
  "keydown",
  (e) => {
    if (e.target.matches("input,textarea") || document.querySelector("dialog[open]")) return;
    if (["h", "f"].includes(e.key.toLowerCase())) {
      e.stopImmediatePropagation();
      parent.postMessage({ key: e.key.toLowerCase() }, location.origin);
    }
  },
  true,
);

// The library links directly to a policy. Stored fields can contain the same
// policy on multiple starts. Focus its first listed start without altering the field.
const params = new URLSearchParams(location.search);
if (params.has("entry")) {
  const select = document.getElementById("pick");
  const focus = new MutationObserver(() => {
    const key = document.getElementById("race").value;
    if (key !== params.get("field")) return focus.disconnect();
    const rows = members.get(key);
    const index = rows?.findIndex((r) => r.live === params.get("entry"));
    if (!(index >= 0)) return focus.disconnect();
    const row = rows[index],
      uid = row.id + ":" + index;
    const sample = document.getElementById("sample");
    if (row.width === 0 && sample.value !== "frozen" && !sample.hidden) {
      sample.value = "frozen";
      sample.dispatchEvent(new Event("change"));
      return;
    }
    focus.disconnect();
    if ([...select.options].some((v) => v.value === uid)) {
      select.value = uid;
      document.getElementById("pin").click();
    } else {
      badge.textContent += " · Selected checkpoint outside this field";
    }
  });
  focus.observe(select, { childList: true });
}
