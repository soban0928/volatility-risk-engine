// Layout pieces: sections, framed panels, context panels (Concept B), metric strips and the
// research conclusion block.
import { h } from "./dom.js";

/** A titled section without a frame. */
export function section({ title, sub, aside, span = 12, id, testid }, ...body) {
  return h(
    "section",
    { class: `section span-${span}`, id, "aria-labelledby": id ? `${id}-h` : null, "data-testid": testid },
    h("div", { class: "section-head" },
      h("h2", { id: id ? `${id}-h` : null, text: title }),
      sub ? h("span", { class: "sub", text: sub }) : null,
      aside ? h("span", { class: "aside" }, aside) : null),
    ...body,
  );
}

export function panel(body, foot) {
  return h("div", { class: "panel" }, body, foot ? h("div", { class: "panel-foot" }, foot) : null);
}

export function context(title, ...body) {
  return h("aside", { class: "context", "aria-label": title }, h("h3", { text: title }), ...body);
}

/** items: [{label, value, note?, key?}] */
export function metricStrip(items, testid) {
  return h("div", { class: "metrics", "data-testid": testid },
    items.map((m) => h("div", { class: "metric" },
      h("div", { class: "label" }, m.key || null, m.label),
      h("div", { class: "value", text: m.value }),
      m.note ? h("div", { class: "note", text: m.note }) : null)));
}

export function claim({ eyebrow, lead, detail, status }) {
  return h("div", { class: "claim", "data-testid": "conclusion" },
    eyebrow ? h("div", { class: "eyebrow", text: eyebrow }) : null,
    h("p", { class: "lead" }, status ? h("span", { class: `status ${status}` }) : null, status ? " " : null, lead),
    detail ? h("p", { class: "detail", text: detail }) : null);
}

/** A long identifier: shortened, the full value as tooltip and a copy button. */
export function ident(value, n = 16) {
  if (!value) return h("span", { class: "muted", text: "–" });
  const full = String(value);
  const btn = h("button", {
    type: "button", class: "copy", title: "Copy the full value", "aria-label": `Copy ${full}`, text: "Copy",
    onClick: () => {
      const done = () => { btn.textContent = "Copied"; setTimeout(() => { btn.textContent = "Copy"; }, 1200); };
      if (navigator.clipboard) navigator.clipboard.writeText(full).then(done, () => { btn.textContent = "Select and copy"; });
    },
  });
  return h("span", { class: "ident" }, h("code", { title: full, text: full.length > n ? `${full.slice(0, n)}…` : full }), btn);
}

/** Reading-width prose block. */
export function prose(...body) {
  return h("div", { class: "prose" }, ...body);
}
