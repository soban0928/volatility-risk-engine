// Loading, empty and error states. Every asynchronous panel uses one of these while it has no
// data, so a failure is always visible and recoverable.
import { h } from "./dom.js";
import { describeError } from "../errors.js";

export function loading(lines = 4, height = null) {
  const box = h("div", { class: "state loading", role: "status", "aria-live": "polite", "data-state": "loading" },
    h("span", { class: "visually-hidden", text: "Loading" }));
  box.style.width = "100%";
  if (height) {
    box.append(h("div", { class: "skeleton", style: { height: `${height}px`, width: "100%" } }));
  } else {
    for (let i = 0; i < lines; i++) {
      box.append(h("div", { class: "skeleton sk-line", style: { width: `${90 - i * 12}%` } }));
    }
  }
  return box;
}

export function empty(title, text) {
  return h("div", { class: "state empty", role: "status", "data-state": "empty" },
    h("span", { class: "title", text: title }), text ? h("span", { text }) : null);
}

/** An error message with an optional retry. Returns null for superseded (aborted) requests. */
export function error(err, retry) {
  const d = describeError(err);
  if (!d) return null;
  return h("div", { class: "state error", role: "alert", "data-state": "error" },
    h("span", { class: "title", text: d.title }),
    h("span", { text: d.text }),
    retry ? h("button", { class: "btn", type: "button", text: "Retry", onClick: retry }) : null);
}

/**
 * Fill a container asynchronously: loading, then render(data), or an error with Retry.
 * `load` is a function (not a promise) so that Retry requests the data again. `isCurrent`
 * guards against a superseded selection overwriting a newer one.
 */
export function fill(el, load, render, { lines = 4, height = null, isCurrent = () => true } = {}) {
  const run = () => {
    el.replaceChildren(loading(lines, height));
    return load()
      .then((data) => {
        if (!isCurrent()) return;
        const out = render(data);
        el.replaceChildren(...(Array.isArray(out) ? out : [out]).filter(Boolean));
      })
      .catch((e) => {
        if (!isCurrent()) return;
        const msg = error(e, run);
        if (msg) el.replaceChildren(msg);
      });
  };
  return run();
}
