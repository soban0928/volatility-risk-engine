// Form controls: segmented buttons, select, model chips. All are native buttons or selects, so
// they are keyboard-operable and announce their state.
import { h, key } from "./dom.js";

/** Segmented control. options: [{value, label, title?}] */
export function segmented({ label, value, options, onChange, className = "", testid }) {
  return h(
    "div",
    { class: `seg ${className}`, role: "group", "aria-label": label, "data-testid": testid },
    options.map((o) =>
      h("button", {
        type: "button",
        "data-value": o.value,
        "aria-pressed": String(o.value === value),
        title: o.title,
        disabled: o.disabled,
        text: o.label,
        onClick: () => o.value !== value && onChange(o.value),
      }),
    ),
  );
}

export function select({ label, value, options, onChange, testid }) {
  const id = `sel-${label.toLowerCase().replace(/\W+/g, "-")}`;
  const el = h(
    "select",
    { class: "select", id, "data-testid": testid, onChange: (e) => onChange(e.target.value) },
    options.map((o) => h("option", { value: o.value, selected: o.value === value, text: o.label })),
  );
  return h("div", { class: "control" }, h("label", { class: "control-label", for: id, text: label }), el);
}

/** Toggle chips for model visibility. At least one model stays visible. */
export function modelChips({ models, selected, colour, line, onChange }) {
  return h(
    "div",
    { class: "chips", role: "group", "aria-label": "Models shown", "data-testid": "model-chips" },
    models.map((m) => {
      const on = selected.includes(m);
      return h(
        "button",
        {
          type: "button",
          class: "chip",
          "data-model": m,
          "aria-pressed": String(on),
          title: on ? `Hide ${m}` : `Show ${m}`,
          onClick: () => {
            const next = on ? selected.filter((x) => x !== m) : models.filter((x) => selected.includes(x) || x === m);
            if (next.length) onChange(next);
          },
        },
        key(colour(m), line(m)),
        h("span", { class: "label", text: m }),
      );
    }),
  );
}
