import { h } from "../components/dom.js";

export function create(root) {
  return {
    update(state) {
      root.replaceChildren(h("div", { class: "state empty", role: "status" },
        h("span", { class: "title", text: "No such view" }),
        h("span", {}, `“${state.view}” is not a dashboard view. `, h("a", { href: "/dashboard", "data-view": "overview", text: "Go to the overview" }))));
    },
  };
}
