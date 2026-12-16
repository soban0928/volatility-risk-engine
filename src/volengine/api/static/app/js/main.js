// Entry point: read the served dataset's identity, then build the shell, store and views.
import { DEFAULTS, createStore } from "./state.js";
import { createShell } from "./shell.js";
import { find, moduleFor, interceptLinks } from "./router.js";
import { endpoints } from "./api.js";
import * as notFound from "./views/notfound.js";

async function start() {
  let health = null;
  try { health = await endpoints.health("development"); } catch { /* views show the error */ }
  if (health && health.market_asset) DEFAULTS.asset = health.market_asset;
  const store = createStore();
  const ctx = createShell(document.getElementById("root"), store, health);
  interceptLinks(store);
  const app = { store, health, demo: ctx.demo, market: ctx.market };

  let current = null; // {id, instance}
  function show(state, changed) {
    const v = find(state.view);
    const id = v ? v.id : "__notfound";
    if (!current || current.id !== id) {
      if (current && current.instance.destroy) current.instance.destroy();
      ctx.view.replaceChildren();
      const mod = v ? moduleFor(v) : notFound;
      current = { id, instance: mod.create(ctx.view, { ...app, view: v }) };
      current.instance.update(state, Object.keys(state));
    } else {
      current.instance.update(state, changed);
    }
  }
  store.subscribe(show);
  show(store.get(), Object.keys(store.get()));
}

start();
