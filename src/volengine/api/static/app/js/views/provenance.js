// Provenance: where every number comes from. Snapshot, config hashes, the governance record
// (tags, commits, environment) of the real research run, the stored artifacts with their code
// commit and environment, date ranges, an on-demand integrity check (every listed file hashed
// against its manifest), reproducibility notes and data limitations.
import { h } from "../components/dom.js";
import { section, context, ident } from "../components/panels.js";
import { dataTable } from "../components/table.js";
import { empty, fill, loading, error } from "../components/states.js";
import { endpoints } from "../api.js";
import { fmt } from "../format.js";

const ENV_KEYS = ["python", "numpy", "pandas", "pyarrow", "scipy", "statsmodels", "arch", "xgboost", "yfinance", "volengine"];

export function create(root, { health, demo }) {
  let last = null;
  let seq = 0;

  function render(s) {
    const my = ++seq;
    const isCurrent = () => my === seq;
    const prov = () => endpoints.provenance(s.period);
    const snapEl = h("div", { class: "panel" });
    const govEl = h("div", { class: "panel" });
    const rangesEl = h("div", { class: "panel" });
    const integEl = h("div", { class: "panel" });
    const artEl = h("div", { class: "panel" });
    const envEl = h("div", { class: "panel" });

    root.replaceChildren(h("div", { class: "grid", "data-testid": "provenance" },
      section({ title: "Snapshot and configuration", span: 6, testid: "pv-snapshot" }, snapEl),
      section({ title: "Date ranges", sub: "per experiment", span: 6, testid: "pv-ranges" }, rangesEl),
      section({ title: demo ? "Demonstration build" : "Release governance", span: 12, testid: "pv-governance" }, govEl),
      section({ title: "Integrity check", sub: `${s.period} artifacts`, span: 6, testid: "pv-integrity" }, integEl),
      section({ title: "Software environment", sub: "as recorded in the artifact manifests", span: 6, testid: "pv-env" }, envEl),
      section({ title: "Stored artifacts", sub: `${s.period} period · every value on these pages is read from one of these`, span: 12, testid: "pv-artifacts" }, artEl),
      h("div", { class: "span-12 side" },
        context("Reproducibility",
          demo
            ? h("p", {}, "The demonstration data is generated from a fixed seed by src/volengine/demo.py and then run through the unchanged research pipeline. Rebuilding produces the same series; artifact hashes are verified exactly as for the research artifacts.")
            : h("p", {}, "The data snapshot is the reproducibility anchor: it is hashed, and every artifact records the snapshot, config hash, code commit and package versions that produced it. The raw data is not distributed with the repository."),
          demo ? null : h("p", {}, "Re-downloading from the original source does not reproduce the snapshot byte for byte: the provider revises adjusted history. Results are reproducible from the stored snapshot, not from a fresh download."),
          h("p", {}, "XGBoost is run single-threaded with fixed seeds. Floating-point results can still differ slightly across platforms and library versions; the recorded environment is the reference.")),
        demo ? null : context("Data limitations",
          h("ul", { class: "plain-list" },
            h("li", { text: "Prices come from an unofficial source that revises adjusted history." }),
            h("li", { text: "Two sector ETFs were carved out of older ones, so those have composition breaks at their launch dates." }),
            h("li", { text: "The sector universe is chosen with hindsight; it is not a point-in-time universe." }),
            h("li", { text: "The holdout is untouched by the code, but not by the designer's knowledge of how markets behaved after the snapshot window." })))),
    ));

    fill(snapEl, prov, (p) => h("div", { class: "panel-body" }, h("dl", { class: "kv kv-wide" },
      h("dt", { text: "Snapshot" }), h("dd", {}, ident(p.snapshot_id, 40)),
      h("dt", { text: "Last session (D_end)" }), h("dd", { class: "num", text: fmt.date(health.snapshot_date) }),
      h("dt", { text: "Holdout start" }), h("dd", { class: "num", text: fmt.date(p.holdout_start) }),
      ...Object.entries(p.config_hash).flatMap(([k, v]) => [h("dt", { text: `Config hash · ${k}` }), h("dd", {}, ident(v, 16))]),
      h("dt", { text: "Periods served" }), h("dd", { text: health.periods_available.join(", ") }),
      h("dt", { text: "Data" }), h("dd", { text: demo ? "Synthetic, generated from a fixed seed" : "Market data snapshot (not redistributed)" }))), { lines: 5, isCurrent });

    fill(govEl, prov, (p) => {
      if (demo) {
        return h("div", { class: "panel-body" }, h("p", {}, "These artifacts were produced by the research pipeline from synthetic data. No research tags, holdout log or release record applies to them, so none is shown."),
          h("p", { class: "muted small", text: "The demonstration bypasses only the holdout git-tag gate; artifact validation is unchanged." }));
      }
      if (!p.governance) return empty("No governance record", "The loaded artifacts are not the ones the release record describes, so it is not shown.");
      return [dataTable([
        { key: "label", label: "Item" },
        { key: "value", label: "Value", render: (r) => {
          const m = /^(.*?)\s*→\s*([0-9a-f]{12,})$/.exec(r.value);
          if (m) return h("span", { class: "wrap" }, h("span", { class: "mono small", text: `${m[1]} → ` }), ident(m[2], 12));
          if (/^[0-9a-f]{12,}$/.test(r.value)) return ident(r.value, 12);
          return h("span", { class: "mono small wrap", text: r.value });
        } },
        { key: "source", label: "Source", render: (r) => h("span", { class: "muted small", text: r.source }) },
      ], { rows: p.governance.items, caption: "Release governance", testid: "table-pv-governance" }),
      h("div", { class: "panel-foot", text: p.governance.note })];
    }, { isCurrent });

    fill(rangesEl, () => endpoints.experiments(s.period), (ex) => dataTable([
      { key: "experiment", label: "Experiment" },
      { key: "first_session", label: "First session", numeric: true, format: fmt.date },
      { key: "development_end", label: "Development end", numeric: true, format: fmt.date },
      { key: "holdout_start", label: "Holdout start", numeric: true, format: fmt.date },
      { key: "holdout_served", label: "Holdout", render: (r) => (r.holdout_served ? "yes" : "no") },
    ], { rows: ex.items || ex, caption: "Date ranges", testid: "table-pv-ranges" }), { isCurrent });

    const runIntegrity = () => {
      integEl.replaceChildren(loading(3));
      endpoints.integrity(s.period).then((r) => {
        if (!isCurrent()) return;
        const bad = r.artifacts.filter((a) => a.mismatched && a.mismatched.length);
        integEl.replaceChildren(h("div", { class: "panel-body" },
          h("div", { class: `verdict ${r.ok ? "ok" : "fail"}`, "data-testid": "integrity-verdict", role: "status" },
            h("strong", { text: r.ok ? "All hashes match" : "Mismatch found" }),
            ` · ${fmt.count(r.files_checked)} files in ${fmt.count(r.artifacts.length)} artifacts; ${fmt.count(r.mismatches)} mismatched; ${fmt.count(r.snapshot_problems)} snapshot problems.`),
          bad.length ? h("ul", { class: "plain-list" }, bad.map((a) => h("li", { text: `${a.group} ${a.id}: ${a.mismatched.join(", ")}` }))) : null,
          h("p", { class: "muted small", text: "Every file listed in every loaded manifest is re-hashed (SHA-256) and compared with the hash recorded when it was written. The snapshot's own manifest is verified too." }),
          h("button", { type: "button", class: "btn", onClick: runIntegrity, text: "Run again" })));
      }).catch((e) => { if (isCurrent()) integEl.replaceChildren(error(e, runIntegrity) || ""); });
    };
    integEl.replaceChildren(h("div", { class: "panel-body" },
      h("p", { text: "Re-hash every stored artifact file and compare it with its manifest. Artifacts were already verified when the server loaded them; this repeats the check on demand." }),
      h("button", { type: "button", class: "btn primary", "data-testid": "run-integrity", onClick: runIntegrity, text: "Verify hashes" })));

    fill(artEl, prov, (p) => {
      const rows = p.artifacts.map((a) => ({
        group: a.group, id: a.id, role: a.role, created: a.created_utc, commit: a.code && a.code.commit, dirty: a.code && a.code.dirty,
        files: a.content_sha256 ? Object.keys(a.content_sha256).length : null, holdout: a.includes_holdout,
      }));
      const missing = Object.entries(p.missing || {});
      return [dataTable([
        { key: "group", label: "Group" },
        { key: "id", label: "Artifact", render: (r) => ident(r.id, 30) },
        { key: "role", label: "Role", render: (r) => r.role || h("span", { class: "muted", text: "–" }) },
        { key: "created", label: "Created (UTC)", numeric: true, format: (v) => (v ? v.slice(0, 16).replace("T", " ") : "–") },
        { key: "commit", label: "Commit", render: (r) => (r.commit ? ident(r.commit, 10) : "–") },
        { key: "files", label: "Content hashes", numeric: true, title: "Content hashes listed in this endpoint; every file is checked by the integrity check either way", render: (r) => (r.files === null ? h("span", { class: "muted", title: "Not exposed by this manifest version; covered by the integrity check", text: "–" }) : String(r.files)) },
        { key: "holdout", label: "Holdout rows", render: (r) => (r.holdout ? "yes" : "no") },
      ], { rows, caption: "Stored artifacts", testid: "table-pv-artifacts" }),
      missing.length ? h("div", { class: "panel-foot", text: `Not served for this period: ${missing.map(([k, v]) => `${k} (${v})`).join("; ")}.` }) : null];
    }, { isCurrent });

    fill(envEl, prov, (p) => {
      const envs = new Map();
      let unrecorded = 0;
      for (const a of p.artifacts) {
        const e = a.environment || {};
        if (!ENV_KEYS.some((x) => e[x])) { unrecorded += 1; continue; }
        const k = JSON.stringify(ENV_KEYS.map((x) => e[x] || null));
        if (!envs.has(k)) envs.set(k, { e, n: 0 });
        envs.get(k).n += 1;
      }
      const list = [...envs.values()];
      if (!list.length) return empty("No environment recorded", "");
      const keys = ENV_KEYS.filter((x) => list.some((v) => v.e[x]));
      return [dataTable([
        { key: "pkg", label: "Package" },
        ...list.map((v, i) => ({ key: `v${i}`, label: list.length > 1 ? `Set ${i + 1} (${v.n})` : `All ${v.n} artifacts`, numeric: true })),
      ], { rows: keys.map((k) => Object.fromEntries([["pkg", k], ...list.map((v, i) => [`v${i}`, v.e[k] || "–"])])), caption: "Software environment", testid: "table-pv-env" }),
      h("div", { class: "panel-foot", text: `${list.length > 1 ? "Artifacts written at different stages recorded different package sets; each column is one distinct set. " : ""}${unrecorded ? `${unrecorded} artifact manifests record no package versions.` : ""}` })];
    }, { isCurrent });
  }

  return {
    update(s) {
      if (s.period === last) return;
      last = s.period;
      render(s);
    },
  };
}
