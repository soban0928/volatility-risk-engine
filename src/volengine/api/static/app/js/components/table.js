// Data table with optional client-side sorting of already-served rows. Numeric columns and
// their headers are right-aligned; numbers use tabular figures.
import { h, clear } from "./dom.js";

/**
 * columns: [{key, label, numeric?, format?(v,row), render?(row), sortValue?(row), title?}]
 * options: {rows, caption, sort: {key, dir}, rowClass?(row), testid}
 */
export function dataTable(columns, { rows, caption, sort = null, rowClass, testid } = {}) {
  const wrap = h("div", { class: "table-wrap", "data-testid": testid });
  let current = sort;

  const sorted = () => {
    if (!current) return rows;
    const col = columns.find((c) => c.key === current.key);
    const val = (r) => (col.sortValue ? col.sortValue(r) : r[col.key]);
    const dir = current.dir === "desc" ? -1 : 1;
    return [...rows].sort((a, b) => {
      const x = val(a), y = val(b);
      if (x === y) return 0;
      if (x === null || x === undefined) return 1; // missing values last
      if (y === null || y === undefined) return -1;
      return (x < y ? -1 : 1) * dir;
    });
  };

  const draw = () => {
    clear(wrap);
    const thead = h(
      "thead",
      {},
      h(
        "tr",
        {},
        columns.map((c) => {
          const active = current && current.key === c.key;
          const ariaSort = active ? (current.dir === "asc" ? "ascending" : "descending") : null;
          const content = c.sortable === false
            ? c.label
            : h(
                "button",
                {
                  class: "sort",
                  type: "button",
                  title: `Sort by ${c.label}`,
                  onClick: () => {
                    current = { key: c.key, dir: active && current.dir === "asc" ? "desc" : "asc" };
                    draw();
                  },
                },
                c.label,
                h("span", { class: "arrow", "aria-hidden": "true", text: active ? (current.dir === "asc" ? "▲" : "▼") : "" }),
              );
          return h("th", { scope: "col", class: c.numeric ? "n" : null, "aria-sort": ariaSort, title: c.title }, content);
        }),
      ),
    );
    const tbody = h(
      "tbody",
      {},
      sorted().map((r) =>
        h(
          "tr",
          { class: rowClass ? rowClass(r) : null },
          columns.map((c) => {
            const cell = c.render ? c.render(r) : c.format ? c.format(r[c.key], r) : r[c.key];
            return h("td", { class: c.numeric ? "n" : null }, cell);
          }),
        ),
      ),
    );
    wrap.append(h("table", { class: "data" }, caption ? h("caption", { class: "visually-hidden", text: caption }) : null, thead, tbody));
  };
  draw();
  return wrap;
}
