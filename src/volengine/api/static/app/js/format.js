// Number and date formatting. Display only: values arrive from the API and are never altered
// beyond unit conversion (decimal -> percent) and rounding for display.

const DASH = "–";
const grouped = new Intl.NumberFormat("en-GB");

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

export const fmt = {
  /** Decimal fraction as a percentage: 0.1234 -> "12.34%". */
  pct: (v, dp = 2) => (isNum(v) ? `${(v * 100).toFixed(dp)}%` : DASH),
  /** Annualised volatility, decimal -> percent with one decimal: 0.1534 -> "15.3%". */
  vol: (v, dp = 1) => (isNum(v) ? `${(v * 100).toFixed(dp)}%` : DASH),
  /** Volatility points (difference of two volatilities), signed. */
  volPts: (v, dp = 1) => (isNum(v) ? `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(dp)} pts` : DASH),
  /** Loss values (QLIKE, MSE): four decimals. */
  loss: (v) => (isNum(v) ? v.toFixed(4) : DASH),
  /** Sharpe ratios and similar: three decimals, true minus sign. */
  ratio: (v, dp = 3) => (isNum(v) ? (v < 0 ? `−${Math.abs(v).toFixed(dp)}` : v.toFixed(dp)) : DASH),
  /** p-values: three decimals with a floor. */
  p: (v) => (isNum(v) ? (v < 0.001 ? "< 0.001" : v.toFixed(3)) : DASH),
  /** Signed percentage: 0.012 -> "+1.20%". */
  spct: (v, dp = 2) => (isNum(v) ? `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v * 100).toFixed(dp)}%` : DASH),
  /** Basis points. */
  bps: (v) => (isNum(v) ? `${v.toFixed(v % 1 ? 1 : 0)} bp` : DASH),
  /** Small decimals in scientific-free form with fixed decimals. */
  num: (v, dp = 3) => (isNum(v) ? (v < 0 ? `−${Math.abs(v).toFixed(dp)}` : v.toFixed(dp)) : DASH),
  /** Counts with thousands separators. */
  count: (v) => (isNum(v) ? grouped.format(v) : DASH),
  date: (v) => (v ? String(v).slice(0, 10) : DASH),
  range: (a, b) => `${fmt.date(a)} ${DASH} ${fmt.date(b)}`,
  /** Long identifiers shortened for display; the full value stays in the title attribute. */
  short: (id, n = 10) => (id && id.length > n ? `${id.slice(0, n)}…` : id || DASH),
};

export const weekday = (iso) =>
  new Date(`${iso}T12:00:00Z`).toLocaleDateString("en-GB", { weekday: "short", timeZone: "UTC" });
