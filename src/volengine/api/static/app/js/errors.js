// Error types and user-facing messages. Every failed request becomes an ApiError; views show it
// through components/states.js and never swallow it.

export class ApiError extends Error {
  constructor(status, detail, url) {
    super(typeof detail === "string" ? detail : `request failed (${status})`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.url = url;
  }
}

/** A short title and an explanation for an error, suitable for display. */
export function describeError(err) {
  if (err && err.name === "AbortError") return null; // superseded request: not an error
  if (err instanceof ApiError) {
    if (err.status === 404) return { title: "Not available", text: err.message };
    if (err.status === 422) return { title: "Invalid selection", text: err.message };
    if (err.status === 0) return { title: "Cannot reach the API", text: "The local server did not respond. Is `volengine serve` running?" };
    return { title: `Server error (${err.status})`, text: err.message };
  }
  return { title: "Something went wrong", text: String((err && err.message) || err) };
}
