// Requests to DocChat's own server. Whatever changes something carries a header that other sites can't send.

const OFFLINE = "DocChat isn't running any more. Start it again, then reload this page.";

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, { ...options, headers: { "x-docchat": "1", ...options.headers } });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error(OFFLINE);
  }
  if (!response.ok) {
    const { error } = await response.json().catch(() => ({}));
    throw new Error(error ?? `The server answered with error ${response.status}.`);
  }
  return response;
}

const json = async (path, options) => (await request(path, options)).json();
const post = (path, data = {}) => json(path, { method: "POST", body: JSON.stringify(data) });

export const getState = () => json("/api/state");
export const getConversation = (id) => json(`/api/conversations/${id}`);
export const deleteConversation = (id) => json(`/api/conversations/${id}`, { method: "DELETE" });
export const getDocument = (source) => json(`/api/document?source=${encodeURIComponent(source)}`);
export const upload = (file) => json(`/api/documents/${encodeURIComponent(file.name)}`, { method: "PUT", body: file });
export const updateIndex = (full = false) => post("/api/index", { full });
export const stop = () => post("/api/stop");

/** Ask, and get the server's messages one by one while the answer is written. Ends quietly when `signal` is aborted. */
export async function* ask(question, signal) {
  const response = await request("/api/ask", { method: "POST", body: JSON.stringify(question), signal });
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      const lines = (rest + value).split("\n");
      rest = lines.pop();
      for (const line of lines) if (line) yield JSON.parse(line);
    }
  } catch {
    if (signal.aborted) return;
    throw new Error(OFFLINE);
  }
}
