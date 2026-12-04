/**
 * Creates the sandboxed ADAML window and handles fixed loopback health and CSV requests.
 * The renderer receives only the operations exposed by the preload.
 */
const { app, BrowserWindow, ipcMain } = require("electron");
const { join } = require("node:path");
const { pathToFileURL } = require("node:url");

const entry = join(__dirname, "..", "dist", "index.html");
const entryUrl = pathToFileURL(entry).href;
const port = Number(process.env.ADAML_PORT ?? 8765);
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error("ADAML_PORT must be an integer between 1 and 65535.");
}

function assertLocalRenderer(event) {
  if (event.senderFrame?.url !== entryUrl) {
    throw new Error("Unexpected IPC sender");
  }
}

ipcMain.handle("adaml:health", async (event) => {
  assertLocalRenderer(event);
  try {
    const response = await fetch(`http://127.0.0.1:${port}/health`, {
      redirect: "error",
      signal: AbortSignal.timeout(2000),
    });
    if (!response.ok) return false;
    const data = await response.json();
    return data.service === "adaml" && data.status === "ok";
  } catch {
    return false;
  }
});

ipcMain.handle("adaml:socket-url", (event) => {
  assertLocalRenderer(event);
  return `ws://127.0.0.1:${port}/ws`;
});

async function inspect(path) {
  const response = await fetch(`http://127.0.0.1:${port}/api/inspection/${path}`, {
    redirect: "error", signal: AbortSignal.timeout(12000),
  });
  if (!response.ok) throw new Error("The local inspection API is unavailable.");
  return response.json();
}

ipcMain.handle("adaml:inspection-runs", (event) => {
  assertLocalRenderer(event);
  return inspect("runs");
});

ipcMain.handle("adaml:inspection-run", (event, id) => {
  assertLocalRenderer(event);
  if (typeof id !== "string" || !/^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i.test(id)) {
    throw new Error("Choose a valid workflow.");
  }
  return inspect(`runs/${id}/snapshot`);
});

const uuidPattern = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;
const desktopRoutes = {
  history: ["GET", () => "/api/workflows"],
  status: ["GET", (id) => `/api/workflows/${id}`],
  snapshot: ["GET", (id) => `/api/inspection/runs/${id}/snapshot`],
  start: ["POST", () => "/api/workflows/start"],
  answer: ["POST", (id, interaction) => `/api/workflows/${id}/interactions/${interaction}/respond`],
  cancel: ["POST", (id) => `/api/workflows/${id}/cancel`],
  resume: ["POST", (id) => `/api/workflows/${id}/resume`],
  retry: ["POST", (id) => `/api/workflows/${id}/retry`],
  llm: ["GET", () => "/api/llm/status"],
  providers: ["GET", () => "/api/datasets/providers/status"],
  dspm: ["GET", () => "/api/dspm/models"],
};

ipcMain.handle("adaml:workflow", async (event, operation, id, payload, interaction) => {
  assertLocalRenderer(event);
  if (!Object.hasOwn(desktopRoutes, operation)) throw new Error("Unsupported desktop operation.");
  if (["status", "snapshot", "answer", "cancel", "resume", "retry"].includes(operation)
      && (typeof id !== "string" || !uuidPattern.test(id))) throw new Error("Choose a valid workflow.");
  if (operation === "answer" && (typeof interaction !== "string" || !uuidPattern.test(interaction))) {
    throw new Error("Choose an active interaction.");
  }
  const [method, path] = desktopRoutes[operation];
  const body = method === "POST" && payload !== undefined ? JSON.stringify(payload) : undefined;
  if (body && body.length > 12000) throw new Error("Workflow input exceeds the size limit.");
  const response = await fetch(`http://127.0.0.1:${port}${path(id, interaction)}`, {
    method, body, headers: body ? { "Content-Type": "application/json" } : undefined,
    redirect: "error", signal: AbortSignal.timeout(35000),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail?.message ?? `The local backend returned HTTP ${response.status}.`);
  return result;
});

async function datasetRequest(path, options) {
  const response = await fetch(`http://127.0.0.1:${port}/api/datasets/${path}`, {
    ...options,
    redirect: "error",
    signal: AbortSignal.timeout(90000),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail?.message ?? "Dataset request failed.");
  return data;
}

ipcMain.handle("adaml:upload-csv", async (event, name, content) => {
  assertLocalRenderer(event);
  if (typeof name !== "string" || name.length > 255 || !/\.csv$/i.test(name) ||
      !(content instanceof ArrayBuffer) || content.byteLength > 64 * 1024 * 1024) {
    throw new Error("Choose a CSV file up to 64 MiB.");
  }
  const dataset = await datasetRequest(`upload?filename=${encodeURIComponent(name)}`, {
    method: "POST",
    headers: { "Content-Type": "text/csv" },
    body: Buffer.from(content),
  });
  const profile = await datasetRequest(`${dataset.id}/profile`);
  return { dataset, profile };
});

ipcMain.handle("adaml:confirm-csv", (event, id, task, target) => {
  assertLocalRenderer(event);
  if (typeof id !== "string" || !/^[0-9a-f-]{36}$/.test(id) ||
      !["binary_classification", "multiclass_classification", "regression", "clustering"].includes(task) ||
      (target !== null && (typeof target !== "string" || target.length > 200))) {
    throw new Error("Choose a valid task and target.");
  }
  return datasetRequest(`${id}/validate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ approved: true, requirements: { problem_type: task, target } }),
  });
});

function createWindow() {
  const window = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 850,
    minHeight: 600,
    backgroundColor: "#101319",
    webPreferences: {
      preload: join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  window.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  window.webContents.on("will-navigate", (event) => event.preventDefault());
  window.webContents.session.setPermissionRequestHandler((_contents, _permission, callback) => {
    callback(false);
  });
  window.loadFile(entry).catch(console.error);
}

app.whenReady().then(createWindow);
app.on("window-all-closed", () => app.quit());
