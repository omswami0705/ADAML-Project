/**
 * Creates the sandboxed ADAML window and handles fixed loopback health and CSV requests.
 * The renderer receives only the operations exposed by the preload.
 */
const { app, BrowserWindow, dialog, ipcMain } = require("electron");
const { Readable } = require("node:stream");
const { pipeline } = require("node:stream/promises");
const { createWriteStream } = require("node:fs");
const { rename, unlink } = require("node:fs/promises");
const { randomUUID } = require("node:crypto");
const { basename, join } = require("node:path");
const { readFileSync } = require("node:fs");
const { parseEnv } = require("node:util");
const { open } = require("node:fs/promises");
const { pathToFileURL } = require("node:url");
const { supervisor } = require("./backend.cjs");

const entry = join(__dirname, "..", "dist", "index.html");
const entryUrl = pathToFileURL(entry).href;
const root = join(__dirname, "..", "..");
let localPort;
try {
  localPort = parseEnv(readFileSync(join(root, ".env"), "utf8")).ADAML_PORT;
} catch (error) {
  if (error.code !== "ENOENT") throw error;
}
const port = Number(process.env.ADAML_PORT ?? localPort ?? 8765);
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error("ADAML_PORT must be an integer between 1 and 65535.");
}

const backend = supervisor(root, port);
ipcMain.handle("adaml:startup", (event, retry) => {
  assertLocalRenderer(event);
  if (retry === true) void backend.start();
  return backend.status();
});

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

ipcMain.handle("adaml:inspection-runs", (event, offset = 0) => {
  assertLocalRenderer(event);
  if (!Number.isSafeInteger(offset) || offset < 0) throw new Error("Invalid history page.");
  return inspect("runs?limit=100&offset=" + offset);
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
  dataset: ["GET", (id) => "/api/workflows/" + id + "/dataset"],
  snapshot: ["GET", (id) => `/api/inspection/runs/${id}/snapshot`],
  createProject: ["POST", () => "/api/workflows/projects"],
  start: ["POST", () => "/api/workflows/start"],
  answer: ["POST", (id, interaction) => `/api/workflows/${id}/interactions/${interaction}/respond`],
  cancel: ["POST", (id) => `/api/workflows/${id}/cancel`],
  resume: ["POST", (id) => `/api/workflows/${id}/resume`],
  retry: ["POST", (id) => `/api/workflows/${id}/retry`],
  dependencies: ["GET", () => "/api/health/dependencies"],
  llm: ["GET", () => "/api/llm/status"],
  providers: ["GET", () => "/api/datasets/providers/status"],
  dspm: ["GET", () => "/api/dspm/models"],
  dspmProvenance: ["GET", id => "/api/dspm/training/provenance" + (id ? "?model_id=" + id : "")],
};

ipcMain.handle("adaml:workflow", async (event, operation, id, payload, interaction) => {
  assertLocalRenderer(event);
  if (!Object.hasOwn(desktopRoutes, operation)) throw new Error("Unsupported desktop operation.");
  if (["status", "snapshot", "dataset", "answer", "cancel", "resume", "retry"].includes(operation)
      && (typeof id !== "string" || !uuidPattern.test(id))) throw new Error("Choose a valid workflow.");
  if (operation === "answer" && (typeof interaction !== "string" || !uuidPattern.test(interaction))) {
    throw new Error("Choose an active interaction.");
  }
  if (operation === "dspmProvenance" && id && !uuidPattern.test(id)) throw new Error("Choose a valid DSPM model.");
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

ipcMain.handle("adaml:exports", async (event, operation, run, exportId, input) => {
  assertLocalRenderer(event);
  if (typeof run !== "string" || !uuidPattern.test(run)) throw new Error("Invalid workflow ID.");
  const root = "/api/workflows/" + run + "/exports";
  const base = "http://127.0.0.1:" + port;
  let path = root;
  const options = { signal: AbortSignal.timeout(180000), redirect: "error" };
  if (operation === "create") {
    options.method = "POST";
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(input);
    if (!options.body || options.body.length > 2000) throw new Error("Invalid export options.");
  } else if (operation === "preview" || operation === "save") {
    if (typeof exportId !== "string" || !uuidPattern.test(exportId)) throw new Error("Invalid export ID.");
    path += "/" + exportId;
    if (operation === "preview") {
      if (!Number.isSafeInteger(input) || input < 0) throw new Error("Invalid file ID.");
      path += "/files/" + input;
    } else {
      const { canceled, filePath } = await dialog.showSaveDialog(BrowserWindow.fromWebContents(event.sender), {
        defaultPath: "adaml-project.zip", filters: [{ name: "ZIP archive", extensions: ["zip"] }],
      });
      if (canceled || !filePath) return false;
      const response = await fetch(base + path + "/download", options);
      if (!response.ok || !response.body) throw new Error("The archive could not be downloaded.");
      const staging = filePath + "." + randomUUID() + ".tmp";
      try {
        await pipeline(Readable.fromWeb(response.body), createWriteStream(staging, { flags: "wx" }));
        await rename(staging, filePath);
      } finally {
        await unlink(staging).catch(() => {});
      }
      return true;
    }
  } else if (operation !== "list") {
    throw new Error("Unsupported export operation.");
  }
  const response = await fetch(base + path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : result.detail?.message ?? "Export request failed.");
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

ipcMain.handle("adaml:upload-csv", async (event, path) => {
  assertLocalRenderer(event);
  if (typeof path !== "string" || !/\.csv$/i.test(path) || basename(path).length > 255) {
    throw new Error("Choose a local CSV file.");
  }
  const file = await open(path, "r");
  let stream;
  try {
    const info = await file.stat();
    if (!info.isFile() || info.size === 0 || info.size > 64 * 1024 * 1024) {
      throw new Error("Choose a non-empty CSV file up to 64 MiB.");
    }
    stream = file.createReadStream({ autoClose: false, start: 0, end: info.size - 1 });
    const dataset = await datasetRequest("upload?filename=" + encodeURIComponent(basename(path)), {
      method: "POST", headers: { "Content-Type": "text/csv" }, body: stream, duplex: "half",
    });
    return { dataset, profile: await datasetRequest(dataset.id + "/profile") };
  } finally {
    stream?.destroy();
    await file.close();
  }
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

if (app.requestSingleInstanceLock()) {
  app.whenReady().then(() => { createWindow(); void backend.start(); });
  app.on("second-instance", () => {
    const window = BrowserWindow.getAllWindows()[0];
    if (window?.isMinimized()) window.restore();
    window?.focus();
  });
} else {
  app.quit();
}
let shutdown = false;
app.on("before-quit", event => {
  if (shutdown) return;
  event.preventDefault();
  shutdown = true;
  void backend.stop().finally(() => app.quit());
});
app.on("window-all-closed", () => app.quit());
module.exports = { backend };
