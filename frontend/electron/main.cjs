/**
 * Creates the sandboxed ADAML window and handles fixed loopback health requests.
 * The renderer receives only the connection operations exposed by the preload.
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
