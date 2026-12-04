/**
 * Exposes fixed-purpose connectivity and CSV calls to the ADAML renderer.
 * Electron's context bridge keeps Node and unrestricted IPC out of the page.
 */
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("adaml", {
  health: () => ipcRenderer.invoke("adaml:health"),
  socketUrl: () => ipcRenderer.invoke("adaml:socket-url"),
  inspectRuns: () => ipcRenderer.invoke("adaml:inspection-runs"),
  inspectRun: (id) => ipcRenderer.invoke("adaml:inspection-run", id),
  workflow: (operation, id, payload, interaction) => ipcRenderer.invoke("adaml:workflow", operation, id, payload, interaction),
  uploadCsv: (name, content) => ipcRenderer.invoke("adaml:upload-csv", name, content),
  confirmCsv: (id, task, target) => ipcRenderer.invoke("adaml:confirm-csv", id, task, target),
});
