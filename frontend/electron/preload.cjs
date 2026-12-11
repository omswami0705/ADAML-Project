/**
 * Exposes fixed-purpose connectivity and CSV calls to the ADAML renderer.
 * Electron's context bridge keeps Node and unrestricted IPC out of the page.
 */
const { contextBridge, ipcRenderer, webUtils } = require("electron");

contextBridge.exposeInMainWorld("adaml", {
  startup: (retry) => ipcRenderer.invoke("adaml:startup", retry),
  exports: (operation, run, id, input) => ipcRenderer.invoke("adaml:exports", operation, run, id, input),
  health: () => ipcRenderer.invoke("adaml:health"),
  socketUrl: () => ipcRenderer.invoke("adaml:socket-url"),
  inspectRuns: (offset) => ipcRenderer.invoke("adaml:inspection-runs", offset),
  inspectRun: (id) => ipcRenderer.invoke("adaml:inspection-run", id),
  workflow: (operation, id, payload, interaction) => ipcRenderer.invoke("adaml:workflow", operation, id, payload, interaction),
  uploadCsv: (file) => ipcRenderer.invoke("adaml:upload-csv", webUtils.getPathForFile(file)),
  confirmCsv: (id, task, target) => ipcRenderer.invoke("adaml:confirm-csv", id, task, target),
});
