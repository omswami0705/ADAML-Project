/**
 * Exposes two fixed-purpose IPC calls to the ADAML renderer.
 * Electron's context bridge keeps Node and unrestricted IPC out of the page.
 */
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("adaml", {
  health: () => ipcRenderer.invoke("adaml:health"),
  socketUrl: () => ipcRenderer.invoke("adaml:socket-url"),
});
