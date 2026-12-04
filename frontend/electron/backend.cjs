/** Connect to a compatible loopback service or supervise the Python process owned by Electron. */
const { spawn } = require("node:child_process");
const { existsSync } = require("node:fs");
const { join } = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");

function supervisor(root, port) {
  const url = "http://127.0.0.1:" + port;
  let processHandle;
  let pending;
  let stopped = false;
  let state = { stage: "Checking backend", error: "" };
  let logs = "";

  async function readiness() {
    let response;
    try {
      response = await fetch(url + "/api/health/readiness", {
        redirect: "error", signal: AbortSignal.timeout(1200),
      });
    } catch (error) {
      if (error.cause?.code === "ECONNREFUSED") return null;
      throw new Error("The configured port did not return a local ADAML readiness response.");
    }
    const data = await response.json().catch(() => null);
    if (data?.service !== "adaml" || data?.desktop_api !== 1) {
      throw new Error("The configured port is occupied by an incompatible service. Check ADAML_PORT.");
    }
    if (!response.ok) throw new Error("Backend readiness failed: " + Object.entries(data.checks)
      .filter(([, ready]) => !ready).map(([name]) => name).join(", "));
    return data;
  }

  async function start() {
    state = { stage: "Checking backend", error: "" };
    logs = "";
    try {
      const existing = await readiness();
      if (stopped) return;
      if (existing) {
        state = { stage: "Ready", error: "", readiness: existing };
        return;
      }
      if (!processHandle) {
        const executable = process.env.ADAML_PYTHON || join(root, ".venv", "Scripts", "pythonw.exe");
        if (!process.env.ADAML_PYTHON && !existsSync(executable)) {
          throw new Error("Create the project Python virtual environment or set ADAML_PYTHON, then retry.");
        }
        state.stage = "Starting backend";
        const child = spawn(executable, ["-m", "backend.app.main"], {
          cwd: root, windowsHide: true, env: { ...process.env, ADAML_PORT: String(port), ADAML_DESKTOP_CHILD: "1" },
          stdio: ["pipe", "pipe", "pipe"],
        });
        processHandle = child;
        const append = chunk => { logs = (logs + String(chunk)).slice(-12000); };
        child.stdout.on("data", append);
        child.stderr.on("data", append);
        child.stdin.on("error", () => {});
        child.once("error", error => { append(error.message); if (processHandle === child) processHandle = undefined; });
        child.once("exit", code => { append("\nBackend exited with code " + code); if (processHandle === child) processHandle = undefined; });
      }
      const deadline = Date.now() + 45000;
      while (!stopped && processHandle && Date.now() < deadline) {
        await delay(350);
        state.stage = "Checking database and workspace";
        const result = await readiness();
        if (result) {
          state = { stage: "Ready", error: "", readiness: result };
          return;
        }
      }
      if (!stopped) throw new Error("ADAML could not start the backend. Check the technical logs and Python dependencies.");
    } catch (error) {
      state = { stage: "Startup failed", error: error.message };
    }
  }

  return {
    status: () => ({ ...state, logs, owned_pid: processHandle?.pid }),
    start() {
      if (!pending && !stopped) pending = start().finally(() => { pending = undefined; });
      return pending;
    },
    async restartOwned() {
      if (!processHandle) throw new Error("The backend is externally owned.");
      await this.stop();
      stopped = false;
      await this.start();
    },
    async stop() {
      stopped = true;
      const child = processHandle;
      if (!child) return;
      const exited = new Promise(resolve => child.once("exit", resolve));
      child.stdin.end();
      await Promise.race([exited, delay(5000, undefined, { ref: false })]);
      if (processHandle === child) {
        child.kill();
        await exited;
      }
    },
  };
}

module.exports = { supervisor };
