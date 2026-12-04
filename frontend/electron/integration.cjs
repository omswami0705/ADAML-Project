/** Drive the built Windows desktop against the real managed backend and record an Iris workflow. */
const { app, BrowserWindow } = require("electron");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const { setTimeout: delay } = require("node:timers/promises");
const csv = process.env.ADAML_TEST_CSV;
const discoveredRun = process.env.ADAML_DISCOVERY_RUN;
const replayRun = process.env.ADAML_REPLAY_RUN;
const task = process.env.ADAML_TEST_TASK || "multiclass_classification";
const target = process.env.ADAML_TEST_TARGET || "class";
const scenario = discoveredRun ? "discovery" : task;
const screenshots = path.resolve("workspace/screenshots/phase10");
const reports = path.resolve("workspace/reports/phase10");
app.setPath("userData", fs.mkdtempSync(path.join(os.tmpdir(), "adaml-phase10-")));
require("./main.cjs");

app.whenReady().then(async () => {
  const [window] = BrowserWindow.getAllWindows();
  const web = window.webContents;
  const execute = source => web.executeJavaScript(source, true);
  const started = Date.now();
  const finalCapture = process.env.ADAML_FINAL_CAPTURE === "1";
  if (finalCapture) await capture("startup", "final");
  async function wait(source, description, timeout = 25000) {
    const deadline = Date.now() + timeout;
    do {
      if (await execute("Boolean(" + source + ")").catch(() => false)) return;
      await delay(220);
    } while (Date.now() < deadline);
    throw new Error(description + " timed out: " + (await execute("document.body.innerText")).slice(-2400));
  }
  function click(selector, text) {
    return execute("Array.from(document.querySelectorAll(" + JSON.stringify(selector) + ")).find(el => el.textContent.includes(" + JSON.stringify(text) + ")).click()");
  }
  async function field(selector, value) {
    await execute("(() => { const el = document.querySelector(" + JSON.stringify(selector) + "); Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), 'value').set.call(el, " + JSON.stringify(value) + "); el.dispatchEvent(new Event(el.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true })); })()");
  }
  async function capture(name, phase) {
    if (finalCapture) phase = "final";
    const folder = phase ? path.resolve("workspace/screenshots", phase) : screenshots;
    fs.mkdirSync(folder, { recursive: true });
    await delay(300);
    for (let attempt = 1; attempt <= 3; attempt++) {
      try {
        const image = await web.capturePage();
        if (image.isEmpty()) throw new Error("The captured frame is empty.");
        fs.writeFileSync(path.join(folder, name + ".png"), image.toPNG());
        return;
      } catch (error) {
        if (attempt === 3) { console.warn("Screenshot unavailable for", name, error.message); return; }
        await delay(500);
      }
    }
  }
  try {
    await wait("document.querySelectorAll('.connection-dot[data-connected=true]').length === 2", "Managed backend and WebSocket", 55000);
    const startupMs = Date.now() - started;
    assert.equal(await execute("document.querySelectorAll('.panel').length"), 3);
    window.setContentSize(1366, 768);
    await capture("workspace-1366x768");
    window.setContentSize(1920, 1080);
    if (replayRun) {
      await click("nav button", "History");
      await wait("document.querySelector('.history-row > button')", "Saved runs");
      const index = await execute("window.adaml.workflow('history').then(items => items.findIndex(run => run.run_id === " + JSON.stringify(replayRun) + "))");
      assert.ok(index >= 0);
      await execute("document.querySelectorAll('.history-row > button')[" + index + "].click()");
      await wait("document.querySelector('.dataset-profile tbody tr')", "Restored dataset");
      if (process.env.ADAML_TEST_EXPORT === "1") {
        await wait("document.querySelector('[aria-label=\"Standalone project export\"]')", "Export panel");
        await click(".activity button", "Generate ZIP");
        await wait("document.body.innerText.includes('Save ZIP')", "Generated ZIP");
        await execute("Array.from(document.querySelectorAll('summary')).find(node => node.textContent === 'Generated files').click()");
        await click(".activity button", "README.md");
        await wait("document.body.innerText.includes('Extract the complete ZIP')", "Generated file preview");
        await execute("document.querySelector('[aria-label=\"Standalone project export\"]').scrollIntoView()");
        await capture("standalone-export", "phase11");
      }
      if (finalCapture) {
        await capture("workspace-1920x1080", "final");
        for (const heading of ["Requirements", "Local resources", "Dataset recommendations", "Data engineering", "Model recommendations", "Evaluation"]) {
          await execute("Array.from(document.querySelectorAll('.activity h3')).find(node => node.textContent.includes(" + JSON.stringify(heading) + "))?.scrollIntoView()");
          await capture(heading.toLowerCase().replaceAll(" ", "-"), "final");
        }
        await click(".candidate button", "Explain suitability");
        await wait("document.querySelector('.candidate .main-svg')", "Recorded SHAP chart");
        await execute("document.querySelector('.candidate figure').scrollIntoView()");
        await capture("shap-contributions", "final");
        await click("nav button", "Developer Console");
        await wait("document.querySelector('[aria-label=\"Inspection views\"]')", "Developer Console");
        await capture("developer-console", "final");
        await click("main nav button", "Agent communication");
        await wait("document.querySelector('[aria-label=\"Observed agent handoffs\"]')", "Communication graph");
        await capture("agent-communications", "final");
        fs.mkdirSync(path.resolve("workspace/reports/final"), { recursive: true });
        fs.writeFileSync(path.resolve("workspace/reports/final/desktop_measurements.json"), JSON.stringify({
          connected_startup_ms: startupMs, renderer_cpu_processes: app.getAppMetrics().map(({ type, cpu, memory }) => ({ type, cpu, memory }))
        }, null, 2));
      }
      await click("nav button", "Faculty mode");
      const chart = process.env.ADAML_TEST_GRAPH || "Evaluation chart";
      await click(".page button", chart);
      await wait("document.querySelector('.page .main-svg')", "Recorded " + chart);
      await execute("document.querySelector('.page figure').scrollIntoView()");
      await capture("replay-" + chart.toLowerCase().replaceAll(" ", "-"));
      console.log("Reopened " + replayRun + " and rendered " + chart);
      app.quit();
      return;
    }
    if (discoveredRun) {
      await click("nav button", "History");
      await wait("document.querySelector('.history-row > button')", "Saved discovery run");
      const index = await execute("window.adaml.workflow('history').then(items => items.findIndex(run => run.run_id === " + JSON.stringify(discoveredRun) + "))");
      assert.ok(index >= 0, "The discovery run must already be in project history.");
      await execute("document.querySelectorAll('.history-row > button')[" + index + "].click()");
      await wait("document.body.innerText.includes('Explain suitability')", "Real DSPM recommendation");
      await click(".candidate button", "Explain suitability");
      await wait("document.querySelector('.candidate .main-svg')", "SHAP chart");
      await execute("document.querySelector('.candidate figure').scrollIntoView()");
      await capture("discovery-shap");
      const evidence = await execute("window.adaml.workflow('snapshot'," + JSON.stringify(discoveredRun) + ")");
      const iris = evidence.dspm.candidates.find(row => row.metadata.dataset_id === "61");
      assert.ok(iris?.dspm_prediction);
      const explanation = iris.dspm_prediction;
      const reconstructed = explanation.base_prediction + Object.values(explanation.aggregated_contributions).reduce((total, value) => total + value, 0);
      assert.ok(Math.abs(reconstructed - explanation.raw_prediction) < 0.0001);
      await field(".question select", iris.id);
      await execute("document.querySelector('.question input[type=checkbox]').click()");
      await click(".question button", "Use selected candidate");
      await wait("document.querySelector('.dataset-profile tbody tr')", "Downloaded dataset preview", 45000);
    } else {
      assert.ok(csv && fs.existsSync(csv), "Set ADAML_TEST_CSV to a local test CSV.");
      web.debugger.attach("1.3");
      const { root } = await web.debugger.sendCommand("DOM.getDocument");
      const { nodeId } = await web.debugger.sendCommand("DOM.querySelector", { nodeId: root.nodeId, selector: "input[type=file]" });
      await web.debugger.sendCommand("DOM.setFileInputFiles", { nodeId, files: [csv] });
      web.debugger.detach();
      await wait("document.querySelector('.dataset-profile tbody tr')", "Native CSV upload and preview");
      await field("textarea", "Run a local " + task.replaceAll("_", " ") + " project using the uploaded public dataset.");
      await click(".composer button", "Send");
      await wait("document.querySelector('.question select')", "Requirement clarification");
      await field(".question select", task);
      if (task !== "clustering") await field(".question input", target);
      await capture(scenario + "-requirements-1920x1080");
      await click(".question button", "Confirm requirements");
    }
    await wait("document.body.innerText.includes('Start local CPU training') || document.body.innerText.includes('Confirm preprocessing')", "Dataset validation and recommendations", 35000);
    if (await execute("document.body.innerText.includes('Confirm preprocessing')")) await click(".question button", "Confirm preprocessing");
    await wait("document.body.innerText.includes('Start local CPU training')", "Training confirmation");
    await click(".question button", "Start local CPU training");
    await wait("document.querySelector('.statusbar-end')?.textContent.includes('completed')", "Local training and evaluation", 120000);
    await click("nav button", "Faculty mode");
    await click(".page button", "Evaluation chart");
    await wait("document.querySelector('.page .main-svg')", "Rendered evaluation chart");
    await execute("document.querySelector('.page figure').scrollIntoView()");
    await capture(scenario + "-faculty-evaluation");
    const runId = discoveredRun || await execute("window.adaml.workflow('history').then(items => items[0].run_id)");
    const run = await execute("window.adaml.workflow('snapshot'," + JSON.stringify(runId) + ")");
    assert.equal(run.overview.status, "completed");
    assert.ok(run.training["evaluation_report.json"]);
    assert.ok(run.communications.length);
    await click("nav button", "Developer Console");
    await wait("document.body.innerText.includes('Workflow replay')", "Developer Console");
    await click("nav button", "History");
    await wait("document.querySelector('.history-row > button')", "History");
    const savedIndex = await execute("window.adaml.workflow('history').then(items => items.findIndex(item => item.run_id === " + JSON.stringify(runId) + "))");
    await execute("document.querySelectorAll('.history-row > button')[" + savedIndex + "].click()");
    await wait("document.querySelector('.dataset-profile tbody tr')", "Reopened project's saved dataset");
    await capture(scenario + "-reopened-project");
    fs.mkdirSync(reports, { recursive: true });
    const result = { runId, startupMs, elapsedMs: Date.now() - started, metrics: run.training["evaluation_report.json"].metrics,
      agentCommunications: run.communications.length, model: run.state.data.selected_model, artifacts: run.artifacts.length };
    fs.writeFileSync(path.join(reports, scenario + "-desktop.json"), JSON.stringify(result, null, 2));
    console.log(JSON.stringify(result));
    app.quit();
  } catch (error) {
    console.error(error);
    console.error((await execute("window.adaml.startup()").catch(() => null))?.logs);
    process.exitCode = 1;
    app.once("will-quit", () => app.exit(1));
    app.quit();
  }
});
