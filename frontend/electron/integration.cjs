/** Drive the built Windows desktop against the real managed backend and record an Iris workflow. */
const { app, BrowserWindow } = require("electron");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const { setTimeout: delay } = require("node:timers/promises");
const csv = process.env.ADAML_TEST_CSV;
const discoveredRun = process.env.ADAML_DISCOVERY_RUN;
const restart = process.env.ADAML_TEST_RESTART;
const restartEvidence = path.resolve("workspace/reports/final", "restart-" + restart + ".json");
const guided = process.env.ADAML_TEST_GUIDED === "1";
const recovery = process.env.ADAML_TEST_RECOVERY === "1";
const liveBinary = process.env.ADAML_LIVE_BINARY === "1";
const replayRun = process.env.ADAML_REPLAY_RUN;
const task = process.env.ADAML_TEST_TASK || "multiclass_classification";
const target = process.env.ADAML_TEST_TARGET || "class";
const scenario = guided ? "guided" : liveBinary ? "live-binary" : discoveredRun ? "discovery" : task;
const screenshots = path.resolve("workspace/screenshots/phase10");
const reports = path.resolve("workspace/reports/phase10");
app.setPath("userData", fs.mkdtempSync(path.join(os.tmpdir(), "adaml-phase10-")));
const { backend } = require("./main.cjs");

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
      if (await execute("Promise.resolve(" + source + ").then(Boolean)").catch(() => false)) return;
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
    if (process.env.ADAML_CONSOLE_CHECKS) {
      const items = JSON.parse(process.env.ADAML_CONSOLE_CHECKS);
      const nav = '[aria-label="Inspection views"]';
      for (const item of items) {
        await click('[aria-label="Desktop navigation"] button', "Developer Console");
        await wait("document.querySelectorAll('[aria-label=\"Inspection views\"] button').length === 6", "Six inspection sections");
        await wait("Array.from(document.querySelectorAll('main select option')).some(option => option.value === " + JSON.stringify(item.run) + ")", "Recorded workflow");
        await field("main select", item.run);
        await click(nav + " button", item.section);
        const panel = "main > section";
        await wait("Array.from(document.querySelectorAll(" + JSON.stringify(panel) + ")).some(node => node.innerText.includes(" + JSON.stringify(item.expected) + "))", item.section);
        assert.ok(await execute("Array.from(document.querySelectorAll('main > section > details')).every(node => !node.open)"));
        await capture(item.image, "developer-console");
        await click("main > section > details > summary", "View Technical Explanation");
        if (item.technical) await wait("document.querySelector('main > section > details[open]')?.innerText.includes(" + JSON.stringify(item.technical) + ")", "Technical evidence");
        if (item.chart) await wait("document.querySelector(" + JSON.stringify('[aria-label="' + item.chart + '"] .main-svg') + ")", "Recorded chart");
        if (item.technical) await capture(item.image + "-technical", "developer-console");
        await click("main > section > details > summary", "View Execution Evidence");
        await wait("document.body.innerText.includes('Current implementation')", "Source references");
      }
      console.log(JSON.stringify({ verified: items.map(item => item.image) }));
      app.quit();
      return;
    }
    if (recovery) {
      await execute(`(() => {
        const sockets = [];
        window.WebSocket = class extends WebSocket {
          constructor(...args) { super(...args); sockets.push(this); }
        };
        window.trainingSockets = sockets;
      })()`);
    }
    const startupMs = Date.now() - started;
    assert.equal(await execute("document.querySelectorAll('.guided-steps li').length"), 4);
    assert.equal(await execute("document.querySelector('.guided-steps [aria-current=step]').textContent.trim()"), "1 Describe the task");
    await click(".workspace-switch button", "Advanced workspace");
    assert.equal(await execute("document.querySelectorAll('.panel').length"), 3);
    window.setContentSize(1366, 768);
    await capture("workspace-1366x768");
    window.setContentSize(1920, 1080);
    if (guided) await click(".workspace-switch button", "Guided workspace");
    async function restore(runId) {
      await click("nav button", "History");
      await wait("document.querySelector('.history-row > button')", "History after restart");
      const index = await execute("window.adaml.workflow('history').then(items => items.findIndex(run => run.run_id === " + JSON.stringify(runId) + "))");
      assert.ok(index >= 0);
      await execute("document.querySelectorAll('.history-row > button')[" + index + "].click()");
      await wait("document.body.innerText.includes('Resume run')", "Interrupted run restored");
      await capture(restart + "-paused", "final");
      await click(".composer button", "Resume run");
      await wait("document.querySelector('.statusbar-end')?.textContent.includes('failed') || document.querySelector('.statusbar-end')?.textContent.includes('completed')", "Checkpoint recovery outcome");
      if (await execute("Boolean(Array.from(document.querySelectorAll('.composer button')).find(node => node.textContent.includes('Retry run')))")) {
        await click(".composer button", "Retry run");
      }
      await wait("document.querySelector('.statusbar-end')?.textContent.includes('completed')", "Recovered training completion", 90000);
      await capture(restart + "-completed", "final");
      const after = await execute("window.adaml.workflow('snapshot'," + JSON.stringify(runId) + ")");
      const evidence = JSON.parse(fs.readFileSync(restartEvidence, "utf8"));
      assert.equal(after.overview.run_id, evidence.run_id);
      assert.equal(after.overview.project_id, evidence.project_id);
      assert.ok(after.training["evaluation_report.json"]);
      assert.ok(after.timeline.at(-1).sequence_number > evidence.before_sequence);
      const newPid = backend.status().owned_pid;
      assert.ok(newPid && newPid !== evidence.before_pid);
      assert.throws(() => process.kill(evidence.before_pid, 0), { code: "ESRCH" });
      fs.writeFileSync(restartEvidence, JSON.stringify({ ...evidence, after_pid: newPid,
        after_job: after.state.data.training_id, after_sequence: after.timeline.at(-1).sequence_number,
        outcome: after.overview.status, evaluation: after.training["evaluation_report.json"], previous_process_exited: true }, null, 2));
    }
    if (restart === "electron" && process.env.ADAML_RESTORE_RESTART === "1") {
      await restore(JSON.parse(fs.readFileSync(restartEvidence, "utf8")).run_id);
      app.quit();
      return;
    }
    if (replayRun) {
      await click("nav button", "History");
      await wait("document.querySelector('.history-row > button')", "Saved runs");
      const index = await execute("window.adaml.workflow('history').then(items => items.findIndex(run => run.run_id === " + JSON.stringify(replayRun) + "))");
      assert.ok(index >= 0);
      await execute("document.querySelectorAll('.history-row > button')[" + index + "].click()");
      await wait("document.querySelector('.dataset-profile tbody tr')", "Restored dataset");
      await click(".workspace-switch button", "Guided workspace");
      await wait("document.querySelector('.guided-steps [aria-current=step]')?.textContent.includes('Review and export') && document.body.innerText.includes('Generate ZIP')", "Guided review and export");
      await click(".workspace-switch button", "Advanced workspace");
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
        await click("main nav button", "Agent Workflow");
        await click("main > section > details > summary", "View Execution Evidence");
        await execute("Array.from(document.querySelectorAll('summary')).find(node => node.textContent === 'Communications').click()");
        await wait("document.querySelector('[aria-label=\"Observed agent handoffs\"]')", "Communication graph");
        await capture("agent-communications", "final");
        fs.mkdirSync(path.resolve("workspace/reports/final"), { recursive: true });
        fs.writeFileSync(path.resolve("workspace/reports/final/desktop_measurements.json"), JSON.stringify({
          connected_startup_ms: startupMs, renderer_cpu_processes: app.getAppMetrics().map(({ type, cpu, memory }) => ({ type, cpu, memory }))
        }, null, 2));
      }
      if (process.env.ADAML_TEST_PROVENANCE === "1") {
        await click("nav button", "Developer Console");
        await wait("document.querySelector('[aria-label=\"Inspection views\"]')", "Developer Console");
        assert.equal(await execute("document.querySelectorAll('[aria-label=\"Inspection views\"] button').length"), 6);
        await click("main nav button", "Dataset Evaluation");
        await click("main > section > details > summary", "View Technical Explanation");
        await wait("document.body.innerText.includes('73.754')", "Selected churn suitability");
        await execute("Array.from(document.querySelectorAll('summary')).find(node => node.textContent === 'DSPM training provenance').click()");
        await wait("document.body.innerText.includes('recorded training rows')", "Recorded training distribution");
        await capture("dspm-training-provenance", "final");
      }
      await click("nav button", "Workspace");
      const chart = process.env.ADAML_TEST_GRAPH || "Evaluation chart";
      await click(".workspace .activity button", chart);
      await wait("document.querySelector('.workspace .activity .main-svg')", "Recorded " + chart);
      await execute("document.querySelector('.workspace .activity figure').scrollIntoView()");
      await capture("replay-" + chart.toLowerCase().replaceAll(" ", "-"));
      console.log("Reopened " + replayRun + " and rendered " + chart);
      app.quit();
      return;
    }
    if (liveBinary) {
      await click("nav button", "Settings");
      await execute("Array.from(document.querySelectorAll('label')).filter(node => ['Search public dataset providers','Use the latest compatible experimental DSPM when available'].includes(node.textContent.trim())).forEach(node => node.querySelector('input').click())");
      await click("nav button", "Workspace");
      await field("textarea", "I want to build a machine learning model that predicts whether a customer will leave a telecom company. I do not have a dataset.");
      await click(".composer button", "Send");
      await wait("document.querySelector('.question select')", "Churn requirements");
      await field(".question select", "binary_classification");
      await click(".question button", "Confirm requirements");
      await wait("document.querySelector('.candidate') || document.body.innerText.includes('Approve synthetic demo data') || document.querySelector('.statusbar-end')?.textContent.includes('failed')", "Live OpenML ranking", 90000);
      const liveId = await execute("window.adaml.workflow('history').then(items => items[0].run_id)");
      const evidence = await execute("window.adaml.workflow('snapshot'," + JSON.stringify(liveId) + ")");
      fs.mkdirSync(path.resolve("workspace/reports/final"), { recursive: true });
      fs.writeFileSync(path.resolve("workspace/reports/final/live_binary_discovery_test.json"), JSON.stringify({run_id: liveId, ...evidence.dspm}, null, 2));
      const candidates = evidence.dspm?.candidates.filter(row => /churn/i.test(row.metadata.name) && row.compatibility.status === "compatible") ?? [];
      assert.ok(candidates.length, "No compatible churn candidate was returned.");
      await click(".candidate button", "Explain suitability");
      await wait("document.querySelector('.candidate .main-svg')", "Churn SHAP");
      await capture("live-churn-shap", "final");
      const failures = [];
      candidates.sort((a, b) => Number(b.metadata.dataset_id === "40701") - Number(a.metadata.dataset_id === "40701"));
      for (const candidate of candidates) {
        assert.ok(candidate.dspm_prediction?.additivity_error < 0.0001);
        const pending = await execute("window.adaml.workflow('snapshot'," + JSON.stringify(liveId) + ").then(run => run.state.pending)");
        await wait("Array.from(document.querySelectorAll('.question select option')).some(option => option.value === " + JSON.stringify(candidate.id) + ")", "Selectable candidate");
        await field(".question select", candidate.id);
        await execute("document.querySelector('.question input[type=checkbox]').click()");
        await click(".question button", "Use selected candidate");
        await wait("window.adaml.workflow('snapshot'," + JSON.stringify(liveId) + ").then(run => Boolean(run.state.pending && run.state.pending.id !== " + JSON.stringify(pending.id) + "))", "Acquisition decision", 50000);
        const updated = await execute("window.adaml.workflow('snapshot'," + JSON.stringify(liveId) + ").then(run => run.state.pending)");
        if (updated.kind === "preprocessing" || updated.kind === "training") break;
        failures.push({ dataset_id: candidate.metadata.dataset_id, incident: updated.question, options: updated.options });
        fs.writeFileSync(path.resolve("workspace/reports/final/live_binary_discovery_test.json"), JSON.stringify({ run_id: liveId, ...evidence.dspm, failures }, null, 2));
        if (updated.kind !== "acquisition") break;
      }
    } else if (discoveredRun) {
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
      if (guided) {
        await field("textarea", "Classify Iris species");
        await click(".composer button", "Send");
        await wait("document.querySelector('.question select')?.value === 'multiclass_classification'", "Suggested task");
        await click(".question button", "Confirm requirements");
        await wait("document.body.innerText.includes('Find a dataset')", "Choose data step");
      }
      if (!web.debugger.isAttached()) web.debugger.attach("1.3");
      const { root } = await web.debugger.sendCommand("DOM.getDocument");
      const { nodeId } = await web.debugger.sendCommand("DOM.querySelector", { nodeId: root.nodeId, selector: "input[type=file]" });
      await web.debugger.sendCommand("DOM.setFileInputFiles", { nodeId, files: [csv] });
      if (!recovery) web.debugger.detach();
      await wait("document.querySelector('.dataset-profile tbody tr')", "Native CSV upload and preview");
      if (guided) { await click(".question button", "Use CSV"); } else {
      await field("textarea", "Run a local " + task.replaceAll("_", " ") + " project using the uploaded public dataset.");
      await click(".composer button", "Send");
      await wait("document.querySelector('.question select')", "Requirement clarification");
      await field(".question select", task);
      if (task !== "clustering") await field(".question input", target);
      await capture(scenario + "-requirements-1920x1080");
      await click(".question button", "Confirm requirements");
      }
    }
    let trainingRun;
    if (guided) {
      await wait("document.body.innerText.includes('Predicting class')", "Automatic target");
      await click(".question button", "Train model");
    } else {
    await wait("document.body.innerText.includes('Start local CPU training') || document.body.innerText.includes('Confirm preprocessing')", "Dataset validation and recommendations", 35000);
    if (await execute("document.body.innerText.includes('Confirm preprocessing')")) await click(".question button", "Confirm preprocessing");
    await wait("document.body.innerText.includes('Start local CPU training')", "Training confirmation");
    trainingRun = await execute("window.adaml.workflow('history').then(items => items[0].run_id)");
    await click(".question button", "Start local CPU training");
    }
    if (restart) {
      await wait("document.body.innerText.includes('Worker running')", "Active worker");
      const snapshot = await execute("window.adaml.workflow('snapshot'," + JSON.stringify(trainingRun) + ")");
      assert.equal(snapshot.training_job.status, "running");
      const pid = backend.status().owned_pid;
      assert.ok(pid);
      fs.mkdirSync(path.dirname(restartEvidence), { recursive: true });
      fs.writeFileSync(restartEvidence, JSON.stringify({ run_id: trainingRun, project_id: snapshot.overview.project_id,
        before_pid: pid, before_job: snapshot.training_job.run_id, before_sequence: snapshot.timeline.at(-1).sequence_number }, null, 2));
      if (restart === "electron") {
        window.close();
        return;
      }
      await backend.restartOwned();
      await restore(trainingRun);
      app.quit();
      return;
    }
    if (recovery) {
      await wait("document.body.innerText.includes('Worker running')", "Active worker");
      const before = await execute("window.adaml.workflow('snapshot'," + JSON.stringify(trainingRun) + ")");
      const matchedSocket = "window.trainingSockets.filter(socket => socket.url.includes(" + JSON.stringify(trainingRun) + "))";
      const count = await execute(matchedSocket + ".length");
      assert.ok(count >= 1);
      await execute(matchedSocket + ".at(-1).close()");
      await wait(matchedSocket + ".length > " + count, "Run-specific WebSocket reconnect");
      const cursor = await execute("new URL(" + matchedSocket + ".at(-1).url).searchParams.get('after')");
      assert.ok(Number(cursor) > 0);
      if (web.debugger.isAttached()) web.debugger.detach();
      await wait("document.querySelector('.statusbar-end')?.textContent.includes('completed')", "Post-disconnect training completion", 120000);
      const after = await execute("window.adaml.workflow('snapshot'," + JSON.stringify(trainingRun) + ")");
      assert.equal(before.training_job.run_id, after.state.data.training_id);
      const directory = path.resolve("workspace/reports/final");
      fs.mkdirSync(directory, { recursive: true });
      fs.writeFileSync(path.join(directory, "active_training_recovery_test.json"), JSON.stringify({
        frontend_network_toggle: { run_id: trainingRun, training_id: after.state.data.training_id,
          before_events: before.timeline.length, after_events: after.timeline.length, final_status: after.overview.status,
          socket_close_directly_observed: true, replay_after: Number(cursor) },
        electron_closure: "unverified", backend_interruption: "unverified",
      }, null, 2));
    }
    await wait("document.querySelector('.statusbar-end')?.textContent.includes('completed')", "Local training and evaluation", 120000);
    if (guided) await click(".workspace-switch button", "Advanced workspace");
    await click("nav button", "Workspace");
    await click(".workspace .activity button", "Evaluation chart");
    await wait("document.querySelector('.workspace .activity .main-svg')", "Rendered evaluation chart");
    await execute("document.querySelector('.workspace .activity figure').scrollIntoView()");
    await capture(scenario + "-evaluation");
    const runId = discoveredRun || await execute("window.adaml.workflow('history').then(items => items[0].run_id)");
    const run = await execute("window.adaml.workflow('snapshot'," + JSON.stringify(runId) + ")");
    assert.equal(run.overview.status, "completed");
    assert.ok(run.training["evaluation_report.json"]);
    assert.ok(run.communications.length);
    await click("nav button", "Developer Console");
    await wait("document.body.innerText.includes('Agent Workflow')", "Developer Console");
    await click("nav button", "History");
    await wait("document.querySelector('.history-row > button')", "History");
    const savedIndex = await execute("window.adaml.workflow('history').then(items => items.findIndex(item => item.run_id === " + JSON.stringify(runId) + "))");
    await execute("document.querySelectorAll('.history-row > button')[" + savedIndex + "].click()");
    await wait("document.querySelector('.dataset-profile tbody tr')", "Reopened project's saved dataset");
    await capture(scenario + "-reopened-project");
    fs.mkdirSync(reports, { recursive: true });
    if (liveBinary) { await click(".activity button", "Generate ZIP"); await wait("document.body.innerText.includes('Save ZIP')", "Churn ZIP"); }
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
