# End-to-end testing

Run backend pytest and frontend Vitest, TypeScript and build from the repository root. For the actual Electron scenario, set `ADAML_TEST_CSV` to a public local CSV and run `frontend/node_modules/.bin/electron.cmd frontend/electron/integration.cjs`. Set `ADAML_TEST_TASK` and `ADAML_TEST_TARGET` for other tasks. Use `ADAML_DISCOVERY_RUN` for a pending OpenML run recorded by `python -m backend.tests.phase10_probe`. Screenshots and test evidence are saved under `workspace/screenshots/phase10` and `workspace/reports/phase10`.
