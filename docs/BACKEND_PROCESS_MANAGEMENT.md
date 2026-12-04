# Backend process management

Electron validates the service and desktop API version on the configured loopback port. It starts `.venv/Scripts/pythonw.exe` when the port is free. The GUI executable allows Windows multiprocessing workers to start without a console. Set `ADAML_PYTHON` to override it. An Electron-owned child reads the parent pipe for shutdown. Existing services remain independently owned.
