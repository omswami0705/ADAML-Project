# Electron security

The renderer uses context isolation, sandboxing, and disabled Node integration. IPC checks the bundled sender, validates workflow identifiers, and allows only fixed routes on loopback. Network calls reject redirects. The CSP permits only bundled scripts and loopback WebSockets. Electron blocks navigation, new windows, and permission requests.
