# Dataset security

- APIs bind to the existing loopback server. Dataset routes reject non-loopback hosts and external web origins. The Electron preload only exposes fixed dataset operations.
- Uploads stream into a temporary file with a configured byte limit. The original is copied verbatim to a generated UUID directory. Provider downloads use allowlisted HTTPS hosts and bounded streaming. Authorization is dropped on redirects.
- ZIP entries are inspected before extraction. The reader rejects absolute and traversal paths, backslashes, drive and device names, symlinks, special files, encrypted members, duplicate names, excessive member count, and excessive declared expansion. Exactly one selected member is streamed to a generated CSV destination. With multiple CSVs, the client must choose one. The server may fetch the archive again after that choice.
- CSV validation and profiling reuse the ML engine's shape and memory limits. Only supported tabular data is materialized. The provider adapter does not execute scripts or deserialize model files.
- Managed deletion is limited to known files inside a generated dataset folder. Symlink escapes and unrelated files cause refusal.
- Credentials stay in process configuration and are excluded from traces and cache. Trace events report metadata and operations without CSV records. Local previews and profiles may contain user data.
