# WebSocket synchronization

The renderer subscribes by run UUID and sequence cursor. Duplicate and unrelated events are ignored. A gap triggers a snapshot refresh and cursor replay. Reconnect delay grows from 500 ms to 10 seconds. REST snapshots provide authoritative state even when the socket is unavailable.
