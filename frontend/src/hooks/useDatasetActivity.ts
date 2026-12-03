/** Subscribes to the local dataset run WebSocket and keeps recent status messages for the desktop. */
import { useEffect, useState } from "react";

export function useDatasetActivity(runId: string | undefined) {
  const [messages, setMessages] = useState<string[]>([]);

  useEffect(() => {
    setMessages([]);
    if (!runId || !window.adaml) return;
    let disposed = false;
    let socket: WebSocket | undefined;
    window.adaml.socketUrl().then((address) => {
      if (disposed) return;
      const url = new URL(address);
      url.searchParams.set("dataset_run_id", runId);
      socket = new WebSocket(url);
      socket.onmessage = ({ data }) => {
        if (disposed) return;
        try {
          const event = JSON.parse(data);
          if (event.type?.startsWith("dataset.") && typeof event.message === "string") {
            setMessages((previous) => [...previous.slice(-19), event.message]);
          }
        } catch {
          socket?.close();
        }
      };
    }).catch(() => undefined);
    return () => {
      disposed = true;
      socket?.close();
    };
  }, [runId]);

  return messages;
}
