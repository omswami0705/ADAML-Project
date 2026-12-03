/** Tracks REST and WebSocket availability and reconnects after a local backend restart. */
import { useEffect, useState } from "react";

type Connection = "Checking" | "Connected" | "Offline";

export function useConnection() {
  const [api, setApi] = useState<Connection>("Checking");
  const [activity, setActivity] = useState<Connection>("Checking");

  useEffect(() => {
    const bridge = window.adaml;
    if (!bridge) {
      setApi("Offline");
      setActivity("Offline");
      return;
    }

    let disposed = false;
    let pending = false;
    let socket: WebSocket | undefined;

    async function refresh() {
      if (!bridge || disposed || pending) return;
      pending = true;
      try {
        const healthy = await bridge.health();
        if (disposed) return;
        setApi(healthy ? "Connected" : "Offline");
        if (!healthy) {
          socket?.close();
          setActivity("Offline");
          return;
        }
        if (socket && socket.readyState < WebSocket.CLOSING) return;
        const url = await bridge.socketUrl();
        if (disposed) return;
        const connection = new WebSocket(url);
        socket = connection;
        const handshake = window.setTimeout(() => connection.close(), 3000);
        setActivity("Checking");
        connection.onmessage = ({ data }) => {
          try {
            const event = JSON.parse(data);
            if (!disposed && socket === connection &&
                event?.type === "connection_status" && event.status === "connected") {
              window.clearTimeout(handshake);
              setActivity("Connected");
            }
          } catch {
            connection.close();
          }
        };
        connection.onclose = () => {
          window.clearTimeout(handshake);
          if (!disposed && socket === connection) setActivity("Offline");
        };
      } catch {
        if (!disposed) {
          setApi("Offline");
          setActivity("Offline");
        }
      } finally {
        pending = false;
      }
    }

    void refresh();
    const retry = window.setInterval(refresh, 3000);
    return () => {
      disposed = true;
      window.clearInterval(retry);
      socket?.close();
    };
  }, []);

  return { api, activity };
}
