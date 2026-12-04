/** Follow one workflow by replay cursor, with bounded polling and reconnect support. */
import { useEffect, useRef, useState } from "react";
import { workflow, type Event, type Snapshot } from "../services/workflows";

export function useWorkflow(run: string) {
  const [result, setResult] = useState<{ id: string; snapshot: Snapshot }>();
  const [error, setError] = useState("");
  const refresh = useRef<() => void>(() => undefined);
  useEffect(() => {
    setError("");
    refresh.current = () => undefined;
    if (!run || !window.adaml) return;
    const bridge = window.adaml;
    let disposed = false;
    let pending = false;
    let updateAgain = false;
    let cursor = 0;
    let socket: WebSocket | undefined;
    let retry: number | undefined;
    let debounce: number | undefined;
    let terminal = false;
    let backoff = 500;
    async function load() {
      if (disposed) return;
      if (pending) { updateAgain = true; return; }
      pending = true;
      try {
        const snapshot = await workflow<Snapshot>("snapshot", run);
        if (disposed) return;
        setResult({ id: run, snapshot });
        setError("");
        terminal = ["completed", "cancelled"].includes(snapshot.overview.status);
      } catch (failure) {
        if (!disposed) setError(failure instanceof Error ? failure.message : "Workflow evidence is unavailable.");
      } finally {
        pending = false;
        if (updateAgain && !disposed) { updateAgain = false; void load(); }
      }
    }
    async function connect() {
      try {
        const address = new URL(await bridge.socketUrl());
        if (disposed || terminal) return;
        address.searchParams.set("inspection_run_id", run);
        address.searchParams.set("after", String(cursor));
        socket = new WebSocket(address);
        socket.onmessage = ({ data }) => {
          try {
            const event = JSON.parse(data) as Event & { type: string };
            if (event.run_id !== run) return;
            if (event.type === "inspection.event") {
              if (!Number.isSafeInteger(event.sequence_number) || event.sequence_number <= cursor) return;
              if (event.sequence_number !== cursor + 1) { socket?.close(); void load(); return; }
              cursor = event.sequence_number;
              backoff = 500;
            }
            if (event.type === "inspection.event" || event.type === "inspection.status") {
              window.clearTimeout(debounce);
              debounce = window.setTimeout(load, 180);
            }
          } catch {
            if (!disposed) setError("An activity event could not be read.");
          }
        };
        socket.onclose = () => { if (!disposed && !terminal) { retry = window.setTimeout(connect, backoff); backoff = Math.min(10000, backoff * 2); } };
      } catch {
        if (!disposed && !terminal) { retry = window.setTimeout(connect, backoff); backoff = Math.min(10000, backoff * 2); }
      }
    }
    refresh.current = () => void load();
    void load();
    void connect();
    const polling = window.setInterval(() => { if (!terminal) void load(); }, 4500);
    return () => {
      disposed = true;
      window.clearInterval(polling);
      window.clearTimeout(retry);
      window.clearTimeout(debounce);
      socket?.close();
    };
  }, [run]);
  return { snapshot: result?.id === run ? result.snapshot : undefined, error, refresh: () => refresh.current() };
}
