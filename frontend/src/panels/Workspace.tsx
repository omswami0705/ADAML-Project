/** Keeps the three workspace regions independently scrollable and keyboard-resizable. */
import { type CSSProperties, type ReactNode, useEffect, useRef, useState } from "react";
import { PanelLeftClose, PanelLeftOpen } from "lucide-react";

const titles = ["Conversation", "Live agent activity", "Dataset workspace"];
const minimum = 18;
const maximum = 35;

export function Workspace({ children, resetToken = 0 }: { children: [ReactNode, ReactNode, ReactNode]; resetToken?: number }) {
  const [widths, setWidths] = useState([25, 25]);
  const [collapsed, setCollapsed] = useState([false, false, false]);
  const grid = useRef<HTMLElement>(null);
  useEffect(() => { setWidths([25, 25]); setCollapsed([false, false, false]); }, [resetToken]);
  function resize(side: number, value: number) {
    setWidths(current => current.map((width, index) => side === index ? Math.min(maximum, Math.max(minimum, value)) : width));
  }

  return <main className="workspace" ref={grid} style={{
    "--left": collapsed[0] ? "44px" : widths[0] + "%",
    "--middle": collapsed[1] ? "44px" : "minmax(0, 1fr)",
    "--right": collapsed[2] ? "44px" : widths[1] + "%",
  } as CSSProperties}>
    {titles.map((title, index) => <section key={title} className="panel" data-collapsed={collapsed[index]} aria-label={title}>
      <header className="panel-header">
        <h2>{title}</h2>
        <button className="icon-button" aria-label={(collapsed[index] ? "Expand " : "Collapse ") + title} aria-expanded={!collapsed[index]} onClick={() => setCollapsed(current => current.map((value, i) => i === index ? !value : value))}>
          {collapsed[index] ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
        </button>
      </header>
      <div className="panel-body" hidden={collapsed[index]}>{children[index]}</div>
      {index < 2 && !collapsed[index === 0 ? 0 : 2] && <div className="splitter" role="separator" tabIndex={0}
        aria-label={"Resize " + titles[index === 0 ? 0 : 2]} aria-orientation="vertical" aria-valuemin={minimum}
        aria-valuemax={maximum} aria-valuenow={widths[index]} onKeyDown={event => {
          if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
          event.preventDefault();
          resize(index, widths[index] + (event.key === "ArrowRight" ? 1 : -1) * (index === 0 ? 1 : -1));
        }} onPointerDown={event => event.currentTarget.setPointerCapture(event.pointerId)} onPointerMove={event => {
          if (!event.currentTarget.hasPointerCapture(event.pointerId) || !grid.current) return;
          const bounds = grid.current.getBoundingClientRect();
          const offset = index === 0 ? event.clientX - bounds.left : bounds.right - event.clientX;
          resize(index, 100 * offset / bounds.width);
        }} />}
    </section>)}
  </main>;
}
