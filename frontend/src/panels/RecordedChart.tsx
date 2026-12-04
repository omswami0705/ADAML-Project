/** Render a single recorded Plotly chart on demand, with accessible numeric values alongside it. */
import { useEffect, useRef, useState } from "react";

type Plotly = {
  newPlot(element: HTMLElement, data: unknown[], layout: unknown, options: unknown): Promise<unknown>;
  purge(element: HTMLElement): void;
};

type Series = { name?: string; x: number[]; y: number[]; mode: "lines" | "markers" };

export default function RecordedChart({ title, names = [], values = [], series }: {
  title: string; names?: string[]; values?: number[]; series?: Series[];
}) {
  const host = useRef<HTMLDivElement>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let disposed = false;
    const element = host.current;
    let chart: Plotly | undefined;
    if (element) {
      void import("plotly.js-basic-dist-min").then(async ({ default: plotly }) => {
        if (disposed) return;
        chart = plotly;
        const textColor = getComputedStyle(element).color;
        await plotly.newPlot(element, series ? series.map(trace => ({ ...trace, type: "scatter" })) : [{ type: "bar", x: values, y: names, orientation: "h",
          marker: { color: values.map(value => value < 0 ? "#fb7185" : "#38bdf8") } }],
          { title: { text: title, font: { size: 14 } }, autosize: true, height: 260,
            margin: { l: 125, r: 16, t: 45, b: 40 }, paper_bgcolor: "transparent", plot_bgcolor: "transparent",
            font: { color: textColor }, yaxis: { automargin: true } },
          { responsive: true, displayModeBar: false, staticPlot: true });
        if (disposed) plotly.purge(element);
      }).catch(() => { if (!disposed) setError(true); });
    }
    return () => { disposed = true; if (element && chart) chart.purge(element); };
  }, [names, values, title, series]);
  return <figure className="min-w-0">
    <div ref={host} className="min-w-0" role="img" aria-label={title} />
    {error && <p className="muted">Chart rendering is unavailable. The values are listed below.</p>}
    <details><summary>Chart values</summary><dl>
      {series?.map((trace, index) => <div key={index}><dt>{trace.name ?? title}</dt>
        <dd>{trace.x.length} recorded points. First points {trace.x.slice(0, 5).map((x, i) => "(" + x.toFixed(3) + ", " + trace.y[i].toFixed(3) + ")").join(", ")}</dd>
      </div>)}
      {names.map((name, index) => <div key={name}>
      <dt>{name}</dt><dd>{values[index].toLocaleString(undefined, { maximumFractionDigits: 4 })}</dd>
    </div>)}</dl></details>
  </figure>;
}
