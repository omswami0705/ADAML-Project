/** Type the lazy-loaded basic Plotly distribution used by the desktop charts. */
declare module "plotly.js-basic-dist-min" {
  const plotly: {
    newPlot(element: HTMLElement, data: unknown[], layout: unknown, options: unknown): Promise<unknown>;
    purge(element: HTMLElement): void;
  };
  export default plotly;
}
