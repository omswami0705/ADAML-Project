/** Types the restricted Electron preload surface consumed by the React shell. */
interface Window {
  adaml?: {
    startup(retry?: boolean): Promise<{ stage: string; error: string; logs: string; readiness?: { checks: Record<string, boolean> } }>;
    exports(operation: string, run: string, id?: string, input?: unknown): Promise<unknown>;
    health(): Promise<boolean>;
    socketUrl(): Promise<string>;
    inspectRuns(offset?: number): Promise<{ run_id: string; status: string }[]>;
    inspectRun(id: string): Promise<unknown>;
    workflow(operation: string, id?: string, payload?: unknown, interaction?: string): Promise<unknown>;
    uploadCsv(file: File): Promise<{ dataset: DatasetRecord; profile: DatasetProfile }>;
    confirmCsv(id: string, task: string, target: string | null): Promise<DatasetRecord>;
  };
}

interface DatasetRecord {
  id: string;
  run_id: string;
  ready: boolean;
  metadata: { name: string; row_count: number; column_count: number; target_column?: string | null };
  validation: { errors: string[]; warnings: string[] };
}

interface DatasetProfile {
  columns: string[];
  dtypes: Record<string, string>;
  preview: Record<string, string | number | boolean | null>[];
  missing?: Record<string, number>;
  duplicates?: number;
}
