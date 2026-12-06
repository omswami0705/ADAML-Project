/** Provide typed desktop workflow calls over the fixed-purpose Electron bridge. */
export type Status = "created" | "running" | "waiting_for_user" | "paused" | "completed" | "failed" | "cancelled";
export type Run = { run_id: string; project_id: string; status: Status; error?: string | null };
export type Evidence = Record<string, unknown>;
export type Candidate = {
  id: string;
  metadata: { name: string; dataset_id?: string; provider?: string; row_count?: number | null; column_count?: number | null; target_column?: string | null; license?: string | null; description?: string; source_url?: string | null };
  compatibility?: { status?: string; reasons?: string[]; matches?: string[]; missing?: string[] };
  ranking_score?: number | null;
  dspm_prediction?: { displayed_suitability_score: number; readiness: string; model_version?: string; raw_prediction?: number; base_value?: number; aggregated_contributions: Record<string, number> };
  feature_values?: Evidence;
  feature_evidence?: Evidence;
  preliminary_baseline?: { score?: number | null };
};
export type Pending = { id: string; agent: string; kind: string; question: string; options: Evidence[] };
export type Event = { event_id: string; run_id: string; event_type: string; sequence_number: number; timestamp: string; agent_id: string; status?: string; message: string; payload?: Evidence };
export type State = {
  input: { prompt: string; guided?: boolean; optimize: boolean };
  pending?: Pending | null;
  interactions?: (Pending & { response?: Evidence })[];
  agents: Record<string, { status: string; activity?: string; seconds?: number }>;
  data: {
    requirements?: { project_title?: string; problem_statement?: string; domain?: string; expected_features?: string[]; dataset_id?: string | null; problem_type?: string; target_column?: string | null; assumptions?: string[] };
    resources?: { logical_cores: number; total_ram_bytes: number; available_ram_bytes: number; available_storage_bytes: number; threads: number };
    dataset?: { id: string; path: string; target?: string | null };
    dataset_candidates?: Candidate[];
    profile?: Evidence;
    models?: { name: string; reason: string; scaling?: string; estimated_cost?: string; parameters?: Evidence }[];
    selected_model?: { algorithm: string; supports_prediction: boolean };
    development?: { files: string[]; validation?: { validation_status?: string } };
  };
};
export type Snapshot = {
  overview: Run & { prompt: string };
  state: State;
  timeline: Event[];
  dspm?: { candidates?: Candidate[]; providers?: { provider: string; status: string }[]; dspm_method?: string } | null;
  training_job?: { status: string; error?: string | null } | null;
  training?: Record<string, Evidence>;
  statistics?: Record<string, number>;
};

export async function workflow<T>(operation: string, id?: string, payload?: unknown, interaction?: string): Promise<T> {
  const bridge = window.adaml;
  if (!bridge) throw new Error("Open the ADAML desktop application to reach the local backend.");
  return await bridge.workflow(operation, id, payload, interaction) as T;
}
export const active = (status?: Status) => status === "created" || status === "running" || status === "waiting_for_user";
export const label = (value: string) => value.replaceAll("_", " ");
