// Mirrors the Pydantic response models in src/app/api/routes/*.py.
// Kept as plain interfaces, hand-written rather than generated: six endpoints
// don't justify an OpenAPI codegen step, and a mismatch here fails loudly
// (a missing field shows up blank) rather than silently.

export interface User {
  id: string
  email: string
  role: string
}

export interface Project {
  id: string
  name: string
  description: string | null
  created_at: string
}

export interface Dataset {
  id: string
  project_id: string
  name: string
  created_at: string
}

export interface DatasetVersion {
  id: string
  version: number
  size_bytes: number
  checksum_sha256: string
}

export interface UploadResponse {
  dataset: Dataset
  version: DatasetVersion
  status: string
  job_id: string | null
}

export interface DatasetFinding {
  id: string
  code: string
  severity: string
  column_name: string | null
  confidence: number | null
  detail: Record<string, unknown>
  detector: string
  detector_version: string
}

export interface DatasetProfile {
  dataset_version_id: string
  profiler_version: string
  computed_at: string
  profile: Record<string, unknown>
}

export type TaskType = 'binary_classification' | 'multiclass_classification' | 'regression'

export interface Investigation {
  id: string
  project_id: string
  dataset_version_id: string
  status: string
  problem_spec: Record<string, unknown> | null
  created_at: string
  job_id: string | null
}

export interface PlanVersion {
  id: string
  plan_id: string
  version: number
  status: string
  created_by: string
  spec: Record<string, unknown>
  rationale: string | null
  approved_at: string | null
  job_id: string | null
}

export interface PlanRevisionAccepted {
  plan_version_id: string
  job_id: string
}

export interface EvidenceLink {
  evidence_id: string
  relation: string
  weight: number | null
}

export interface EvidenceRow {
  id: string
  kind: string
  payload: Record<string, unknown>
  tool: string
  tool_version: string
  parameters: Record<string, unknown>
  dataset_version_id: string | null
  execution_id: string | null
  experiment_id: string | null
  created_at: string
}

export interface Claim {
  id: string
  text: string
  status: string
  confidence: number | null
  created_by: string
  created_at: string
  evidence: EvidenceLink[]
}

export interface SkepticReport {
  id: string
  execution_id: string
  verdict: string
  findings: Record<string, unknown>[]
  narrative: string | null
  policy_version: string
  created_at: string
}

export interface ModelSpec {
  key: string
  display_name: string
  supported_tasks: string[]
  is_baseline: boolean
}

export interface MetricSpec {
  key: string
  display_name: string
  supported_tasks: string[]
  greater_is_better: boolean
}

export interface ModelRegistry {
  models: ModelSpec[]
  metrics: MetricSpec[]
}

export interface Decision {
  id: string
  recommendation: string
  confidence: string
  reasoning: string
  tradeoffs: string[]
  limitations: string[]
  next_steps: string[]
  cited_evidence: string[]
  created_at: string
}

// Week 14 — `GET /investigations/{id}/runs`. Money arrives as a decimal
// string (never a float) and as `null` when a step spent tokens on a model
// with no configured rate: "unknown", which the UI must not render as $0.
export interface AgentRun {
  id: string
  node: string
  kind: 'LLM' | 'DETERMINISTIC'
  status: 'OK' | 'FAILED' | 'ERROR'
  error: string | null
  model: string | null
  llm_calls: number
  prompt_tokens: number
  completion_tokens: number
  duration_ms: number
  started_at: string
  estimated_cost_usd: string | null
}

export interface UsageTotals {
  llm_calls: number
  prompt_tokens: number
  completion_tokens: number
  step_duration_ms: number
  estimated_cost_usd: string | null
  unpriced_models: string[]
}

export interface InvestigationRuns {
  runs: AgentRun[]
  totals: UsageTotals
}
