// One typed function per backend route. Centralising the URL strings here
// means a route path only ever appears once — the same discipline as not
// repeating a magic number.

import { apiFetch } from './client'
import type {
  Claim,
  Decision,
  DatasetFinding,
  DatasetProfile,
  Investigation,
  ModelRegistry,
  PlanRevisionAccepted,
  PlanVersion,
  Project,
  SkepticReport,
  TaskType,
  UploadResponse,
  User,
} from './types'

// --- auth ---

export function login(email: string, password: string) {
  return apiFetch<{ access_token: string; expires_in: number }>('/api/v1/auth/login', {
    method: 'POST',
    body: { email, password },
  })
}

export function register(email: string, password: string) {
  return apiFetch<User>('/api/v1/auth/register', { method: 'POST', body: { email, password } })
}

export function logout() {
  return apiFetch<void>('/api/v1/auth/logout', { method: 'POST' })
}

export function me() {
  return apiFetch<User>('/api/v1/auth/me')
}

// --- projects ---

export function listProjects() {
  return apiFetch<Project[]>('/api/v1/projects')
}

export function createProject(name: string, description: string | null) {
  return apiFetch<Project>('/api/v1/projects', { method: 'POST', body: { name, description } })
}

export function getProject(projectId: string) {
  return apiFetch<Project>(`/api/v1/projects/${projectId}`)
}

// --- datasets ---

export function listDatasets(projectId: string) {
  return apiFetch<{ id: string; project_id: string; name: string; created_at: string }[]>(
    `/api/v1/projects/${projectId}/datasets`,
  )
}

export function uploadDataset(projectId: string, file: File, name?: string) {
  const form = new FormData()
  form.append('file', file)
  if (name) form.append('name', name)
  return apiFetch<UploadResponse>(`/api/v1/projects/${projectId}/datasets`, {
    method: 'POST',
    body: form,
  })
}

export function uploadDatasetVersion(datasetId: string, file: File) {
  const form = new FormData()
  form.append('file', file)
  return apiFetch<UploadResponse>(`/api/v1/datasets/${datasetId}/versions`, {
    method: 'POST',
    body: form,
  })
}

export function listDatasetVersions(datasetId: string) {
  return apiFetch<{ id: string; version: number; size_bytes: number; checksum_sha256: string }[]>(
    `/api/v1/datasets/${datasetId}/versions`,
  )
}

// --- profiles ---

export function getProfile(datasetVersionId: string) {
  return apiFetch<DatasetProfile>(`/api/v1/dataset-versions/${datasetVersionId}/profile`)
}

export function listFindings(datasetVersionId: string) {
  return apiFetch<DatasetFinding[]>(`/api/v1/dataset-versions/${datasetVersionId}/findings`)
}

// --- investigations & plans ---

export function createInvestigation(params: {
  dataset_version_id: string
  user_request: string
  task_type: TaskType
  target: string
  time_column: string | null
}) {
  return apiFetch<Investigation>('/api/v1/investigations', { method: 'POST', body: params })
}

export function listInvestigationsForProject(projectId: string) {
  return apiFetch<Investigation[]>(`/api/v1/projects/${projectId}/investigations`)
}

export function getInvestigation(investigationId: string) {
  return apiFetch<Investigation>(`/api/v1/investigations/${investigationId}`)
}

export function listPlanVersions(investigationId: string) {
  return apiFetch<PlanVersion[]>(`/api/v1/investigations/${investigationId}/plans`)
}

export function getPlanVersion(planVersionId: string) {
  return apiFetch<PlanVersion>(`/api/v1/plans/${planVersionId}`)
}

export function approvePlanVersion(planVersionId: string) {
  return apiFetch<PlanVersion>(`/api/v1/plans/${planVersionId}/approve`, { method: 'POST' })
}

export function rejectPlanVersion(planVersionId: string) {
  return apiFetch<PlanVersion>(`/api/v1/plans/${planVersionId}/reject`, { method: 'POST' })
}

export function revisePlanVersion(planVersionId: string, requestedChange: string, reason: string) {
  return apiFetch<PlanRevisionAccepted>(`/api/v1/plans/${planVersionId}/revise`, {
    method: 'POST',
    body: { requested_change: requestedChange, reason },
  })
}

// --- evidence, skeptic, decision ---

export function listEvidence(investigationId: string) {
  return apiFetch<import('./types').EvidenceRow[]>(
    `/api/v1/investigations/${investigationId}/evidence`,
  )
}

export function listClaims(investigationId: string) {
  return apiFetch<Claim[]>(`/api/v1/investigations/${investigationId}/claims`)
}

export function listSkepticReports(investigationId: string) {
  return apiFetch<SkepticReport[]>(`/api/v1/investigations/${investigationId}/skeptic-reports`)
}

export function getDecision(investigationId: string) {
  return apiFetch<Decision | null>(`/api/v1/investigations/${investigationId}/decision`)
}

// --- model registry ---

export function getModelRegistry() {
  return apiFetch<ModelRegistry>('/api/v1/model-registry')
}

// --- cost and timing (week 14) ---

export function listInvestigationRuns(investigationId: string) {
  return apiFetch<import('./types').InvestigationRuns>(
    `/api/v1/investigations/${investigationId}/runs`,
  )
}
