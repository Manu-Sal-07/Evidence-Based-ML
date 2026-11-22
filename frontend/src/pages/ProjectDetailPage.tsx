import { useCallback, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { Link, useParams } from 'react-router-dom'
import * as api from '../api/endpoints'
import { ApiError } from '../api/client'
import { ErrorBanner } from '../components/ErrorBanner'
import type { DatasetVersion, Investigation, Project, TaskType } from '../api/types'

interface DatasetRow {
  id: string
  name: string
  created_at: string
}

const TASK_TYPES: TaskType[] = ['binary_classification', 'multiclass_classification', 'regression']

export function ProjectDetailPage() {
  const { projectId } = useParams<{ projectId: string }>()
  const [project, setProject] = useState<Project | null>(null)
  const [datasets, setDatasets] = useState<DatasetRow[] | null>(null)
  const [investigations, setInvestigations] = useState<Investigation[] | null>(null)
  const [versionsByDataset, setVersionsByDataset] = useState<Record<string, DatasetVersion[]>>({})
  const [error, setError] = useState<string | null>(null)

  // upload form
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)

  // new investigation form
  const [selectedDataset, setSelectedDataset] = useState('')
  const [selectedVersion, setSelectedVersion] = useState('')
  const [taskType, setTaskType] = useState<TaskType>('binary_classification')
  const [target, setTarget] = useState('')
  const [timeColumn, setTimeColumn] = useState('')
  const [userRequest, setUserRequest] = useState('')
  const [creatingInvestigation, setCreatingInvestigation] = useState(false)

  const load = useCallback(async () => {
    if (!projectId) return
    try {
      const [proj, ds, inv] = await Promise.all([
        api.getProject(projectId),
        api.listDatasets(projectId),
        api.listInvestigationsForProject(projectId),
      ])
      setProject(proj)
      setDatasets(ds)
      setInvestigations(inv)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to load project')
    }
  }, [projectId])

  useEffect(() => {
    load()
  }, [load])

  async function loadVersions(datasetId: string) {
    if (versionsByDataset[datasetId]) return
    try {
      const versions = await api.listDatasetVersions(datasetId)
      setVersionsByDataset((prev) => ({ ...prev, [datasetId]: versions }))
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to load versions')
    }
  }

  async function handleUpload(e: FormEvent) {
    e.preventDefault()
    if (!projectId || !uploadFile) return
    setError(null)
    setUploading(true)
    try {
      await api.uploadDataset(projectId, uploadFile)
      setUploadFile(null)
      await load()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Upload failed')
    } finally {
      setUploading(false)
    }
  }

  async function handleSelectDataset(datasetId: string) {
    setSelectedDataset(datasetId)
    setSelectedVersion('')
    if (datasetId) await loadVersions(datasetId)
  }

  async function handleCreateInvestigation(e: FormEvent) {
    e.preventDefault()
    if (!selectedVersion) {
      setError('Choose a dataset version first')
      return
    }
    setError(null)
    setCreatingInvestigation(true)
    try {
      const investigation = await api.createInvestigation({
        dataset_version_id: selectedVersion,
        user_request: userRequest,
        task_type: taskType,
        target,
        time_column: timeColumn || null,
      })
      setInvestigations((prev) => [...(prev ?? []), investigation])
      setTarget('')
      setTimeColumn('')
      setUserRequest('')
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to create investigation')
    } finally {
      setCreatingInvestigation(false)
    }
  }

  if (!project) {
    return (
      <div>
        <ErrorBanner message={error} />
        {!error && <p className="page-status">Loading…</p>}
      </div>
    )
  }

  return (
    <div>
      <p>
        <Link to="/projects">← Projects</Link>
      </p>
      <h1>{project.name}</h1>
      {project.description && <p>{project.description}</p>}
      <ErrorBanner message={error} />

      <section>
        <h2>Datasets</h2>
        <form onSubmit={handleUpload} className="form form-inline">
          <input
            type="file"
            accept=".csv"
            onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
            required
          />
          <button type="submit" disabled={uploading || !uploadFile}>
            {uploading ? 'Uploading…' : 'Upload CSV'}
          </button>
        </form>

        {datasets === null ? (
          <p className="page-status">Loading…</p>
        ) : datasets.length === 0 ? (
          <p className="page-status">No datasets yet.</p>
        ) : (
          <ul className="card-list">
            {datasets.map((d) => (
              <li key={d.id} className="card">
                <strong>{d.name}</strong>
                <button type="button" onClick={() => loadVersions(d.id)}>
                  Show versions
                </button>
                {versionsByDataset[d.id] && (
                  <ul>
                    {versionsByDataset[d.id].map((v) => (
                      <li key={v.id}>
                        v{v.version} — {v.size_bytes} bytes — {v.checksum_sha256.slice(0, 12)}…
                      </li>
                    ))}
                  </ul>
                )}
              </li>
            ))}
          </ul>
        )}
      </section>

      <section>
        <h2>Start an investigation</h2>
        <form onSubmit={handleCreateInvestigation} className="form">
          <label>
            Dataset
            <select
              value={selectedDataset}
              onChange={(e) => handleSelectDataset(e.target.value)}
              required
            >
              <option value="">Choose a dataset</option>
              {datasets?.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Version
            <select
              value={selectedVersion}
              onChange={(e) => setSelectedVersion(e.target.value)}
              required
              disabled={!selectedDataset}
            >
              <option value="">Choose a version</option>
              {(versionsByDataset[selectedDataset] ?? []).map((v) => (
                <option key={v.id} value={v.id}>
                  v{v.version}
                </option>
              ))}
            </select>
          </label>
          <label>
            Task type
            <select value={taskType} onChange={(e) => setTaskType(e.target.value as TaskType)}>
              {TASK_TYPES.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </label>
          <label>
            Target column
            <input value={target} onChange={(e) => setTarget(e.target.value)} required />
          </label>
          <label>
            Time column (optional)
            <input value={timeColumn} onChange={(e) => setTimeColumn(e.target.value)} />
          </label>
          <label>
            What do you want to know?
            <textarea
              value={userRequest}
              onChange={(e) => setUserRequest(e.target.value)}
              required
              minLength={1}
              maxLength={4000}
            />
          </label>
          <button type="submit" disabled={creatingInvestigation}>
            {creatingInvestigation ? 'Starting…' : 'Start investigation'}
          </button>
        </form>
      </section>

      <section>
        <h2>Investigations</h2>
        {investigations === null ? (
          <p className="page-status">Loading…</p>
        ) : investigations.length === 0 ? (
          <p className="page-status">None yet.</p>
        ) : (
          <ul className="card-list">
            {investigations.map((inv) => (
              <li key={inv.id} className="card">
                <Link to={`/investigations/${inv.id}`}>{inv.id}</Link>
                <span className={`status status-${inv.status.toLowerCase()}`}>{inv.status}</span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  )
}
