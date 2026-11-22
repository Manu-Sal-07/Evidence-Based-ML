import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { Link } from 'react-router-dom'
import * as api from '../api/endpoints'
import { ApiError } from '../api/client'
import { ErrorBanner } from '../components/ErrorBanner'
import type { Project } from '../api/types'

export function ProjectsPage() {
  const [projects, setProjects] = useState<Project[] | null>(null)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [creating, setCreating] = useState(false)

  useEffect(() => {
    api
      .listProjects()
      .then(setProjects)
      .catch((err) => setError(err instanceof ApiError ? err.message : 'Failed to load projects'))
  }, [])

  async function handleCreate(e: FormEvent) {
    e.preventDefault()
    setError(null)
    setCreating(true)
    try {
      const project = await api.createProject(name, description || null)
      setProjects((prev) => [...(prev ?? []), project])
      setName('')
      setDescription('')
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to create project')
    } finally {
      setCreating(false)
    }
  }

  return (
    <div>
      <h1>Projects</h1>
      <ErrorBanner message={error} />

      <form onSubmit={handleCreate} className="form form-inline">
        <input
          placeholder="Project name"
          value={name}
          onChange={(e) => setName(e.target.value)}
          required
        />
        <input
          placeholder="Description (optional)"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
        />
        <button type="submit" disabled={creating}>
          {creating ? 'Creating…' : 'New project'}
        </button>
      </form>

      {projects === null ? (
        <p className="page-status">Loading…</p>
      ) : projects.length === 0 ? (
        <p className="page-status">No projects yet — create one above.</p>
      ) : (
        <ul className="card-list">
          {projects.map((project) => (
            <li key={project.id} className="card">
              <Link to={`/projects/${project.id}`}>{project.name}</Link>
              {project.description && <p>{project.description}</p>}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
