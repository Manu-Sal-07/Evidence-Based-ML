import { useCallback, useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import * as api from '../api/endpoints'
import { ApiError } from '../api/client'
import { ErrorBanner } from '../components/ErrorBanner'
import { PlanCard } from '../components/PlanCard'
import { SkepticFindingsList } from '../components/SkepticFindingsList'
import { EvidenceCard } from '../components/EvidenceCard'
import { CostTimingPanel } from '../components/CostTimingPanel'
import type {
  Claim,
  Decision,
  EvidenceRow,
  Investigation,
  InvestigationRuns,
  PlanVersion,
  SkepticReport,
} from '../api/types'

const TERMINAL_STATUSES = new Set(['COMPLETED', 'FAILED', 'CANCELLED'])

// A human sentence per status, not a recap of the enum — several of these
// are the only place in the UI that says training happens in an isolated
// Docker sandbox at all, since that step has no other visible trace in the
// browser (it runs entirely on the worker process; see EXECUTING below).
const STATUS_LABELS: Record<string, string> = {
  CREATED: 'Just created — waiting for the worker to pick it up',
  UNDERSTANDING: 'Reading the request against the dataset profile',
  INVESTIGATING: 'Checking for leakage before any plan is proposed',
  PLANNING: 'Asking the model to propose experiment plans',
  AWAITING_APPROVAL: 'Waiting for a plan to be approved',
  EXECUTING: 'Training baseline and candidate in isolated sandbox containers',
  EVALUATING: 'Comparing results and running the Skeptic',
  COMPLETED: 'Finished',
  FAILED: 'Failed',
  CANCELLED: 'Cancelled',
  NEEDS_LLM: 'Paused — the configured LLM provider was unreachable',
}

export function InvestigationDetailPage() {
  const { investigationId } = useParams<{ investigationId: string }>()
  const [investigation, setInvestigation] = useState<Investigation | null>(null)
  const [plans, setPlans] = useState<PlanVersion[]>([])
  const [evidence, setEvidence] = useState<EvidenceRow[]>([])
  const [claims, setClaims] = useState<Claim[]>([])
  const [skepticReports, setSkepticReports] = useState<SkepticReport[]>([])
  const [decision, setDecision] = useState<Decision | null>(null)
  const [usage, setUsage] = useState<InvestigationRuns | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [actingOn, setActingOn] = useState<string | null>(null)
  const [revisionFormFor, setRevisionFormFor] = useState<string | null>(null)
  const [requestedChange, setRequestedChange] = useState('')
  const [revisionReason, setRevisionReason] = useState('')
  const [revisionNotice, setRevisionNotice] = useState<string | null>(null)

  const load = useCallback(async () => {
    if (!investigationId) return
    try {
      const [inv, planVersions, evidenceRows, claimRows, reports, dec, runs] = await Promise.all([
        api.getInvestigation(investigationId),
        api.listPlanVersions(investigationId),
        api.listEvidence(investigationId),
        api.listClaims(investigationId),
        api.listSkepticReports(investigationId),
        api.getDecision(investigationId),
        api.listInvestigationRuns(investigationId),
      ])
      setInvestigation(inv)
      setPlans(planVersions)
      setEvidence(evidenceRows)
      setClaims(claimRows)
      setSkepticReports(reports)
      setDecision(dec)
      setUsage(runs)
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to load investigation')
    }
  }, [investigationId])

  useEffect(() => {
    load()
  }, [load])

  // The graph runs on the worker, not this request — poll while the
  // investigation is still in a non-terminal state, the same way the golden
  // path test waits for `executions` to settle, just on a clock instead of a
  // DB poll loop.
  useEffect(() => {
    if (!investigation || TERMINAL_STATUSES.has(investigation.status)) return
    const timer = setInterval(load, 4000)
    return () => clearInterval(timer)
  }, [investigation, load])

  async function handleApprove(planVersionId: string) {
    setError(null)
    setActingOn(planVersionId)
    try {
      await api.approvePlanVersion(planVersionId)
      await load()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Approve failed')
    } finally {
      setActingOn(null)
    }
  }

  async function handleReject(planVersionId: string) {
    setError(null)
    setActingOn(planVersionId)
    try {
      await api.rejectPlanVersion(planVersionId)
      await load()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Reject failed')
    } finally {
      setActingOn(null)
    }
  }

  function openRevisionForm(planVersionId: string) {
    setRevisionNotice(null)
    setRequestedChange('')
    setRevisionReason('')
    setRevisionFormFor(planVersionId)
  }

  async function handleRequestRevision(planVersionId: string) {
    setError(null)
    setActingOn(planVersionId)
    try {
      await api.revisePlanVersion(planVersionId, requestedChange, revisionReason)
      setRevisionFormFor(null)
      // The worker writes the new version asynchronously — this call only
      // enqueued the job (`CLAUDE.md` §6: no LLM call inside a request), so
      // there is nothing new to show yet. The 4s poll below picks it up once
      // the revision lands.
      setRevisionNotice('Revision requested — a new version will appear here shortly.')
      await load()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Requesting a revision failed')
    } finally {
      setActingOn(null)
    }
  }

  if (!investigation) {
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
        <Link to={`/projects/${investigation.project_id}`}>← Project</Link>
      </p>
      <h1>Investigation</h1>
      <p>
        <span className={`status status-${investigation.status.toLowerCase()}`}>
          {investigation.status}
        </span>{' '}
        <span className="hint">
          {STATUS_LABELS[investigation.status] ?? investigation.status}
        </span>
      </p>
      <ErrorBanner message={error} />

      <section>
        <h2>Plans</h2>
        {revisionNotice && <p className="page-status">{revisionNotice}</p>}
        {plans.length === 0 ? (
          <p className="page-status">No plan proposed yet.</p>
        ) : (
          <ul className="card-list">
            {plans.map((plan) => {
              // The baseline is the fixed floor every candidate is measured
              // against — the API refuses a revision request against it
              // (`PlanService.request_revision`), so the button is not
              // offered here either.
              const isBaseline = plan.spec.is_baseline === true
              return (
                <li key={plan.id}>
                  <PlanCard plan={plan} />
                  {plan.status === 'PROPOSED' && (
                    <div className="actions">
                      <button
                        type="button"
                        onClick={() => handleApprove(plan.id)}
                        disabled={actingOn === plan.id}
                      >
                        Approve
                      </button>
                      <button
                        type="button"
                        onClick={() => handleReject(plan.id)}
                        disabled={actingOn === plan.id}
                      >
                        Reject
                      </button>
                      {!isBaseline && (
                        <button
                          type="button"
                          onClick={() => openRevisionForm(plan.id)}
                          disabled={actingOn === plan.id}
                        >
                          Request changes
                        </button>
                      )}
                    </div>
                  )}
                  {revisionFormFor === plan.id && (
                    <form
                      className="form"
                      onSubmit={(e) => {
                        e.preventDefault()
                        handleRequestRevision(plan.id)
                      }}
                    >
                      <label>
                        What should change?
                        <textarea
                          value={requestedChange}
                          onChange={(e) => setRequestedChange(e.target.value)}
                          required
                          minLength={1}
                          maxLength={2000}
                        />
                      </label>
                      <label>
                        Why?
                        <textarea
                          value={revisionReason}
                          onChange={(e) => setRevisionReason(e.target.value)}
                          required
                          minLength={1}
                          maxLength={2000}
                        />
                      </label>
                      <div className="actions">
                        <button type="submit" disabled={actingOn === plan.id}>
                          Submit
                        </button>
                        <button type="button" onClick={() => setRevisionFormFor(null)}>
                          Cancel
                        </button>
                      </div>
                    </form>
                  )}
                </li>
              )
            })}
          </ul>
        )}
      </section>

      <section>
        <h2>Skeptic reports</h2>
        {skepticReports.length === 0 ? (
          <p className="page-status">No verdict yet.</p>
        ) : (
          <ul className="card-list">
            {skepticReports.map((report) => (
              <li key={report.id} className="card">
                <div className={`status status-${report.verdict.toLowerCase()}`}>
                  {report.verdict.replaceAll('_', ' ')}
                </div>
                {report.narrative && <p>{report.narrative}</p>}
                <SkepticFindingsList findings={report.findings} />
              </li>
            ))}
          </ul>
        )}
      </section>

      <section>
        <h2>Decision</h2>
        {decision === null ? (
          <p className="page-status">Not decided yet.</p>
        ) : (
          <div className="card">
            <div>
              {decision.recommendation} ({decision.confidence} confidence)
            </div>
            <p>{decision.reasoning}</p>
            {decision.tradeoffs.length > 0 && (
              <>
                <h3>Trade-offs</h3>
                <ul>
                  {decision.tradeoffs.map((t) => (
                    <li key={t}>{t}</li>
                  ))}
                </ul>
              </>
            )}
            {decision.limitations.length > 0 && (
              <>
                <h3>Limitations</h3>
                <ul>
                  {decision.limitations.map((l) => (
                    <li key={l}>{l}</li>
                  ))}
                </ul>
              </>
            )}
            {decision.next_steps.length > 0 && (
              <>
                <h3>Next steps</h3>
                <ul>
                  {decision.next_steps.map((s) => (
                    <li key={s}>{s}</li>
                  ))}
                </ul>
              </>
            )}
          </div>
        )}
      </section>

      <section>
        <h2>Cost &amp; timing</h2>
        <CostTimingPanel usage={usage} />
      </section>

      <section>
        <h2>Claims</h2>
        {claims.length === 0 ? (
          <p className="page-status">No claims yet.</p>
        ) : (
          <ul className="card-list">
            {claims.map((claim) => (
              <li key={claim.id} className="card">
                <div>{claim.text}</div>
                <span className={`status status-${claim.status.toLowerCase()}`}>
                  {claim.status}
                </span>
                <ul>
                  {claim.evidence.map((link) => (
                    <li key={link.evidence_id}>
                      {link.relation} — {link.evidence_id.slice(0, 8)}…
                    </li>
                  ))}
                </ul>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section>
        <h2>Evidence</h2>
        {evidence.length === 0 ? (
          <p className="page-status">No evidence collected yet.</p>
        ) : (
          <ul className="card-list">
            {evidence.map((row) => (
              <li key={row.id}>
                <EvidenceCard row={row} />
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  )
}
