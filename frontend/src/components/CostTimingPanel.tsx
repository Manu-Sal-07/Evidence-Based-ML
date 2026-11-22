import type { InvestigationRuns } from '../api/types'

// Week 14's "Cost & timing" panel. Every figure here is either a measured
// fact (tokens the provider reported, milliseconds the worker timed) or a
// read-time multiplication by a configured rate — nothing is estimated in
// the browser, and nothing is rounded into a claim it cannot support.

function formatDuration(ms: number): string {
  if (ms < 1000) return `${ms} ms`
  const seconds = ms / 1000
  if (seconds < 60) return `${seconds.toFixed(1)} s`
  const minutes = Math.floor(seconds / 60)
  return `${minutes} min ${Math.round(seconds % 60)} s`
}

// `null` means "spent tokens on a model nobody configured a rate for". It is
// shown as a dash with a reason, never as $0 — zero would claim the call was
// free, which is true of a local model and false of every hosted one.
function formatCost(cost: string | null): string {
  if (cost === null) return '—'
  return `$${cost}`
}

export function CostTimingPanel({ usage }: { usage: InvestigationRuns | null }) {
  if (usage === null || usage.runs.length === 0) {
    return <p className="page-status">No steps have run yet.</p>
  }

  const { runs, totals } = usage
  return (
    <div className="card">
      <div className="usage-totals">
        <div>
          <div className="hint">Model calls</div>
          <strong>{totals.llm_calls}</strong>
        </div>
        <div>
          <div className="hint">Tokens (prompt / completion)</div>
          <strong>
            {totals.prompt_tokens.toLocaleString()} / {totals.completion_tokens.toLocaleString()}
          </strong>
        </div>
        <div>
          <div className="hint">Time in steps</div>
          <strong>{formatDuration(totals.step_duration_ms)}</strong>
        </div>
        <div>
          <div className="hint">Estimated cost</div>
          <strong>{formatCost(totals.estimated_cost_usd)}</strong>
        </div>
      </div>
      {totals.unpriced_models.length > 0 && (
        <p className="hint">
          Cost unknown: no rate is configured for {totals.unpriced_models.join(', ')} (set{' '}
          <code>LLM_PRICES</code>). Tokens are exact either way.
        </p>
      )}
      <p className="hint">
        Time in steps excludes time spent waiting for a human to approve a plan.
      </p>
      <div className="table-scroll">
        <table className="usage-table">
          <thead>
            <tr>
              <th>Step</th>
              <th>Kind</th>
              <th>Status</th>
              <th className="num">Calls</th>
              <th className="num">Tokens</th>
              <th className="num">Time</th>
              <th className="num">Cost</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((run) => (
              <tr key={run.id}>
                <td>
                  {run.node}
                  {run.model && <div className="hint">{run.model}</div>}
                </td>
                <td>{run.kind === 'LLM' ? 'LLM' : 'Deterministic'}</td>
                <td>
                  <span className={`status status-run-${run.status.toLowerCase()}`}>
                    {run.status}
                  </span>
                  {run.error && <div className="hint">{run.error}</div>}
                </td>
                <td className="num">{run.llm_calls}</td>
                <td className="num">
                  {(run.prompt_tokens + run.completion_tokens).toLocaleString()}
                </td>
                <td className="num">{formatDuration(run.duration_ms)}</td>
                <td className="num">{formatCost(run.estimated_cost_usd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
