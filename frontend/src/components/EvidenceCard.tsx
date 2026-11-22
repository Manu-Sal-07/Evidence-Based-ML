import { Fragment } from 'react'
import { useModelRegistry } from '../hooks/useModelRegistry'
import type { EvidenceRow } from '../api/types'

interface MetricSummary {
  mean: number
  stdev: number
  min: number
  max: number
  n_folds: number
}

function fmt(n: number): string {
  return Number.isFinite(n) ? n.toFixed(4) : String(n)
}

function ModelPerformanceTable({ payload }: { payload: Record<string, unknown> }) {
  const { metricLabel } = useModelRegistry()
  const metrics = payload.metrics as Record<string, MetricSummary> | undefined
  if (!metrics) return null
  const modelKey = typeof payload.model_key === 'string' ? payload.model_key : null

  return (
    <div>
      {modelKey && <p className="evidence-subject">{modelKey}</p>}
      <table className="evidence-table">
        <thead>
          <tr>
            <th>Metric</th>
            <th>Mean</th>
            <th>± stdev</th>
            <th>Folds</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(metrics).map(([key, summary]) => (
            <tr key={key} className={key === payload.primary_metric ? 'metric-primary' : undefined}>
              <td>{metricLabel(key)}</td>
              <td>{fmt(summary.mean)}</td>
              <td>{fmt(summary.stdev)}</td>
              <td>{summary.n_folds}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function ModelComparisonTable({ payload }: { payload: Record<string, unknown> }) {
  const { metricLabel } = useModelRegistry()
  const candidate = payload.candidate as (MetricSummary & { model_key?: string }) | undefined
  const baseline = payload.baseline as (MetricSummary & { model_key?: string }) | undefined
  if (!candidate || !baseline) return null
  const metric = typeof payload.metric === 'string' ? payload.metric : ''
  const better = payload.candidate_scored_better === true

  return (
    <div>
      <p className="evidence-subject">
        {candidate.model_key} vs. {baseline.model_key} on {metricLabel(metric)} —{' '}
        <span className={better ? 'delta-positive' : 'delta-negative'}>
          {better ? 'beat the baseline' : 'did not beat the baseline'}
        </span>
      </p>
      <table className="evidence-table">
        <thead>
          <tr>
            <th></th>
            <th>Candidate</th>
            <th>Baseline</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Mean</td>
            <td>{fmt(candidate.mean)}</td>
            <td>{fmt(baseline.mean)}</td>
          </tr>
          <tr>
            <td>± stdev</td>
            <td>{fmt(candidate.stdev)}</td>
            <td>{fmt(baseline.stdev)}</td>
          </tr>
        </tbody>
      </table>
      {typeof payload.signed_delta === 'number' && (
        <p className="hint">
          Signed delta: {fmt(payload.signed_delta)}
          {typeof payload.signed_delta_stdev === 'number' && ` (± ${fmt(payload.signed_delta_stdev)})`}
          {' — '}
          {payload.paired ? 'paired per fold' : 'not paired (different validation splits)'}
        </p>
      )}
    </div>
  )
}

function FallbackFacts({ payload }: { payload: Record<string, unknown> }) {
  return (
    <dl className="plan-facts">
      {Object.entries(payload).map(([key, value]) => (
        <Fragment key={key}>
          <dt>{key}</dt>
          <dd>
            {Array.isArray(value)
              ? value.join(', ') || '(none)'
              : typeof value === 'object' && value !== null
                ? JSON.stringify(value)
                : String(value)}
          </dd>
        </Fragment>
      ))}
    </dl>
  )
}

export function EvidenceCard({ row }: { row: EvidenceRow }) {
  return (
    <div className="card">
      <div className="plan-card-header">
        <strong>{row.kind.replaceAll('_', ' ')}</strong>
        <span className="hint">
          {row.tool} v{row.tool_version}
        </span>
      </div>
      {row.kind === 'MODEL_PERFORMANCE' ? (
        <ModelPerformanceTable payload={row.payload} />
      ) : row.kind === 'MODEL_COMPARISON' ? (
        <ModelComparisonTable payload={row.payload} />
      ) : (
        <FallbackFacts payload={row.payload} />
      )}
    </div>
  )
}
