import { useModelRegistry, validationStrategyLabel } from '../hooks/useModelRegistry'
import type { PlanVersion } from '../api/types'

interface ParsedSpec {
  modelKey: string
  featureColumns: string[]
  validationStrategy: string
  nSplits: number
  metrics: string[]
  primaryMetric: string
  isBaseline: boolean
}

function parseSpec(spec: Record<string, unknown>): ParsedSpec | null {
  const model = spec.model as { model_key?: unknown } | undefined
  const validation = spec.validation as { strategy?: unknown; n_splits?: unknown } | undefined
  if (
    typeof model?.model_key !== 'string' ||
    typeof validation?.strategy !== 'string' ||
    !Array.isArray(spec.metrics) ||
    typeof spec.primary_metric !== 'string' ||
    !Array.isArray(spec.feature_columns)
  ) {
    return null
  }
  return {
    modelKey: model.model_key,
    featureColumns: spec.feature_columns as string[],
    validationStrategy: validation.strategy,
    nSplits: typeof validation.n_splits === 'number' ? validation.n_splits : 5,
    metrics: spec.metrics as string[],
    primaryMetric: spec.primary_metric,
    isBaseline: spec.is_baseline === true,
  }
}

export function PlanCard({ plan }: { plan: PlanVersion }) {
  const { modelLabel, metricLabel } = useModelRegistry()
  const parsed = parseSpec(plan.spec)

  return (
    <div className="plan-card">
      <div className="plan-card-header">
        <span className="tag">v{plan.version}</span>
        <strong>{parsed ? modelLabel(parsed.modelKey) : 'Unrecognized plan shape'}</strong>
        {parsed?.isBaseline && <span className="tag tag-baseline">Baseline</span>}
        {plan.created_by === 'user' && <span className="tag">Requested by you</span>}
        <span className={`status status-${plan.status.toLowerCase()}`}>{plan.status}</span>
      </div>

      {parsed ? (
        <dl className="plan-facts">
          <dt>Validation</dt>
          <dd>
            {validationStrategyLabel(parsed.validationStrategy)} ({parsed.nSplits} folds)
          </dd>

          <dt>Features</dt>
          <dd>{parsed.featureColumns.join(', ')}</dd>

          <dt>Metrics</dt>
          <dd>
            {parsed.metrics.map((m) => (
              <span key={m} className={m === parsed.primaryMetric ? 'metric-primary' : undefined}>
                {metricLabel(m)}
                {m === parsed.primaryMetric ? ' (primary)' : ''}
                {m !== parsed.metrics[parsed.metrics.length - 1] ? ', ' : ''}
              </span>
            ))}
          </dd>
        </dl>
      ) : (
        // Fallback for a shape this card doesn't recognize — still readable,
        // never a wall of single-line JSON.
        <pre className="spec">{JSON.stringify(plan.spec, null, 2)}</pre>
      )}

      {plan.rationale && <p className="rationale">{plan.rationale}</p>}
    </div>
  )
}
