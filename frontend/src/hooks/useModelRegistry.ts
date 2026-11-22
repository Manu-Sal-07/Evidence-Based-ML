import { useEffect, useState } from 'react'
import * as api from '../api/endpoints'
import type { ModelRegistry } from '../api/types'

// A deployment constant (`domain/model_registry.py`'s own allow-list), so
// fetching it once per page and never invalidating is correct, not a
// missing cache — the only way this data changes is a code deploy, which a
// full page reload already picks up.
let cached: ModelRegistry | null = null
let inFlight: Promise<ModelRegistry> | null = null

function load(): Promise<ModelRegistry> {
  if (cached) return Promise.resolve(cached)
  if (!inFlight) {
    inFlight = api.getModelRegistry().then((registry) => {
      cached = registry
      return registry
    })
  }
  return inFlight
}

export interface RegistryLookup {
  modelLabel: (key: string) => string
  metricLabel: (key: string) => string
  metricGreaterIsBetter: (key: string) => boolean | null
}

const VALIDATION_STRATEGY_LABELS: Record<string, string> = {
  kfold: 'K-fold cross-validation',
  stratified_kfold: 'Stratified K-fold cross-validation',
  time_series_split: 'Time-series split',
}

export function validationStrategyLabel(strategy: string): string {
  return VALIDATION_STRATEGY_LABELS[strategy] ?? strategy
}

export function useModelRegistry(): RegistryLookup {
  const [registry, setRegistry] = useState<ModelRegistry | null>(cached)

  useEffect(() => {
    if (registry) return
    let cancelled = false
    load().then((r) => {
      if (!cancelled) setRegistry(r)
    })
    return () => {
      cancelled = true
    }
  }, [registry])

  return {
    modelLabel: (key: string) =>
      registry?.models.find((m) => m.key === key)?.display_name ?? key,
    metricLabel: (key: string) =>
      registry?.metrics.find((m) => m.key === key)?.display_name ?? key,
    metricGreaterIsBetter: (key: string) =>
      registry?.metrics.find((m) => m.key === key)?.greater_is_better ?? null,
  }
}
