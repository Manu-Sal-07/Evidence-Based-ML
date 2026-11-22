interface Finding {
  check?: unknown
  code?: unknown
  severity?: unknown
  message?: unknown
  detail?: unknown
}

export function SkepticFindingsList({ findings }: { findings: Record<string, unknown>[] }) {
  if (findings.length === 0) return null

  return (
    <ul className="findings-list">
      {findings.map((raw, i) => {
        const finding = raw as Finding
        const severity = typeof finding.severity === 'string' ? finding.severity : 'info'
        const message =
          typeof finding.message === 'string' ? finding.message : JSON.stringify(finding)
        const check = typeof finding.check === 'string' ? finding.check : null
        const hasDetail = Boolean(
          finding.detail && typeof finding.detail === 'object' && Object.keys(finding.detail as object).length > 0,
        )

        return (
          // eslint-disable-next-line react/no-array-index-key -- findings have no stable id
          <li key={i} className="finding-row">
            <span className={`status status-${severity.toLowerCase()}`}>{severity}</span>
            <div>
              {check && <span className="finding-check">{check}: </span>}
              {message}
              {hasDetail && (
                <details>
                  <summary>Numbers</summary>
                  <pre className="spec">{JSON.stringify(finding.detail, null, 2)}</pre>
                </details>
              )}
            </div>
          </li>
        )
      })}
    </ul>
  )
}
