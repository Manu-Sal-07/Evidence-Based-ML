// The API client. ADR-008's whole point is that the access token never
// touches storage that survives a page navigation via script (localStorage,
// sessionStorage) — an XSS payload that can run JS can read those. Keeping it
// in a module-level variable means it dies with the tab/reload, and the
// silent refresh on boot (see auth/AuthContext.tsx) is what makes that an
// inconvenience rather than a login prompt on every page load.

let accessToken: string | null = null
// Called once, by AuthContext, so this module can force a logged-out state
// when a refresh genuinely fails (refresh token expired, reuse detected,
// etc.) without importing React state management in here.
let onAuthFailure: (() => void) | null = null

export function setAccessToken(token: string | null): void {
  accessToken = token
}

export function registerAuthFailureHandler(handler: () => void): void {
  onAuthFailure = handler
}

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function parseErrorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json()
    // FastAPI's default error shape puts the message in `detail`; the
    // domain exception mapper (api edge) may nest it further, so fall back
    // to the raw JSON rather than assume a shape and print "undefined".
    if (typeof body?.detail === 'string') return body.detail
    if (typeof body?.message === 'string') return body.message
    return JSON.stringify(body)
  } catch {
    return response.statusText
  }
}

interface RequestOptions {
  method?: string
  body?: unknown
  isRetry?: boolean
}

// One shared in-flight refresh promise so concurrent 401s (e.g. a page that
// fires several requests at once) trigger exactly one refresh call, not one
// per request racing to rotate the same refresh cookie.
let refreshInFlight: Promise<boolean> | null = null

async function tryRefresh(): Promise<boolean> {
  if (refreshInFlight) return refreshInFlight
  refreshInFlight = (async () => {
    try {
      const response = await fetch('/api/v1/auth/refresh', {
        method: 'POST',
        credentials: 'include',
      })
      if (!response.ok) return false
      const data = await response.json()
      setAccessToken(data.access_token)
      return true
    } catch {
      return false
    } finally {
      refreshInFlight = null
    }
  })()
  return refreshInFlight
}

export async function apiFetch<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const headers: Record<string, string> = {}
  if (accessToken) headers.Authorization = `Bearer ${accessToken}`
  let body: BodyInit | undefined
  if (options.body instanceof FormData) {
    body = options.body
  } else if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json'
    body = JSON.stringify(options.body)
  }

  const response = await fetch(path, {
    method: options.method ?? 'GET',
    headers,
    body,
    credentials: 'include',
  })

  if (response.status === 401 && !options.isRetry && path !== '/api/v1/auth/refresh') {
    const refreshed = await tryRefresh()
    if (refreshed) {
      return apiFetch<T>(path, { ...options, isRetry: true })
    }
    setAccessToken(null)
    onAuthFailure?.()
    throw new ApiError(401, 'session expired')
  }

  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorMessage(response))
  }

  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export { tryRefresh }
