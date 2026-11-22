// ADR-008's client-side half: the access token lives only in this
// component's React state (backed by api/client.ts's module variable, which
// is what actually gets attached to requests) — never localStorage. On boot
// there is no token yet, so `bootstrap` spends the httpOnly refresh cookie
// (if the browser has one) to get a fresh access token silently, the same
// way returning to a tab after the access token's ~15 min lifetime would.
import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import * as api from '../api/endpoints'
import { registerAuthFailureHandler, setAccessToken, tryRefresh } from '../api/client'
import type { User } from '../api/types'

interface AuthState {
  user: User | null
  status: 'loading' | 'authenticated' | 'anonymous'
  login: (email: string, password: string) => Promise<void>
  register: (email: string, password: string) => Promise<void>
  logout: () => Promise<void>
}

const AuthContext = createContext<AuthState | null>(null)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null)
  const [status, setStatus] = useState<AuthState['status']>('loading')

  useEffect(() => {
    registerAuthFailureHandler(() => {
      setUser(null)
      setStatus('anonymous')
    })

    let cancelled = false
    ;(async () => {
      const refreshed = await tryRefresh()
      if (!refreshed) {
        if (!cancelled) setStatus('anonymous')
        return
      }
      try {
        const currentUser = await api.me()
        if (!cancelled) {
          setUser(currentUser)
          setStatus('authenticated')
        }
      } catch {
        if (!cancelled) setStatus('anonymous')
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  const login = useCallback(async (email: string, password: string) => {
    const tokens = await api.login(email, password)
    setAccessToken(tokens.access_token)
    const currentUser = await api.me()
    setUser(currentUser)
    setStatus('authenticated')
  }, [])

  const register = useCallback(async (email: string, password: string) => {
    await api.register(email, password)
    await login(email, password)
  }, [login])

  const logout = useCallback(async () => {
    try {
      await api.logout()
    } finally {
      setAccessToken(null)
      setUser(null)
      setStatus('anonymous')
    }
  }, [])

  return (
    <AuthContext.Provider value={{ user, status, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used within AuthProvider')
  return ctx
}
