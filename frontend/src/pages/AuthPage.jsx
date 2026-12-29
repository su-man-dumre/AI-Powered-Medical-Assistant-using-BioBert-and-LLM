import { useState } from 'react'
import { apiFetch } from '../api'
import EmergencyNotice from '../components/EmergencyNotice'
import './AuthPage.css'

const EMPTY = { name: '', email: '', password: '' }

function AuthPage({ form, onSelectForm, onLogin }) {
  const [values, setValues] = useState(EMPTY)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [lastForm, setLastForm] = useState(form)
  const isRegister = form === 'register'

  // Clear the old error when switching between Log in and Sign up.
  if (form !== lastForm) {
    setLastForm(form)
    setError('')
  }

  const change = (event) => {
    setValues({ ...values, [event.target.name]: event.target.value })
  }

  const submit = async (event) => {
    event.preventDefault()
    if (busy) return

    setBusy(true)
    setError('')

    try {
      const response = await apiFetch(`auth/${form}/`, {
        method: 'POST',
        body: values,
      })
      const data = await response.json()

      if (data.success) onLogin(data.token, data.user)
      else setError(data.error || data.detail || 'Something went wrong.')
    } catch {
      setError('Unable to reach the server. Make sure Django is running.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="auth-page">
      <form className="auth-card" onSubmit={submit}>
        <h1>{isRegister ? 'Create your account' : 'Log in'}</h1>
        <p>
          {isRegister
            ? 'Sign up to use MedExplainAI.'
            : 'Log in to analyze symptoms and ask health questions.'}
        </p>

        {isRegister && (
          <label>
            Name
            <input
              name="name"
              autoComplete="name"
              value={values.name}
              onChange={change}
            />
          </label>
        )}

        <label>
          Email
          <input
            name="email"
            type="email"
            autoComplete="email"
            required
            value={values.email}
            onChange={change}
          />
        </label>

        <label>
          Password
          <input
            name="password"
            type="password"
            autoComplete={isRegister ? 'new-password' : 'current-password'}
            required
            value={values.password}
            onChange={change}
          />
        </label>

        {isRegister && <small>Use at least 8 characters, not only numbers.</small>}

        {error && <p className="auth-error" role="alert">{error}</p>}

        <button type="submit" className="auth-submit" disabled={busy}>
          {busy ? 'Please wait...' : isRegister ? 'Sign up' : 'Log in'}
        </button>

        <button
          type="button"
          className="auth-switch"
          onClick={() => onSelectForm(isRegister ? 'login' : 'register')}
        >
          {isRegister
            ? 'Already have an account? Log in'
            : 'New here? Create an account'}
        </button>
      </form>

      <EmergencyNotice />
    </main>
  )
}

export default AuthPage