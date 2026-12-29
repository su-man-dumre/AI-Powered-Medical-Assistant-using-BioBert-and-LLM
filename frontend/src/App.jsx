import { useEffect, useState } from 'react'
import './App.css'
import './components/Layout.css'
import { apiFetch, LOGOUT_EVENT, readToken, saveToken } from './api'
import Navbar from './components/Navbar'
import Footer from './components/Footer'
import AuthPage from './pages/AuthPage'
import HomePage from './pages/HomePage'

// Decides what to show: the login page, or the app after login.
const App = () => {
  const [user, setUser] = useState(null)
  const [checking, setChecking] = useState(() => Boolean(readToken()))
  const [form, setForm] = useState('login') // 'login' or 'register'

  // Restore the login after a page reload.
  useEffect(() => {
    if (!readToken()) return

    apiFetch('auth/me/')
      .then(async (response) => {
        if (response.ok) setUser((await response.json()).user)
      })
      .catch(() => {})
      .finally(() => setChecking(false))
  }, [])

  useEffect(() => {
    const showLogin = () => {
      setUser(null)
      setForm('login')
    }

    window.addEventListener(LOGOUT_EVENT, showLogin)
    return () => window.removeEventListener(LOGOUT_EVENT, showLogin)
  }, [])

  const login = (token, loggedInUser) => {
    saveToken(token)
    setUser(loggedInUser)
    window.scrollTo(0, 0)
  }

  const logout = async () => {
    try {
      await apiFetch('auth/logout/', { method: 'POST' })
    } catch {
      // Still log out in this browser.
    }

    saveToken('')
    setUser(null)
    setForm('login')
  }

  if (checking) {
    return <p className="app-loading" role="status">Loading...</p>
  }

  return (
    <div className="app">
      <Navbar user={user} form={form} onSelectForm={setForm} onLogout={logout} />

      {user ? (
        <HomePage />
      ) : (
        <AuthPage form={form} onSelectForm={setForm} onLogin={login} />
      )}

      <Footer />
    </div>
  )
}

export default App