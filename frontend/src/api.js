// Everything that talks to the Django backend is in this file.

const BASE_URL = 'http://127.0.0.1:8000/api/'
const TOKEN_KEY = 'medexplain_token'

export const LOGOUT_EVENT = 'medexplain:logout'

export const readToken = () => {
  try {
    return localStorage.getItem(TOKEN_KEY) || ''
  } catch {
    return ''
  }
}

export const saveToken = (token) => {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token)
    else localStorage.removeItem(TOKEN_KEY)
  } catch {
    // Storage is blocked: the login cannot be remembered.
  }
}

// fetch() that sends the login token. If the token is no longer
// accepted, the app is told to go back to the login page.
export const apiFetch = async (path, { body, method = 'GET' } = {}) => {
  const token = readToken()
  const headers = {}

  if (body) headers['Content-Type'] = 'application/json'
  if (token) headers.Authorization = `Token ${token}`

  const response = await fetch(`${BASE_URL}${path}`, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  })

  if (response.status === 401 && token) {
    saveToken('')
    window.dispatchEvent(new Event(LOGOUT_EVENT))
  }

  return response
}