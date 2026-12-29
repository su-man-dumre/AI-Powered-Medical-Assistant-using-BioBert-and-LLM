import Brand from './Brand'

function Navbar({ user, form, onSelectForm, onLogout }) {
  return (
    <header className="navbar">
      <Brand />

      {user && (
        <nav>
          <a href="#home">Home</a>
          <a href="#checker">Checker</a>
          <a href="#about">About</a>
        </nav>
      )}

      <div className="navbar-account">
        {user ? (
          <>
            <span className="navbar-user">{user.name || user.email}</span>
            <button type="button" className="navbar-button" onClick={onLogout}>
              Log out
            </button>
          </>
        ) : (
          <>
            <button
              type="button"
              className={form === 'login' ? 'navbar-button solid' : 'navbar-button'}
              onClick={() => onSelectForm('login')}
            >
              Log in
            </button>
            <button
              type="button"
              className={form === 'register' ? 'navbar-button solid' : 'navbar-button'}
              onClick={() => onSelectForm('register')}
            >
              Sign up
            </button>
          </>
        )}
      </div>
    </header>
  )
}

export default Navbar