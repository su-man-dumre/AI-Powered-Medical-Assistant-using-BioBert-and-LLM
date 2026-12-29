import Hero from '../components/Hero'
import MedicalDisclaimer from '../components/MedicalDisclaimer'
import SymptomChecker from '../components/SymptomChecker'

// The app, shown only after login.
function HomePage() {
  return (
    <main id="home">
      <Hero />
      <SymptomChecker />
      <MedicalDisclaimer />
    </main>
  )
}

export default HomePage