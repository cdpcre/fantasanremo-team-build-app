import { lazy, Suspense } from 'react'
import { Routes, Route } from 'react-router-dom'
import Layout from '@/components/Layout'
import HomePage from '@/pages/HomePage'
import ArtistiPage from '@/pages/ArtistiPage'
import TeamBuilderPage from '@/pages/TeamBuilderPage'

// Caricata a parte: porta con sé la libreria dei grafici
const StoricoPage = lazy(() => import('@/pages/StoricoPage'))

function App() {
  return (
    <Layout>
      <Suspense fallback={null}>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/artisti" element={<ArtistiPage />} />
        <Route path="/storico/:artistaId" element={<StoricoPage />} />
        <Route path="/team-builder" element={<TeamBuilderPage />} />
      </Routes>
      </Suspense>
    </Layout>
  )
}

export default App
