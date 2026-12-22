import { Route, Routes } from 'react-router-dom'
import Layout from '@/components/Layout'
import ArtistiPage from '@/pages/ArtistiPage'
import CosaContaPage from '@/pages/CosaContaPage'
import HomePage from '@/pages/HomePage'
import StoricoPage from '@/pages/StoricoPage'
import TeamBuilderPage from '@/pages/TeamBuilderPage'

function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/artisti" element={<ArtistiPage />} />
        <Route path="/storico/:artistaId" element={<StoricoPage />} />
        <Route path="/team-builder" element={<TeamBuilderPage />} />
        <Route path="/cosa-conta" element={<CosaContaPage />} />
        <Route path="*" element={<p className="pagina py-24 text-center">Questa pagina non esiste. Usa il menu in alto.</p>} />
      </Routes>
    </Layout>
  )
}

export default App
