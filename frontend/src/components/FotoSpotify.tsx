import { useState } from 'react'

/** Riquadro ufficiale di Spotify con foto e brani: si carica solo su clic, perché Spotify usa cookie. */
export default function FotoSpotify({ id, nome }: { id: string; nome: string }) {
  const [aperto, setAperto] = useState(false)
  if (aperto) {
    return (
      <iframe
        title={`${nome} su Spotify`}
        src={`https://open.spotify.com/embed/artist/${id}`}
        className="h-[352px] w-full rounded-xl"
        allow="encrypted-media; fullscreen"
      />
    )
  }
  return (
    <div>
      <button type="button" className="bottone" onClick={() => setAperto(true)}>Mostra foto e brani</button>
      <p className="mt-2 text-sm text-tenue">
        Si apre il riquadro di Spotify, che può usare cookie.{' '}
        <a href={`https://open.spotify.com/artist/${id}`} className="underline">Vai alla pagina Spotify</a>
      </p>
    </div>
  )
}
