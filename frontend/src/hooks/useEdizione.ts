import { useEffect, useState } from 'react'
import { getEdizione } from '@/api'
import type { Edizione } from '@/types'

/** Dati dell'edizione corrente; null finché non sono caricati. */
export function useEdizione(): { edizione: Edizione | null; errore: boolean } {
  const [edizione, setEdizione] = useState<Edizione | null>(null)
  const [errore, setErrore] = useState(false)

  useEffect(() => {
    let montato = true
    getEdizione()
      .then(dati => montato && setEdizione(dati))
      .catch(error => {
        console.error('Error loading edizione:', error)
        if (montato) setErrore(true)
      })
    return () => {
      montato = false
    }
  }, [])

  return { edizione, errore }
}
