import type { Artista } from '@/types'
import { getInitials } from '@/utils/getInitials'

const sfondi = ['bg-garofano', 'bg-[#8FB0FF]', 'bg-[#FF9D5C]']

interface Props {
  artista: Pick<Artista, 'id' | 'nome' | 'image_url'>
  /** Riquadri piccoli: iniziali al posto del nome se manca la foto. */
  piccolo?: boolean
  className?: string
}

/** Foto 4:5; se non ne esiste una con licenza libera, un cartellone con il nome. */
export default function Ritratto({ artista, piccolo = false, className = '' }: Props) {
  if (artista.image_url) {
    return (
      <img
        src={artista.image_url}
        alt=""
        width={640}
        height={800}
        loading="lazy"
        className={`aspect-[4/5] w-full bg-linea object-cover ${className}`}
      />
    )
  }
  return (
    <div
      aria-hidden="true"
      className={`grid aspect-[4/5] w-full place-items-center overflow-hidden font-titolo font-black leading-[0.85] text-notte [container-type:inline-size] ${sfondi[artista.id % sfondi.length]} ${className}`}
    >
      {piccolo ? (
        <span className="text-[42cqw]" style={{ fontStretch: '80%' }}>{getInitials(artista.nome)}</span>
      ) : (
        // il nome gira in verticale e riempie il cartellone, lungo o corto che sia
        <span
          className="[writing-mode:vertical-rl]"
          style={{ fontSize: `${Math.min(58, 185 / artista.nome.length)}cqw`, fontStretch: '70%' }}
        >
          {artista.nome}
        </span>
      )}
    </div>
  )
}
