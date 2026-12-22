import { Link } from 'react-router-dom'
import {
  Mic,
  Coins,
  Users,
  Calendar,
  Trophy,
  Sparkles,
  TrendingUp,
  ArrowRight,
  Target,
  Zap,
  Crown
} from 'lucide-react'
import { useEdizione } from '@/hooks/useEdizione'
import { dateFestival } from '@/utils/dateFestival'

export default function HomePage() {
  const { edizione, errore } = useEdizione()
  if (!edizione) {
    return (
      <p className="py-16 text-center text-gray-600 dark:text-gray-400">
        {errore ? "Impossibile caricare i dati dell'edizione" : 'Caricamento...'}
      </p>
    )
  }

  const { anno, budget, numero_artisti: numeroArtisti, squadra, modello, albo } = edizione
  const perSquadra = squadra.titolari + squadra.riserve
  const composizione = `${squadra.titolari} titolari + ${squadra.riserve} riserve`
  const [giorni, meseEAnno] = dateFestival(edizione.festival.inizio, edizione.festival.fine).split(/ (.*)/)
  const record = Math.max(...albo.map(riga => riga.punteggio ?? 0))
  const correlazione = modello.validazione.modello_media.toLocaleString('it-IT', { maximumFractionDigits: 2 })

  return (
    <div className="space-y-16 overflow-x-hidden">
      {/* Hero Section */}
      <section className="relative">
        {/* Background gradient */}
        <div className="absolute inset-0 bg-gradient-to-br from-amber-400/5 via-transparent to-navy-800/50 rounded-3xl -z-10" />
        <div className="absolute inset-0 bg-gradient-to-t from-navy-950 via-transparent to-transparent rounded-3xl -z-10" />

        {/* Animated spotlight */}
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-96 h-96 bg-amber-400/10 blur-3xl rounded-full animate-pulse" />

        <div className="text-center py-16">
          {/* Badge */}
          <div className="inline-flex items-center space-x-2 bg-amber-500/10 border border-amber-500/30 rounded-full px-4 py-2 mb-8 animate-fade-in">
            <Sparkles className="w-4 h-4 text-amber-600 dark:text-amber-400" />
            <span className="text-sm font-medium text-amber-600 dark:text-amber-400">Edizione {anno}</span>
          </div>

          {/* Main heading */}
          <h2 className="text-5xl md:text-6xl lg:text-7xl font-bold text-transparent bg-clip-text bg-gradient-to-r from-amber-600 via-amber-500 to-amber-600 dark:from-amber-400 dark:via-amber-500 dark:to-amber-400 mb-6 animate-slide-up">
            FantaSanremo
            <br />
            Team Builder {anno}!
          </h2>

          <p className="text-xl md:text-2xl text-gray-800 dark:text-gray-200 max-w-3xl mx-auto mb-8 leading-relaxed animate-slide-up animation-delay-200">
            Costruisci la tua squadra ideale con i {numeroArtisti} artisti in gara.
            <br />
            <span className="text-amber-600 dark:text-amber-400">Analizza lo storico</span>, consulta le{' '}
            <span className="text-amber-600 dark:text-amber-400">predizioni ML</span> e vinci il tuo torneo!
          </p>

          {/* CTA Buttons */}
          <div className="flex flex-col sm:flex-row items-center justify-center gap-4 animate-slide-up animation-delay-400">
            <Link
              to="/team-builder"
              className="group relative inline-flex items-center space-x-2 bg-gradient-to-r from-amber-500 to-amber-600 hover:from-amber-400 hover:to-amber-500 text-navy-950 font-bold px-8 py-4 rounded-xl transition-all duration-300 shadow-lg shadow-amber-500/25 hover:shadow-amber-500/40 hover:scale-[1.02]"
            >
              <span>Crea la tua squadra</span>
              <ArrowRight className="w-5 h-5 group-hover:translate-x-1 transition-transform" />
            </Link>
            <Link
              to="/artisti"
              className="inline-flex items-center space-x-2 bg-navy-800 hover:bg-navy-700 text-amber-600 dark:text-amber-400 border border-amber-500/30 dark:border-amber-400/30 font-semibold px-8 py-4 rounded-xl transition-all duration-300 hover:border-amber-500/50 dark:hover:border-amber-400/50"
            >
              <span>Esplora gli artisti</span>
              <Mic className="w-5 h-5" />
            </Link>
          </div>
        </div>
      </section>

      {/* Stats Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
        <StatCard
          title="Artisti in gara"
          value={String(numeroArtisti)}
          subtitle={`Big ${anno}`}
          icon={<Mic className="w-6 h-6" />}
          color="from-blue-500 to-cyan-500"
          delay={0}
        />
        <StatCard
          title="Budget disponibile"
          value={budget ? String(budget) : 'n.d.'}
          subtitle={budget ? 'Baudi' : 'Non ancora pubblicato'}
          icon={<Coins className="w-6 h-6" />}
          color="from-amber-500 to-amber-500"
          delay={100}
        />
        <StatCard
          title="Artisti per squadra"
          value={String(perSquadra)}
          subtitle={composizione}
          icon={<Users className="w-6 h-6" />}
          color="from-purple-500 to-pink-500"
          delay={200}
        />
        <StatCard
          title="Date Festival"
          value={giorni}
          subtitle={meseEAnno}
          icon={<Calendar className="w-6 h-6" />}
          color="from-green-500 to-emerald-500"
          delay={300}
        />
      </section>

      {/* Quick Links */}
      <section>
        <h3 className="text-2xl font-bold text-amber-600 dark:text-amber-400 mb-6 flex items-center space-x-2">
          <Zap className="w-6 h-6" />
          <span>Accesso Rapido</span>
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <LinkCard
            to="/artisti"
            title="Lista Artisti"
            description={`Tutti i ${numeroArtisti} Big con storico e previsioni`}
            icon={<Mic className="w-8 h-8" />}
            delay={0}
          />
          <LinkCard
            to="/team-builder"
            title="Team Builder"
            description="Crea la tua squadra o fattela suggerire e stimane il punteggio"
            icon={<Target className="w-8 h-8" />}
            delay={100}
          />
          <InfoCard
            title={`Regolamento ${anno}`}
            description={`${perSquadra} artisti (${composizione}).${squadra.cambi_giornalieri ? ' Formazione modificabile ogni giorno.' : ''} ${squadra.nota ?? ''}`}
            icon={<Crown className="w-8 h-8" />}
            delay={200}
          />
        </div>
      </section>

      {/* Albo d'Oro */}
      <section className="card overflow-hidden">
        <div className="flex items-center space-x-3 mb-6">
          <div className="p-3 bg-gradient-to-br from-amber-500/20 to-amber-500/20 rounded-xl border border-amber-500/30 dark:border-amber-400/30">
            <Trophy className="w-6 h-6 text-amber-600 dark:text-amber-400" />
          </div>
          <div>
            <h3 className="text-2xl font-bold text-amber-600 dark:text-amber-400">Albo d'Oro</h3>
            <p className="text-sm text-gray-800 dark:text-gray-400">Storico vincitori del FantaSanremo</p>
          </div>
        </div>
        <div className="overflow-x-auto -mx-4 sm:mx-0 px-4 sm:px-0">
          <table className="w-full min-w-[600px]">
            <thead>
              <tr className="border-b border-navy-700">
                <th className="text-left py-4 px-4 text-gray-800 dark:text-gray-300 font-medium">Anno</th>
                <th className="text-left py-4 px-4 text-gray-800 dark:text-gray-300 font-medium">Squadre</th>
                <th className="text-left py-4 px-4 text-gray-800 dark:text-gray-300 font-medium">Vincitore</th>
                <th className="text-right py-4 px-4 text-gray-800 dark:text-gray-300 font-medium">Punteggio</th>
              </tr>
            </thead>
            <tbody>
              {albo.map(riga => (
                <AlboRow key={riga.anno} {...riga} record={riga.punteggio === record} />
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* ML Feature Highlight */}
      <section className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-gray-100 to-gray-200 dark:from-navy-800 dark:to-navy-900 border border-gray-300 dark:border-navy-700">
        <div className="absolute top-0 right-0 w-64 h-64 bg-amber-400/5 blur-3xl rounded-full" />
        <div className="absolute bottom-0 left-0 w-64 h-64 bg-blue-400/5 blur-3xl rounded-full" />

        <div className="relative z-10 p-6 sm:p-8 md:p-12">
          <div className="flex flex-col md:flex-row items-center gap-8">
            <div className="flex-1 space-y-6">
              <div className="inline-flex items-center space-x-2 bg-blue-500/10 border border-blue-500/30 rounded-full px-4 py-2">
                <TrendingUp className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                <span className="text-sm font-medium text-blue-600 dark:text-blue-400">Come funzionano le previsioni</span>
              </div>
              <h3 className="text-3xl md:text-4xl font-bold text-amber-600 dark:text-amber-400">
                Un aiuto, non un oracolo
              </h3>
              <p className="text-gray-800 dark:text-gray-200 text-lg leading-relaxed">
                Il modello usa due informazioni note prima del Festival: i risultati passati al
                FantaSanremo e se in gara c'è un gruppo o un duo. Alla prova su edizioni che non aveva
                visto, la correlazione con la classifica reale è {correlazione} (0 = a caso, 1 =
                perfetta): il segnale è debole e gli intervalli sono larghi.
              </p>
              <Link
                to="/artisti"
                className="inline-flex items-center space-x-2 text-amber-600 dark:text-amber-400 hover:text-amber-700 dark:hover:text-amber-500 font-semibold transition-colors group"
              >
                <span>Scopri di più</span>
                <ArrowRight className="w-5 h-5 group-hover:translate-x-1 transition-transform" />
              </Link>
            </div>
            <div className="flex-shrink-0">
              <div className="relative">
                <div className="absolute inset-0 bg-gradient-to-r from-amber-400/20 to-blue-400/20 blur-2xl rounded-2xl" />
                <div className="relative bg-white/80 dark:bg-navy-800/80 backdrop-blur border border-gray-300 dark:border-navy-700 rounded-2xl p-8">
                  <div className="grid grid-cols-3 gap-4 text-center">
                    <div className="space-y-2">
                      <div className="text-2xl font-bold text-amber-600 dark:text-amber-400">{modello.variabili.length}</div>
                      <div className="text-xs text-gray-600 dark:text-gray-400">Variabili</div>
                    </div>
                    <div className="space-y-2">
                      <div className="text-2xl font-bold text-blue-600 dark:text-blue-400">{modello.righe_training}</div>
                      <div className="text-xs text-gray-600 dark:text-gray-400">Risultati storici</div>
                    </div>
                    <div className="space-y-2">
                      <div className="text-2xl font-bold text-green-600 dark:text-green-400">{correlazione}</div>
                      <div className="text-xs text-gray-600 dark:text-gray-400">Correlazione</div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  )
}

interface StatCardProps {
  title: string
  value: string
  subtitle: string
  icon: React.ReactNode
  color: string
  delay: number
}

function StatCard({ title, value, subtitle, icon, color, delay }: StatCardProps) {
  return (
    <div
      className="card group relative overflow-hidden transition-all duration-300 hover:scale-[1.02] hover:shadow-xl hover:shadow-amber-400/5"
      style={{ animationDelay: `${delay}ms` }}
    >
      {/* Background gradient on hover */}
      <div className={`absolute inset-0 bg-gradient-to-br ${color} opacity-0 group-hover:opacity-10 transition-opacity duration-300`} />

      {/* Icon container */}
      <div className="relative z-10 flex items-center justify-between mb-4">
        <div
          className={`p-3 bg-gradient-to-br ${color} rounded-xl bg-opacity-10 border border-white/10`}
        >
          <div className="text-white">{icon}</div>
        </div>
        <div className="text-3xl font-bold text-transparent bg-clip-text bg-gradient-to-br from-amber-600 to-amber-700 dark:from-amber-400 dark:to-amber-500">
          {value}
        </div>
      </div>

      {/* Content */}
      <div className="relative z-10">
        <div className="text-lg font-semibold text-gray-800 dark:text-gray-300 mb-1">{title}</div>
        <div className="text-sm text-gray-600 dark:text-gray-400">{subtitle}</div>
      </div>

      {/* Decorative element */}
      <div className={`absolute bottom-0 right-0 w-24 h-24 bg-gradient-to-br ${color} opacity-5 blur-2xl rounded-full group-hover:opacity-10 transition-opacity duration-300`} />
    </div>
  )
}

interface LinkCardProps {
  to: string
  title: string
  description: string
  icon: React.ReactNode
  delay: number
}

function LinkCard({ to, title, description, icon, delay }: LinkCardProps) {
  return (
    <Link
      to={to}
      className={`card group relative overflow-hidden transition-all duration-300 hover:scale-[1.02] hover:border-amber-400/50`}
      style={{ animationDelay: `${delay}ms` }}
    >
      {/* Hover gradient */}
      <div className="absolute inset-0 bg-gradient-to-br from-amber-400/0 via-amber-400/5 to-amber-400/0 opacity-0 group-hover:opacity-100 transition-opacity duration-300" />

      <div className="relative z-10">
        <div className="flex items-start justify-between mb-4">
          <div
            className="p-3 bg-gradient-to-br from-amber-500/10 to-amber-500/10 rounded-xl border border-amber-500/20 dark:border-amber-400/20 group-hover:border-amber-500/40 dark:group-hover:border-amber-400/40 transition-colors"
          >
            <div className="text-amber-600 dark:text-amber-400">{icon}</div>
          </div>
          <ArrowRight className="w-5 h-5 text-gray-600 dark:text-gray-400 group-hover:text-amber-400 group-hover:translate-x-1 transition-all" />
        </div>
        <h4 className="text-xl font-bold text-amber-600 dark:text-amber-400 mb-2 group-hover:text-amber-700 dark:group-hover:text-amber-500 transition-colors">
          {title}
        </h4>
        <p className="text-gray-700 dark:text-gray-300 text-sm leading-relaxed">{description}</p>
      </div>

      {/* Shimmer effect */}
      <div className="absolute inset-0 -translate-x-full group-hover:translate-x-full transition-transform duration-1000 ease-in-out bg-gradient-to-r from-transparent via-white/5 to-transparent" />
    </Link>
  )
}

interface InfoCardProps {
  title: string
  description: string
  icon: React.ReactNode
  delay: number
}

function InfoCard({ title, description, icon, delay }: InfoCardProps) {
  return (
    <div
      className="card group relative overflow-hidden transition-all duration-300"
      style={{ animationDelay: `${delay}ms` }}
    >
      <div className="relative z-10">
        <div className="flex items-start justify-between mb-4">
          <div
            className="p-3 bg-gradient-to-br from-purple-500/10 to-pink-500/10 rounded-xl border border-purple-500/20 dark:border-purple-400/20 group-hover:border-purple-500/40 dark:group-hover:border-purple-400/40 transition-colors"
          >
            <div className="text-purple-600 dark:text-purple-400">{icon}</div>
          </div>
        </div>
        <h4 className="text-xl font-bold text-purple-600 dark:text-purple-400 mb-2 group-hover:text-purple-700 dark:group-hover:text-purple-500 transition-colors">
          {title}
        </h4>
        <p className="text-gray-700 dark:text-gray-300 text-sm leading-relaxed">{description}</p>
      </div>
    </div>
  )
}

interface AlboRowProps {
  anno: number
  squadre: number | null
  vincitore: string
  punteggio: number | null
  record: boolean
}

function AlboRow({ anno, squadre, vincitore, punteggio, record }: AlboRowProps) {
  return (
    <tr
      className={`border-b border-gray-200 dark:border-navy-700 transition-all duration-200 hover:bg-gray-50 dark:hover:bg-navy-700/50 ${
        record ? 'bg-amber-50 dark:bg-amber-400/5 hover:bg-amber-100 dark:hover:bg-amber-400/10' : ''
      }`}
    >
      <td className="py-4 px-4 font-bold text-gray-700 dark:text-gray-300">{anno}</td>
      <td className="py-4 px-4">
        <span className="inline-flex items-center space-x-1 text-gray-700 dark:text-gray-300">
          <Users className="w-4 h-4 text-amber-600 dark:text-amber-400" />
          <span>{squadre?.toLocaleString('it-IT') ?? 'n.d.'}</span>
        </span>
      </td>
      <td className="py-4 px-4">
        <div className="flex items-center space-x-2">
          {record && <Crown className="w-4 h-4 text-amber-600 dark:text-amber-400" />}
          <span className={`font-semibold ${record ? 'text-amber-600 dark:text-amber-400' : 'text-gray-700 dark:text-gray-300'}`}>
            {vincitore}
          </span>
        </div>
      </td>
      <td className="py-4 px-4 text-right">
        <div className="inline-flex items-center space-x-2">
          {record && (
            <span className="text-xs bg-green-500/20 text-green-600 dark:text-green-400 px-2 py-1 rounded-full">Record</span>
          )}
          <span className="font-mono font-bold text-lg text-amber-600 dark:text-amber-400">{punteggio ?? 'n.d.'}</span>
        </div>
      </td>
    </tr>
  )
}
