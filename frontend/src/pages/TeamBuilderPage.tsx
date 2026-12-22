import { useEffect, useState, useMemo } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useLocation, useNavigate } from 'react-router-dom'
import { getArtisti, getEdizione, validateTeam } from '@/api'
import type { ArtistaWithPredizione, Edizione, TeamValidateResponse } from '@/types'
import { Card, Button, Badge, ProgressBar, PerformanceLevelBadge, EmptyState, AnimatedCounter } from '@/components/ui'
import { Users, Star, Crown, Trash2, Trophy, TrendingUp, Zap, Shield, Plus, Minus, Sparkles } from 'lucide-react'
import Avatar from '@/components/ui/Avatar'
import { getInitials } from '@/utils/getInitials'
import { budgetTotale, puntiSquadra, suggerisciSquadra } from '@/utils/squadra'

interface SelectedArtista extends ArtistaWithPredizione {
  role: 'titolare' | 'riserva'
}

type Squadra = Map<number, SelectedArtista>

/** Aggiunge un artista al primo posto libero: titolari, poi riserve. A squadra piena non cambia nulla. */
function conArtista(squadra: Squadra, artista: ArtistaWithPredizione, regole: Edizione['squadra']): Squadra {
  const inRuolo = (role: SelectedArtista['role']) =>
    Array.from(squadra.values()).filter(a => a.role === role).length
  const role =
    inRuolo('titolare') < regole.titolari ? 'titolare' : inRuolo('riserva') < regole.riserve ? 'riserva' : null
  return role && !squadra.has(artista.id) ? new Map(squadra).set(artista.id, { ...artista, role }) : squadra
}

interface SquadraSalvata {
  ruoli: Array<[number, SelectedArtista['role']]>
  capitano: number | null
}

const chiaveSquadra = (anno: number) => `squadra-${anno}`

function leggiSalvata(anno: number): SquadraSalvata {
  try {
    const testo = localStorage.getItem(chiaveSquadra(anno))
    if (testo) return JSON.parse(testo) as SquadraSalvata
  } catch (error) {
    console.error('Squadra salvata illeggibile:', error)
  }
  return { ruoli: [], capitano: null }
}

export default function TeamBuilderPage() {
  const location = useLocation()
  const navigate = useNavigate()
  const [artisti, setArtisti] = useState<ArtistaWithPredizione[]>([])
  const [edizione, setEdizione] = useState<Edizione | null>(null)
  const [selected, setSelected] = useState<Squadra>(new Map())
  const [capitanoId, setCapitanoId] = useState<number | null>(null)
  const [validation, setValidation] = useState<TeamValidateResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [validating, setValidating] = useState(false)

  useEffect(() => {
    const carica = async () => {
      try {
        const [elenco, corrente] = await Promise.all([getArtisti(), getEdizione()])
        const salvata = leggiSalvata(corrente.anno)
        let squadra: Squadra = new Map()
        for (const [id, role] of salvata.ruoli) {
          const artista = elenco.find(a => a.id === id)
          if (artista) squadra.set(id, { ...artista, role })
        }
        // arrivo dal pulsante "Aggiungi" della lista artisti
        const daAggiungere = elenco.find(a => a.id === location.state?.aggiungi)
        if (daAggiungere) {
          squadra = conArtista(squadra, daAggiungere, corrente.squadra)
          navigate(location.pathname, { replace: true })
        }
        setArtisti(elenco)
        setSelected(squadra)
        setCapitanoId(squadra.get(salvata.capitano ?? -1)?.role === 'titolare' ? salvata.capitano : null)
        setEdizione(corrente)
      } catch (err) {
        console.error('Error loading artisti:', err)
        setError('Impossibile caricare gli artisti. Riprova tra poco.')
      }
    }
    carica()
    // solo al primo caricamento: navigate() qui sopra cambia location
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (!edizione) return
    const squadra: SquadraSalvata = {
      ruoli: Array.from(selected.values()).map(a => [a.id, a.role]),
      capitano: capitanoId
    }
    localStorage.setItem(chiaveSquadra(edizione.anno), JSON.stringify(squadra))
  }, [edizione, selected, capitanoId])

  const regole = edizione?.squadra ?? { titolari: 5, riserve: 2, cambi_giornalieri: false, moltiplicatore_capitano: 2 }
  const dimensione = regole.titolari + regole.riserve
  const budget = edizione?.budget ?? null
  const loading = !edizione && !error

  const addArtista = (artista: ArtistaWithPredizione) => {
    setSelected(conArtista(selected, artista, regole))
    setValidation(null)
  }

  const removeArtista = (artistaId: number) => {
    const newSelected = new Map(selected)
    newSelected.delete(artistaId)
    if (capitanoId === artistaId) {
      setCapitanoId(null)
    }
    setSelected(newSelected)
    setValidation(null)
  }

  const suggerisci = () => {
    const squadra = suggerisciSquadra(artisti, regole, budget)
    if (!squadra) {
      setError('Nessuna squadra completa rientra nel budget.')
      return
    }
    setSelected(new Map(squadra.map((a, i) => [a.id, { ...a, role: i < regole.titolari ? 'titolare' : 'riserva' }])))
    setCapitanoId(squadra[0].id)
    setValidation(null)
  }

  const setCapitano = (artistaId: number) => {
    if (selected.get(artistaId)?.role === 'titolare') {
      setCapitanoId(artistaId)
      setValidation(null)
    }
  }

  const handleValidate = async () => {
    if (!capitanoId) return
    setValidating(true)
    setError(null)
    try {
      setValidation(await validateTeam({
        titolari_ids: titolari.map(a => a.id),
        riserve_ids: riserve.map(a => a.id),
        capitano_id: capitanoId
      }))
    } catch (err) {
      console.error('Error validating team:', err)
      setError('Impossibile calcolare il punteggio. Riprova tra poco.')
    } finally {
      setValidating(false)
    }
  }

  const clearTeam = () => {
    setSelected(new Map())
    setCapitanoId(null)
    setValidation(null)
  }

  const selectedList = Array.from(selected.values())
  const titolari = selectedList.filter(a => a.role === 'titolare')
  const riserve = selectedList.filter(a => a.role === 'riserva')
  // null finché mancano le quotazioni: in quel caso il budget non si può controllare
  const budgetUsed = budgetTotale(selectedList)
  const budgetNoto = budget !== null && !!edizione?.quotazioni_pubblicate
  const budgetRemaining = budgetNoto && budgetUsed !== null ? budget - budgetUsed : null

  const teamStats = useMemo(() => ({
    totale: puntiSquadra(titolari, capitanoId, regole.moltiplicatore_capitano),
    highPerformers: selectedList.filter(a => a.predizione?.livello_performer === 'HIGH').length,
    debuttanti: selectedList.filter(a => a.debuttante).length,
    captainBonus:
      (regole.moltiplicatore_capitano - 1) * (selected.get(capitanoId ?? -1)?.predizione?.punteggio_predetto ?? 0)
  }), [titolari, selectedList, capitanoId, selected, regole.moltiplicatore_capitano])

  const availableArtisti = artisti.filter(a => !selected.has(a.id))
  const canAdd = (artista: ArtistaWithPredizione) =>
    selectedList.length < dimensione &&
    (budgetRemaining === null || (artista.quotazione ?? 0) <= budgetRemaining)

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="space-y-6 overflow-x-hidden"
      data-testid="team-builder-page"
    >
      {/* Header */}
      <motion.div
        initial={{ y: -20, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        className="flex flex-col sm:flex-row sm:items-center justify-between gap-4"
      >
        <div>
          <h2 className="text-3xl font-bold text-amber-400 flex items-center gap-2">
            <Users className="w-8 h-8" />
            Team Builder
          </h2>
          <p className="text-gray-400 mt-1">Crea la tua squadra vincente</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button variant="primary" onClick={suggerisci} disabled={!edizione} data-testid="suggest-button">
            <Sparkles className="w-4 h-4" />
            Suggerisci squadra
          </Button>
          {selectedList.length > 0 && (
            <Button
              variant="secondary"
              onClick={clearTeam}
              data-testid="clear-team-button"
            >
              <Trash2 className="w-4 h-4" />
              Cancella squadra
            </Button>
          )}
        </div>
      </motion.div>

      {error && (
        <div role="alert" className="p-4 rounded-lg border border-red-500 bg-red-500/10 text-red-600 dark:text-red-400">
          {error}
        </div>
      )}

      {/* Budget Indicator */}
      <motion.div
        initial={{ y: -10, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ delay: 0.1 }}
      >
        <Card className="p-5" data-testid="budget-indicator">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <Trophy className="w-5 h-5 text-amber-400" />
              <span className="font-semibold text-gray-200">Budget</span>
            </div>
            <span className={`font-mono font-bold text-lg ${(budgetRemaining ?? 0) < 0 ? 'text-red-400' : 'text-amber-400'}`} data-testid="budget-used">
              {budgetNoto ? `${budgetUsed} / ${budget} Baudi` : 'n.d.'}
            </span>
          </div>
          {budgetNoto && budgetRemaining !== null ? (
            <>
              <ProgressBar
                value={budgetUsed ?? 0}
                max={budget}
                size="lg"
                showLabel={false}
                animated={true}
              />
              <div className="flex items-center justify-between mt-3 text-sm">
                <span className="text-gray-400">Rimanenti:</span>
                <span className={`font-bold ${budgetRemaining < 0 ? 'text-red-400' : budgetRemaining < 20 ? 'text-yellow-400' : 'text-amber-400'}`} data-testid="budget-remaining">
                  {budgetRemaining} Baudi
                </span>
              </div>
            </>
          ) : edizione && (
            <p className="text-sm text-gray-600 dark:text-gray-400">
              Budget e quotazioni {edizione.anno} non sono ancora stati pubblicati: per ora la squadra, anche
              quella suggerita, non tiene conto dei prezzi.
            </p>
          )}
        </Card>
      </motion.div>

      {/* Team Stats */}
      {selectedList.length > 0 && (
        <motion.div
          initial={{ y: -10, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ delay: 0.15 }}
          className="grid grid-cols-2 lg:grid-cols-4 gap-3"
        >
          <TeamStatCard
            icon={<TrendingUp className="w-4 h-4" />}
            label="Punti stimati (titolari)"
            value={teamStats.totale.toFixed(0)}
            color="gold"
          />
          <TeamStatCard
            icon={<Zap className="w-4 h-4" />}
            label="Livello alto"
            value={teamStats.highPerformers}
            color="purple"
          />
          <TeamStatCard
            icon={<Shield className="w-4 h-4" />}
            label="Debuttanti"
            value={teamStats.debuttanti}
            color="cyan"
          />
          <TeamStatCard
            icon={<Star className="w-4 h-4" />}
            label="Bonus capitano"
            value={teamStats.captainBonus > 0 ? '+' + teamStats.captainBonus.toFixed(0) : '-'}
            color="green"
          />
        </motion.div>
      )}

      {/* Selected Team */}
      <AnimatePresence>
        {selectedList.length > 0 && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            className="space-y-4"
            data-testid="selected-team"
          >
            <Card className="p-5">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-xl font-bold text-amber-400 flex items-center gap-2">
                  <Users className="w-5 h-5" />
                  La tua squadra ({selectedList.length}/{dimensione})
                </h3>
                <div className="flex gap-2">
                  <Badge variant={selectedList.length === dimensione ? 'success' : 'warning'} size="sm">
                    {selectedList.length === dimensione ? 'Completa' : 'In costruzione'}
                  </Badge>
                </div>
              </div>

              {/* Titolari */}
              {titolari.length > 0 && (
                <div className="mb-4" data-testid="titolari-section">
                  <h4 className="text-sm text-gray-400 mb-3 flex items-center gap-2">
                    <Shield className="w-4 h-4" />
                    TITOLARI ({titolari.length}/{regole.titolari})
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
                    {titolari.map((artista, index) => (
                      <motion.div
                        key={artista.id}
                        initial={{ opacity: 0, scale: 0.9 }}
                        animate={{ opacity: 1, scale: 1 }}
                        exit={{ opacity: 0, scale: 0.9 }}
                        transition={{ delay: index * 0.05 }}
                      >
                        <SelectedArtistaCard
                          artista={artista}
                          isCapitano={capitanoId === artista.id}
                          isCaptainEligible={true}
                          onSetCapitano={() => setCapitano(artista.id)}
                          onRemove={() => removeArtista(artista.id)}
                          testId={`titolare-${artista.id}`}
                        />
                      </motion.div>
                    ))}
                    {titolari.length < regole.titolari && [...Array(regole.titolari - titolari.length)].map((_, i) => (
                      <EmptySlot key={`empty-t-${i}`} label="Titolare" />
                    ))}
                  </div>
                </div>
              )}

              {/* Riserve */}
              {riserve.length > 0 && (
                <div data-testid="riserve-section">
                  <h4 className="text-sm text-gray-400 mb-3 flex items-center gap-2">
                    <Shield className="w-4 h-4" />
                    RISERVE ({riserve.length}/{regole.riserve})
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {riserve.map((artista, index) => (
                      <motion.div
                        key={artista.id}
                        initial={{ opacity: 0, scale: 0.9 }}
                        animate={{ opacity: 1, scale: 1 }}
                        exit={{ opacity: 0, scale: 0.9 }}
                        transition={{ delay: index * 0.05 }}
                      >
                        <SelectedArtistaCard
                          artista={artista}
                          isCapitano={false}
                          isCaptainEligible={false}
                          onSetCapitano={() => {}}
                          onRemove={() => removeArtista(artista.id)}
                          testId={`riserva-${artista.id}`}
                        />
                      </motion.div>
                    ))}
                    {riserve.length < regole.riserve && [...Array(regole.riserve - riserve.length)].map((_, i) => (
                      <EmptySlot key={`empty-r-${i}`} label="Riserva" />
                    ))}
                  </div>
                </div>
              )}

              {/* Validate Button */}
              {selectedList.length === dimensione && (
                <motion.div
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="mt-4"
                >
                  {!capitanoId ? (
                    <div className="p-4 bg-yellow-500/10 border border-yellow-500/30 rounded-lg text-yellow-400 text-sm text-center">
                      <Star className="w-4 h-4 inline mr-2" />
                      Seleziona un capitano tra i titolari per simulare il punteggio
                    </div>
                  ) : (
                    <Button
                      variant="primary"
                      onClick={handleValidate}
                      loading={validating}
                      className="w-full"
                      size="lg"
                      data-testid="validate-button"
                    >
                      {validating ? 'Calcolo in corso...' : 'Simula Punteggio'}
                    </Button>
                  )}
                </motion.div>
              )}
            </Card>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Validation Result */}
      <AnimatePresence>
        {validation && (
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
          >
            <Card className={`p-6 border-2 ${validation.valid ? 'border-green-500' : 'border-red-500'}`}>
              <div className="flex items-start gap-4">
                <div className={`p-3 rounded-full ${validation.valid ? 'bg-green-500/20' : 'bg-red-500/20'}`}>
                  {validation.valid ? (
                    <Trophy className="w-6 h-6 text-green-400" />
                  ) : (
                    <Shield className="w-6 h-6 text-red-400" />
                  )}
                </div>
                <div className="flex-1">
                  <h3 className={`font-bold text-xl mb-2 ${validation.valid ? 'text-green-400' : 'text-red-400'}`}>
                    {validation.valid ? 'Squadra Valida!' : 'Squadra Non Valida'}
                  </h3>
                  <p className="text-gray-300 mb-4">{validation.message}</p>
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <span className="text-gray-400 text-sm">Budget:</span>{' '}
                      <span className="text-amber-400 font-mono font-bold">
                        {validation.budget_totale === null ? 'n.d.' : `${validation.budget_totale}/${budget ?? 'n.d.'}`}
                      </span>
                    </div>
                    {validation.punteggio_simulato && (
                      <div>
                        <span className="text-gray-400 text-sm">Punteggio stimato:</span>{' '}
                        <span className="text-amber-400 font-mono font-bold text-xl">
                          <AnimatedCounter value={validation.punteggio_simulato} />
                        </span>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </Card>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Available Artists */}
      <Card className="p-5" data-testid="available-artists">
        <h3 className="text-xl font-bold text-amber-400 mb-4 flex items-center gap-2">
          <Users className="w-5 h-5" />
          Artisti disponibili ({availableArtisti.length})
        </h3>
        {loading ? (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {[...Array(6)].map((_, i) => (
              <div key={i} className="h-40 bg-gray-200 dark:bg-navy-700 animate-pulse rounded-lg" />
            ))}
          </div>
        ) : availableArtisti.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {availableArtisti.map((artista) => (
              <motion.div
                key={artista.id}
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                whileHover={{ scale: 1.01 }}
                whileTap={{ scale: 0.98 }}
              >
                <AvailableArtistaCard
                  artista={artista}
                  canAdd={canAdd(artista)}
                  onAdd={() => addArtista(artista)}
                  testId={`available-artista-${artista.id}`}
                />
              </motion.div>
            ))}
          </div>
        ) : !error && (
          <EmptyState
            icon={<Users className="text-6xl text-gray-600" />}
            title="Tutti gli artisti sono stati selezionati"
            description="Hai aggiunto tutti gli artisti disponibili alla tua squadra"
          />
        )}
      </Card>
    </motion.div>
  )
}

function TeamStatCard({ icon, label, value, color }: { icon: React.ReactNode, label: string, value: string | number, color: 'gold' | 'cyan' | 'green' | 'purple' }) {
  const colorStyles = {
    gold: 'text-amber-400 bg-amber-500/10',
    cyan: 'text-cyan-400 bg-cyan-500/10',
    green: 'text-green-400 bg-green-500/10',
    purple: 'text-purple-400 bg-purple-500/10'
  }

  return (
    <motion.div
      whileHover={{ y: -2 }}
      className={`p-3 rounded-xl border border-gray-300 dark:border-navy-700 ${colorStyles[color]}`}
    >
      <div className="flex items-center gap-2 mb-1">
        {icon}
        <span className="text-xs text-gray-400">{label}</span>
      </div>
      <span className="text-xl font-bold">{value}</span>
    </motion.div>
  )
}

interface SelectedArtistaCardProps {
  artista: SelectedArtista
  isCapitano: boolean
  isCaptainEligible: boolean
  onSetCapitano: () => void
  onRemove: () => void
  testId?: string
}

function SelectedArtistaCard({
  artista,
  isCapitano,
  isCaptainEligible,
  onSetCapitano,
  onRemove,
  testId
}: SelectedArtistaCardProps) {
  return (
    <motion.div
      className={`p-3 rounded-lg border-2 transition-all ${
        isCapitano
          ? 'border-amber-500 bg-amber-500/10 shadow-lg shadow-amber-500/20'
          : 'border-gray-300 dark:border-navy-700 bg-white dark:bg-navy-900 hover:border-gray-400 dark:hover:border-navy-600'
      }`}
      data-testid={testId}
    >
      <div className="flex items-start gap-2 mb-2">
        <Avatar
          initials={getInitials(artista.nome)}
          src={artista.image_url || undefined}
          size="sm"
          className="flex-shrink-0"
          alt={artista.nome}
        />
        <div className="flex-1 min-w-0">
          <div className="text-xs text-gray-400 dark:text-gray-400 text-gray-500 mb-1">{artista.quotazione === null ? 'prezzo n.d.' : `${artista.quotazione} baudi`}</div>
          <div className="font-semibold text-sm truncate text-amber-600 dark:text-amber-400">{artista.nome}</div>
        </div>
        <button
          onClick={(e) => { e.stopPropagation(); onRemove(); }}
          className="p-1 hover:bg-red-500/20 rounded transition-colors"
          aria-label={`Rimuovi ${artista.nome}`}
        >
          <Minus className="w-4 h-4 text-red-400" />
        </button>
      </div>
      <div className="flex items-center gap-2 mb-2">
        <PerformanceLevelBadge level={artista.predizione?.livello_performer || 'MEDIUM'} size="sm" />
        {artista.debuttante && (
          <Badge variant="info" size="sm">DEBUT</Badge>
        )}
      </div>
      {isCaptainEligible && (
        <motion.button
          whileHover={{ scale: 1.05 }}
          whileTap={{ scale: 0.95 }}
          onClick={onSetCapitano}
          className={`w-full text-xs font-bold py-1.5 rounded transition-colors ${
            isCapitano
              ? 'bg-amber-500 text-navy-950'
              : 'bg-gray-200 dark:bg-navy-700 text-gray-700 dark:text-gray-300 hover:bg-gray-300 dark:hover:bg-navy-600'
          }`}
        >
          {isCapitano ? (
            <span className="flex items-center justify-center gap-1">
              <Crown className="w-3 h-3" /> CAPITANO
            </span>
          ) : (
            <span className="flex items-center justify-center gap-1">
              <Star className="w-3 h-3" /> Imposta C
            </span>
          )}
        </motion.button>
      )}
    </motion.div>
  )
}

interface AvailableArtistaCardProps {
  artista: ArtistaWithPredizione
  canAdd: boolean
  onAdd: () => void
  testId?: string
}

function AvailableArtistaCard({
  artista,
  canAdd,
  onAdd,
  testId
}: AvailableArtistaCardProps) {
  return (
    <div
      className={`p-4 rounded-lg border-2 cursor-pointer transition-all ${
        !canAdd
          ? 'border-gray-300 dark:border-navy-700 opacity-50'
          : 'border-gray-300 dark:border-navy-700 bg-white dark:bg-navy-900 hover:border-amber-500 hover:bg-gray-50 dark:hover:bg-navy-800'
      }`}
      onClick={canAdd ? onAdd : undefined}
      data-testid={testId}
    >
      <div className="flex justify-between items-start mb-3 gap-3">
        <Avatar
          initials={getInitials(artista.nome)}
          src={artista.image_url || undefined}
          size="md"
          className="flex-shrink-0"
          alt={artista.nome}
        />
        <div className="flex-1 min-w-0">
          <div className="font-semibold text-amber-600 dark:text-amber-400 truncate">{artista.nome}</div>
          {artista.brano && (
            <p className="text-sm italic text-gray-600 dark:text-gray-300 truncate">«{artista.brano}»</p>
          )}
          {artista.profilo && (
            <p className="text-sm text-gray-500 dark:text-gray-400 truncate">{artista.profilo}</p>
          )}
        </div>
        <div className="text-right flex-shrink-0">
          <div className="text-xl font-bold text-amber-600 dark:text-amber-400">{artista.quotazione ?? '–'}</div>
          <div className="text-xs text-gray-500 dark:text-gray-400">baudi</div>
        </div>
      </div>
      <div className="flex items-center justify-between pt-3 border-t border-gray-200 dark:border-navy-700">
        <div className="flex items-center gap-2">
          <PerformanceLevelBadge level={artista.predizione?.livello_performer || 'MEDIUM'} size="sm" />
          {artista.debuttante && (
            <Badge variant="info" size="sm">DEBUT</Badge>
          )}
        </div>
        {artista.predizione && (
          <div className="text-right">
            <div className="text-xs text-gray-500 dark:text-gray-400">Punti stimati</div>
            <div className="font-mono font-bold text-amber-600 dark:text-amber-400 text-sm">
              {artista.predizione.punteggio_predetto.toFixed(0)}
            </div>
          </div>
        )}
      </div>
      {canAdd && (
        <div className="mt-3 flex items-center justify-center text-amber-400 text-sm font-semibold">
          <Plus className="w-4 h-4 mr-1" /> Aggiungi
        </div>
      )}
    </div>
  )
}

function EmptySlot({ label }: { label: string }) {
  return (
    <motion.div
      whileHover={{ scale: 1.02 }}
      className="p-3 rounded-lg border-2 border-dashed border-gray-300 dark:border-navy-700 bg-gray-100 dark:bg-navy-900/50 flex items-center justify-center min-h-[100px]"
    >
      <div className="text-center text-gray-500">
        <Plus className="w-6 h-6 mx-auto mb-1 opacity-50" />
        <div className="text-xs">{label}</div>
      </div>
    </motion.div>
  )
}
