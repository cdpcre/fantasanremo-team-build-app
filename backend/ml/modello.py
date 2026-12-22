"""Modello di previsione FantaSanremo, addestrato solo su risultati pubblicati.

Obiettivo: la posizione nella classifica FantaSanremo dell'anno, trasformata in punteggio
normale (cosi' edizioni con regole e punteggi diversi restano confrontabili).

Con ~170 righe e un segnale debole servono poche variabili. Se ne usano tre, note prima del
Festival: il rendimento nelle edizioni precedenti, l'essere un gruppo o duo e lo "slancio", cioe'
quanto crescono le visite alla voce Wikipedia tra agosto e ottobre. Genere musicale, eta', sesso,
talent e popolarita' assoluta sono stati provati e scartati: vedi docs/ANALISI_TRATTI.md

Uso: uv run python -m backend.ml.modello   (scrive data/previsioni_<anno>.json)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[2] / "data"
VARIABILI = ("storico", "gruppo", "slancio")
ALPHA = 20.0
RESTRINGIMENTO = 1.5  # quante edizioni "medie" pesano quanto lo storico di un artista
SOGLIA_LIVELLO = 0.15
VISITE_BASE = 300  # smorza le variazioni delle voci con pochissime visite
VISITE_MINIME = 50  # sotto questa soglia, tra gennaio e luglio, la voce di fatto non c'era ancora

Riga = dict[str, Any]
Storico = dict[str, list[float]]
Popolarita = dict[str, Any]


def leggi(nome: str) -> dict[str, Any]:
    return json.loads((DATA / nome).read_text(encoding="utf-8"))


def _visite(popolarita: Popolarita, membri: list[str], anno: int, mesi: range) -> float:
    """Visite mensili tipiche (mediana) del membro piu' cercato, nell'anno prima del Festival."""
    chiavi = [f"{anno - 1}-{m:02d}" for m in mesi]
    voci = [popolarita.get(m, {}).get("visite", {}) for m in membri]
    return max(float(np.median([v.get(c, 0) for c in chiavi])) for v in voci)


def slancio(popolarita: Popolarita, membri: list[str], anno: int) -> float:
    """Agosto-ottobre rispetto a gennaio-ottobre, in scala log10. 0 = stabile o senza dati.

    Guarda il membro piu' cercato. Se la sua voce e' nata durante l'anno la crescita non si puo'
    misurare: passare da "nessuna pagina" a "una pagina" non e' interesse che sale.
    """
    piu_cercato = [max(membri, key=lambda m: _visite(popolarita, [m], anno, range(1, 11)))]
    if _visite(popolarita, piu_cercato, anno, range(1, 8)) < VISITE_MINIME:
        return 0.0
    recenti = _visite(popolarita, piu_cercato, anno, range(8, 11))
    tipiche = _visite(popolarita, piu_cercato, anno, range(1, 11))
    return float(np.log10(recenti + VISITE_BASE) - np.log10(tipiche + VISITE_BASE))


def _variabili(
    artista: Riga, anno: int, storico: Storico, anagrafica: dict[str, Any], popolarita: Popolarita
) -> Riga:
    membri = artista.get("membri") or [artista["nome"]]
    passati = [z for m in membri + artista.get("storico_da", []) for z in storico.get(m, [])]
    gruppo = len(membri) > 1 or anagrafica.get(membri[0], {}).get("tipo") == "gruppo"
    return {
        "storico": sum(passati) / (len(passati) + RESTRINGIMENTO) if passati else 0.0,
        "gruppo": float(gruppo),
        "slancio": slancio(popolarita, membri, anno),
    }


def costruisci_righe(
    edizioni: dict[str, Any], anagrafica: dict[str, Any], popolarita: Popolarita
) -> tuple[list[Riga], Storico]:
    """Una riga per artista-edizione; ogni riga vede solo le edizioni precedenti."""
    righe: list[Riga] = []
    storico: Storico = {}
    for anno in sorted(edizioni):
        artisti = edizioni[anno]["artisti"]
        ranghi = rankdata([a["posizione_fanta"] for a in artisti])
        target = norm.ppf(1 - (ranghi - 0.5) / len(artisti))
        prezzi = [a["quotazione"] for a in artisti]
        completi = all(p is not None for p in prezzi)
        for artista, z in zip(artisti, target, strict=True):
            riga = _variabili(artista, int(anno), storico, anagrafica, popolarita)
            riga.update(anno=int(anno), nome=artista["nome"], target=float(z))
            riga["quotazione"] = float(artista["quotazione"]) if completi else None
            righe.append(riga)
        for artista, z in zip(artisti, target, strict=True):
            for membro in artista["membri"]:
                storico.setdefault(membro, []).append(float(z))
    return righe, storico


def _matrice(righe: list[Riga]) -> np.ndarray:
    return np.array([[r[v] for v in VARIABILI] for r in righe], dtype=float)


def regressione() -> Pipeline:
    return make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))


def addestra(righe: list[Riga]) -> Pipeline:
    return regressione().fit(_matrice(righe), [r["target"] for r in righe])


def anni_validazione(righe: list[Riga]) -> list[int]:
    """Tutte le edizioni tranne la prima, che non ha uno storico alle spalle."""
    return sorted({r["anno"] for r in righe})[1:]


def valida(righe: list[Riga]) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    """Lascia fuori un'edizione alla volta. Restituisce metriche, residui e stime fuori campione."""
    per_anno: dict[str, float] = {}
    stime: dict[str, np.ndarray] = {}
    prezzo: dict[str, float] = {}
    residui: list[float] = []
    for anno in anni_validazione(righe):
        prova = [r for r in righe if r["anno"] == anno]
        modello = addestra([r for r in righe if r["anno"] != anno])
        previsto = modello.predict(_matrice(prova))
        reale = np.array([r["target"] for r in prova])
        per_anno[str(anno)] = float(spearmanr(previsto, reale)[0])
        stime[str(anno)] = previsto
        residui.extend(reale - previsto)
        if all(r["quotazione"] is not None for r in prova):
            prezzo[str(anno)] = float(spearmanr([r["quotazione"] for r in prova], reale)[0])
    metriche = {
        "metodo": "un'edizione esclusa alla volta",
        "metrica": "correlazione di rango (Spearman)",
        "modello": {a: round(v, 3) for a, v in per_anno.items()},
        "modello_media": round(float(np.mean(list(per_anno.values()))), 3),
        "quotazione": {a: round(v, 3) for a, v in prezzo.items()},
        "quotazione_media": round(float(np.mean(list(prezzo.values()))), 3),
        "modello_media_stessi_anni": round(float(np.mean([per_anno[a] for a in prezzo])), 3),
    }
    return metriche, np.array(residui), stime


def _scala_punti(edizioni: dict[str, Any]) -> tuple[float, float]:
    """Media e deviazione dei punti nelle ultime tre edizioni."""
    ultime = [[a["punteggio"] for a in edizioni[a_]["artisti"]] for a_ in sorted(edizioni)[-3:]]
    return float(np.mean([np.mean(p) for p in ultime])), float(np.mean([np.std(p) for p in ultime]))


def _errori_in_punti(edizioni: dict[str, Any], stime: dict[str, np.ndarray]) -> np.ndarray:
    """Punti veri meno punti stimati, con la scala presa dalle altre edizioni.

    La scala dei punti cambia molto da un anno all'altro: la fascia attorno alla stima deve
    contenere anche quell'errore, non solo quello sulla classifica.
    """
    errori: list[float] = []
    for anno, z in stime.items():
        media, scarto = _scala_punti({a: e for a, e in edizioni.items() if a != anno})
        veri = np.array([a["punteggio"] for a in edizioni[anno]["artisti"]], dtype=float)
        errori.extend(veri - (media + scarto * z))
    return np.array(errori)


def _motivi(modello: Pipeline, variabili: list[Riga], scarto: float) -> list[list[Riga]]:
    """Punti che ogni tratto aggiunge o toglie rispetto alla media del cast."""
    x = modello[0].transform(_matrice(variabili))
    contributi = (x - x.mean(axis=0)) * modello[1].coef_ * scarto
    return [
        [{"tratto": v, "punti": round(float(c), 1)} for v, c in zip(VARIABILI, riga, strict=True)]
        for riga in contributi
    ]


def prevedi(roster: dict[str, Any]) -> dict[str, Any]:
    edizioni = leggi("edizioni.json")["edizioni"]
    anagrafica = leggi("anagrafica.json")
    popolarita = leggi("popolarita.json")
    righe, storico = costruisci_righe(edizioni, anagrafica, popolarita)
    metriche, residui, stime = valida(righe)
    modello = addestra(righe)
    artisti = roster["artisti"]
    variabili = [
        _variabili(a, roster["edizione"], storico, anagrafica, popolarita) for a in artisti
    ]
    attesi = modello.predict(_matrice(variabili))
    media, scarto = _scala_punti(edizioni)
    motivi = _motivi(modello, variabili, scarto)
    # voto da pagella: 6.5 al valore medio del cast, un punto e mezzo per ogni deviazione
    voti = np.clip(6.5 + 1.5 * (attesi - attesi.mean()) / attesi.std(), 3, 10)
    basso, alto = np.quantile(_errori_in_punti(edizioni, stime), [0.1, 0.9])
    # soglia per entrare nei primi 10, date le posizioni normalizzate di questa edizione
    soglia = norm.ppf(1 - 10 / len(artisti))
    previsioni = []
    for artista, z, voto, perche, v in zip(artisti, attesi, voti, motivi, variabili, strict=True):
        livello = "HIGH" if z > SOGLIA_LIVELLO else "LOW" if z < -SOGLIA_LIVELLO else "MEDIUM"
        previsioni.append(
            {
                "id": artista["id"],
                "nome": artista["nome"],
                "punteggio_predetto": round(media + scarto * z, 1),
                "interval_lower": round(max(0.0, media + scarto * z + basso), 1),
                "interval_upper": round(media + scarto * z + alto, 1),
                "prob_top10": round(float(np.mean(z + residui > soglia)), 2),
                "livello_performer": livello,
                "voto": round(float(voto), 1),
                "motivi": perche,
                "senza_dati": v["storico"] == 0 and v["slancio"] == 0,
            }
        )
    return {
        "edizione": roster["edizione"],
        "righe_training": len(righe),
        "edizioni_training": [int(a) for a in sorted(edizioni)],
        "variabili": list(VARIABILI),
        "coefficienti": dict(zip(VARIABILI, np.round(modello[1].coef_, 3).tolist(), strict=True)),
        "validazione": metriche,
        "previsioni": previsioni,
    }


def main() -> None:
    percorso = max(DATA.glob("roster_*.json"))
    risultato = prevedi(json.loads(percorso.read_text(encoding="utf-8")))
    uscita = DATA / f"previsioni_{risultato['edizione']}.json"
    uscita.write_text(json.dumps(risultato, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(risultato["validazione"], ensure_ascii=False, indent=1))
    print(risultato["coefficienti"])
    for p in sorted(risultato["previsioni"], key=lambda p: -p["punteggio_predetto"]):
        fascia = f"{p['interval_lower']:.0f}-{p['interval_upper']:.0f}"
        print(
            f"{p['nome']:18} {p['voto']:4} {p['punteggio_predetto']:6.1f}  {fascia:9} "
            f"top10 {p['prob_top10']:.0%}  {[m['punti'] for m in p['motivi']]}"
        )


if __name__ == "__main__":
    main()
