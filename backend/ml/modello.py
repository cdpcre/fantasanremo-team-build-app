"""Modello di previsione FantaSanremo, addestrato solo su risultati pubblicati.

Obiettivo: la posizione nella classifica FantaSanremo dell'anno, trasformata in punteggio
normale (cosi' edizioni con regole e punteggi diversi restano confrontabili).

Con ~170 righe e un segnale debole servono poche variabili. Se ne usano due, note prima del
Festival: il rendimento nelle edizioni precedenti e l'essere un gruppo o duo.

Uso: uv run python -m backend.ml.modello   (scrive data/previsioni_<anno>.json)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import Ridge

DATA = Path(__file__).resolve().parents[2] / "data"
VARIABILI = ("storico", "gruppo")
ALPHA = 20.0
RESTRINGIMENTO = 1.5  # quante edizioni "medie" pesano quanto lo storico di un artista
ANNI_VALIDAZIONE = (2022, 2023, 2024, 2025, 2026)
SOGLIA_LIVELLO = 0.15

Riga = dict[str, Any]
Storico = dict[str, list[float]]


def leggi(nome: str) -> dict[str, Any]:
    return json.loads((DATA / nome).read_text(encoding="utf-8"))


def _variabili(artista: Riga, storico: Storico, anagrafica: dict[str, Any]) -> Riga:
    membri = artista.get("membri") or [artista["nome"]]
    passati = [z for m in membri + artista.get("storico_da", []) for z in storico.get(m, [])]
    gruppo = len(membri) > 1 or anagrafica.get(membri[0], {}).get("tipo") == "gruppo"
    return {
        "storico": sum(passati) / (len(passati) + RESTRINGIMENTO) if passati else 0.0,
        "gruppo": float(gruppo),
    }


def costruisci_righe(
    edizioni: dict[str, Any], anagrafica: dict[str, Any]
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
            riga = _variabili(artista, storico, anagrafica)
            riga.update(anno=int(anno), nome=artista["nome"], target=float(z))
            riga["quotazione"] = float(artista["quotazione"]) if completi else None
            righe.append(riga)
        for artista, z in zip(artisti, target, strict=True):
            for membro in artista["membri"]:
                storico.setdefault(membro, []).append(float(z))
    return righe, storico


def _matrice(righe: list[Riga]) -> np.ndarray:
    return np.array([[r[v] for v in VARIABILI] for r in righe], dtype=float)


def addestra(righe: list[Riga]) -> Ridge:
    return Ridge(alpha=ALPHA).fit(_matrice(righe), [r["target"] for r in righe])


def valida(righe: list[Riga]) -> tuple[dict[str, Any], np.ndarray]:
    """Lascia fuori un'edizione alla volta. Restituisce metriche e residui fuori campione."""
    per_anno: dict[str, float] = {}
    prezzo: dict[str, float] = {}
    residui: list[float] = []
    for anno in ANNI_VALIDAZIONE:
        prova = [r for r in righe if r["anno"] == anno]
        modello = addestra([r for r in righe if r["anno"] != anno])
        previsto = modello.predict(_matrice(prova))
        reale = np.array([r["target"] for r in prova])
        per_anno[str(anno)] = round(float(spearmanr(previsto, reale)[0]), 3)
        residui.extend(reale - previsto)
        if all(r["quotazione"] is not None for r in prova):
            prezzo[str(anno)] = round(
                float(spearmanr([r["quotazione"] for r in prova], reale)[0]), 3
            )
    metriche = {
        "metodo": "un'edizione esclusa alla volta",
        "metrica": "correlazione di rango (Spearman)",
        "modello": per_anno,
        "modello_media": round(float(np.mean(list(per_anno.values()))), 3),
        "quotazione": prezzo,
        "quotazione_media": round(float(np.mean(list(prezzo.values()))), 3),
        "modello_media_stessi_anni": round(float(np.mean([per_anno[a] for a in prezzo])), 3),
    }
    return metriche, np.array(residui)


def _scala_punti(edizioni: dict[str, Any]) -> tuple[float, float]:
    """Media e deviazione dei punti nelle ultime tre edizioni."""
    ultime = [[a["punteggio"] for a in edizioni[a_]["artisti"]] for a_ in sorted(edizioni)[-3:]]
    return float(np.mean([np.mean(p) for p in ultime])), float(np.mean([np.std(p) for p in ultime]))


def prevedi(roster: dict[str, Any]) -> dict[str, Any]:
    edizioni = leggi("edizioni.json")["edizioni"]
    anagrafica = leggi("anagrafica.json")
    righe, storico = costruisci_righe(edizioni, anagrafica)
    metriche, residui = valida(righe)
    modello = addestra(righe)
    artisti = roster["artisti"]
    variabili = [_variabili(a, storico, anagrafica) for a in artisti]
    attesi = modello.predict(_matrice(variabili))
    media, scarto = _scala_punti(edizioni)
    basso, alto = np.quantile(residui, [0.1, 0.9])
    # soglia per entrare nei primi 10, date le posizioni normalizzate di questa edizione
    soglia = norm.ppf(1 - 10 / len(artisti))
    previsioni = []
    for artista, z in zip(artisti, attesi, strict=True):
        livello = "HIGH" if z > SOGLIA_LIVELLO else "LOW" if z < -SOGLIA_LIVELLO else "MEDIUM"
        previsioni.append(
            {
                "id": artista["id"],
                "nome": artista["nome"],
                "punteggio_predetto": round(media + scarto * z, 1),
                "interval_lower": round(max(0.0, media + scarto * (z + basso)), 1),
                "interval_upper": round(media + scarto * (z + alto), 1),
                "prob_top10": round(float(np.mean(z + residui > soglia)), 2),
                "livello_performer": livello,
            }
        )
    return {
        "edizione": roster["edizione"],
        "righe_training": len(righe),
        "edizioni_training": [int(a) for a in sorted(edizioni)],
        "variabili": list(VARIABILI),
        "coefficienti": dict(zip(VARIABILI, np.round(modello.coef_, 3).tolist(), strict=True)),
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
            f"{p['nome']:18} {p['punteggio_predetto']:6.1f}  {fascia:9} top10 {p['prob_top10']:.0%}"
        )


if __name__ == "__main__":
    main()
