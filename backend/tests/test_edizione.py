"""Controlli sui dati dell'edizione corrente e sul modello di previsione."""

import copy

import pytest
from edizione import anagrafica, edizioni, previsioni, roster
from populate_db import profilo

from backend.ml import modello


@pytest.mark.parametrize("anno", sorted(edizioni()))
def test_storico_coerente(anno: str):
    artisti = edizioni()[anno]["artisti"]
    n = len(artisti)
    assert len({a["nome"] for a in artisti}) == n
    # posizioni al Festival: tutte, una volta sola
    assert sorted(a["posizione_festival"] for a in artisti) == list(range(1, n + 1))
    # classifica FantaSanremo ordinata per punti, pari merito compresi
    con_punti = [a for a in artisti if a["punteggio"] is not None]
    if len(con_punti) == n:
        for a in artisti:
            assert a["posizione_fanta"] == 1 + sum(b["punteggio"] > a["punteggio"] for b in artisti)


def test_ogni_artista_ha_anagrafica():
    nomi = {m for e in edizioni().values() for a in e["artisti"] for m in a["membri"]}
    nomi |= {m for a in roster()["artisti"] for m in a.get("membri", [a["nome"]])}
    assert {n for n in nomi if not anagrafica().get(n, {}).get("tipo")} == set()


def test_previsioni_allineate_al_roster():
    assert previsioni()["edizione"] == roster()["edizione"]
    assert [p["id"] for p in previsioni()["previsioni"]] == [a["id"] for a in roster()["artisti"]]
    for p in previsioni()["previsioni"]:
        assert p["interval_lower"] <= p["punteggio_predetto"] <= p["interval_upper"]
        assert 0 <= p["prob_top10"] <= 1


def test_previsioni_file_aggiornato():
    """Se cambiano i dati va rilanciato: uv run python -m backend.ml.modello"""
    assert modello.prevedi(roster())["previsioni"] == previsioni()["previsioni"]


def test_le_variabili_non_vedono_il_futuro():
    originali, _ = modello.costruisci_righe(edizioni(), anagrafica())
    alterate = copy.deepcopy(edizioni())
    alterate["2025"]["artisti"].reverse()
    for posizione, artista in enumerate(alterate["2025"]["artisti"], 1):
        artista["posizione_fanta"] = posizione
    righe, _ = modello.costruisci_righe(alterate, anagrafica())

    def fino_al_2025(elenco):
        return {(r["anno"], r["nome"]): r["storico"] for r in elenco if r["anno"] <= 2025}

    assert fino_al_2025(righe) == fino_al_2025(originali)


@pytest.mark.parametrize(
    ("info", "atteso"),
    [
        ({"tipo": "gruppo", "descrizione": "duo musicale"}, "Gruppo / duo"),
        ({"tipo": "solista", "descrizione": "rapper italiano"}, "Rapper"),
        ({"tipo": "solista", "descrizione": None}, "Solista"),
        ({}, None),
    ],
)
def test_profilo(info: dict, atteso: str | None):
    assert profilo(info) == atteso
