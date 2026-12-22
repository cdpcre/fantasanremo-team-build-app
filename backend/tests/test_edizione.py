"""Controlli sui dati dell'edizione corrente e sul modello di previsione."""

import copy

import pytest
from edizione import DATA, anagrafica, edizioni, previsioni, profili, roster
from populate_db import profilo

from backend.ml import modello
from scripts import analisi_tratti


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


def test_slancio_guarda_solo_i_mesi_prima_del_festival():
    mesi = {f"2026-{m:02d}": 1000 for m in range(1, 11)}
    voce = {"A": {"visite": mesi}}
    assert modello.slancio(voce, ["A"], 2027) == 0
    # novembre 2026 e il 2027 non contano: a cast annunciato la curiosita' sale per tutti
    voce["A"]["visite"] = mesi | {"2026-11": 10**6, "2027-02": 10**6}
    assert modello.slancio(voce, ["A"], 2027) == 0
    voce["A"]["visite"] = mesi | {"2026-08": 9000, "2026-09": 9000, "2026-10": 9000}
    assert modello.slancio(voce, ["A"], 2027) > 0.8
    assert modello.slancio({}, ["senza voce"], 2027) == 0


def test_una_voce_nata_durante_l_anno_non_e_slancio():
    nuova = {"visite": {f"2026-{m:02d}": 5000 for m in range(6, 11)}}
    assert modello.slancio({"A": nuova}, ["A"], 2027) == 0
    # in un duo conta il membro piu' cercato, senza mescolare i mesi dell'uno con quelli dell'altro
    noto = {"visite": {f"2026-{m:02d}": 20000 for m in range(1, 11)}}
    assert modello.slancio({"A": nuova, "B": noto}, ["A", "B"], 2027) == 0


def test_i_motivi_spiegano_lo_scarto_dalla_media():
    elenco = previsioni()["previsioni"]
    media = sum(p["punteggio_predetto"] for p in elenco) / len(elenco)
    for p in elenco:
        assert 3 <= p["voto"] <= 10
        somma = sum(m["punti"] for m in p["motivi"])
        assert somma == pytest.approx(p["punteggio_predetto"] - media, abs=0.3)


def test_profili_completi_e_foto_con_crediti():
    pubblica = DATA.parent / "frontend" / "public"
    for artista in roster()["artisti"]:
        scheda = profili()[str(artista["id"])]
        assert scheda["nome"] == artista["nome"]
        assert scheda["bio"]
        assert scheda["foto"] or scheda["spotify"]
        if scheda["foto"]:
            assert all(scheda["foto"][k] for k in ("autore", "licenza", "licenza_url", "fonte"))
            assert (pubblica / scheda["foto"]["url"].lstrip("/")).is_file()


def test_previsioni_file_aggiornato():
    """Se cambiano i dati va rilanciato: uv run python -m backend.ml.modello"""
    assert modello.prevedi(roster())["previsioni"] == previsioni()["previsioni"]


def test_analisi_tratti_aggiornata():
    """Se cambiano i dati va rilanciato: uv run python scripts/analisi_tratti.py"""
    assert analisi_tratti.analizza() == modello.leggi("analisi_tratti.json")


def test_la_fascia_contiene_otto_risultati_su_dieci():
    righe, _ = modello.costruisci_righe(edizioni(), anagrafica(), modello.leggi("popolarita.json"))
    _, _, stime = modello.valida(righe)
    errori = modello._errori_in_punti(edizioni(), stime)
    for p in previsioni()["previsioni"]:
        basso = p["interval_lower"] - p["punteggio_predetto"]
        alto = p["interval_upper"] - p["punteggio_predetto"]
        if p["interval_lower"] > 0:
            assert ((errori >= basso) & (errori <= alto)).mean() == pytest.approx(0.8, abs=0.03)


def test_le_variabili_non_vedono_il_futuro():
    popolarita = modello.leggi("popolarita.json")
    originali, _ = modello.costruisci_righe(edizioni(), anagrafica(), popolarita)
    alterate = copy.deepcopy(edizioni())
    alterate["2025"]["artisti"].reverse()
    for posizione, artista in enumerate(alterate["2025"]["artisti"], 1):
        artista["posizione_fanta"] = posizione
    righe, _ = modello.costruisci_righe(alterate, anagrafica(), popolarita)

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
