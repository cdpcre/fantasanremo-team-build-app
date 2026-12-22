"""
Comprehensive API endpoint tests for FantaSanremo backend.

This module tests all API endpoints including:
- Artist endpoints (GET /api/artisti, GET /api/artisti/{id})
- Historical data endpoints (GET /api/storico)
- Prediction endpoints (GET /api/predizioni)
- Team validation and simulation endpoints

Test categories:
- Positive test cases (valid inputs)
- Negative test cases (invalid inputs)
- Edge cases (boundary conditions)
- Error handling
"""

import edizione
import pytest
from fastapi.testclient import TestClient
from models import Artista, EdizioneFantaSanremo, Predizione
from routers import team
from sqlalchemy.orm import Session


class TestArtistEndpoint:
    """Test cases for /api/artisti endpoints."""

    def test_get_all_artisti_success(self, client: TestClient, sample_artisti: list[Artista]):
        """Test GET /api/artisti returns list of artists."""
        response = client.get("/api/artisti")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 10  # All sample artists

        # Check structure of first artist
        first_artist = data[0]
        assert "id" in first_artist
        assert "nome" in first_artist
        assert "quotazione" in first_artist
        assert first_artist["quotazione"] in [13, 14, 15, 16, 17]

    def test_get_artisti_with_min_quotazione_filter(
        self, client: TestClient, sample_artisti: list[Artista]
    ):
        """Test GET /api/artisti with min_quotazione filter."""
        response = client.get("/api/artisti?min_quotazione=15")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 6  # Only artists with quota >= 15 (17,16,16,15,15,15)

        for artista in data:
            assert artista["quotazione"] >= 15

    def test_get_artisti_with_max_quotazione_filter(
        self, client: TestClient, sample_artisti: list[Artista]
    ):
        """Test GET /api/artisti with max_quotazione filter."""
        response = client.get("/api/artisti?max_quotazione=14")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 4  # Only artists with quota <= 14

        for artista in data:
            assert artista["quotazione"] <= 14

    def test_get_artisti_with_both_filters(self, client: TestClient, sample_artisti: list[Artista]):
        """Test GET /api/artisti with both min and max quotazione filters."""
        response = client.get("/api/artisti?min_quotazione=15&max_quotazione=16")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 5  # Artists with quota 15 or 16 (16,16,15,15,15)

        for artista in data:
            assert 15 <= artista["quotazione"] <= 16

    def test_get_artisti_with_no_results(self, client: TestClient, sample_artisti: list[Artista]):
        """Test GET /api/artisti with filter that returns no results."""
        # Use a valid filter range but with values not present in sample data
        # Sample data has quotas: 13, 14, 15, 16, 17
        # Since we have all values from 13-17, we'll just filter by skip instead
        response = client.get("/api/artisti?skip=100&limit=10")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 0

    def test_get_artisti_with_pagination(self, client: TestClient, sample_artisti: list[Artista]):
        """Test GET /api/artisti with skip and limit parameters."""
        # Get first 5 artists
        response = client.get("/api/artisti?skip=0&limit=5")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 5

        # Get next 5 artists
        response = client.get("/api/artisti?skip=5&limit=5")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 5

    def test_get_artista_by_id_success(self, client: TestClient, sample_artisti: list[Artista]):
        """Test GET /api/artisti/{id} returns artist with history."""
        artista = sample_artisti[0]  # Maneskin
        response = client.get(f"/api/artisti/{artista.id}")

        assert response.status_code == 200
        data = response.json()

        # Check basic fields
        assert data["id"] == artista.id
        assert data["nome"] == "Maneskin"
        assert data["quotazione"] == 17

        # Check related data exists (even if empty)
        assert "edizioni_fantasanremo" in data
        assert "caratteristiche" in data
        assert "predizione" in data

    def test_get_artista_with_storico(
        self,
        client: TestClient,
        sample_artisti: list[Artista],
        sample_storico: list[EdizioneFantaSanremo],
    ):
        """Test GET /api/artisti/{id} includes historical data."""
        artista = sample_artisti[0]  # Maneskin with history
        response = client.get(f"/api/artisti/{artista.id}")

        assert response.status_code == 200
        data = response.json()

        # Should have one edition (2021)
        assert len(data["edizioni_fantasanremo"]) == 1
        edizione = data["edizioni_fantasanremo"][0]
        assert edizione["anno"] == 2021
        assert edizione["posizione"] == 1
        assert edizione["punteggio_finale"] == 315

    def test_get_artista_with_caratteristiche(
        self, client: TestClient, sample_artisti: list[Artista], sample_caratteristiche
    ):
        """Test GET /api/artisti/{id} includes characteristics when available."""
        artista = sample_artisti[0]  # Maneskin with characteristics
        response = client.get(f"/api/artisti/{artista.id}")

        assert response.status_code == 200
        data = response.json()

        # Check characteristics
        assert data["caratteristiche"] is not None
        assert data["caratteristiche"]["viralita_social"] == 99
        assert data["caratteristiche"]["social_followers_total"] == 5000000

    def test_get_artista_not_found(self, client: TestClient, sample_artisti: list[Artista]):
        """Test GET /api/artisti/{id} returns 404 for non-existent artist."""
        response = client.get("/api/artisti/99999")

        assert response.status_code == 404
        data = response.json()
        assert "detail" in data
        assert "non trovato" in data["detail"].lower()

    def test_get_artista_invalid_id(self, client: TestClient, sample_artisti: list[Artista]):
        """Test GET /api/artisti/{id} with invalid ID type."""
        response = client.get("/api/artisti/invalid")

        # FastAPI should return 422 for validation error
        assert response.status_code == 422


class TestStoricoEndpoint:
    """Test cases for /api/storico endpoints."""

    def test_get_all_storico_success(self, client_with_sample_data: TestClient):
        """Test GET /api/storico returns all historical editions."""
        response = client_with_sample_data.get("/api/storico")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 6  # All sample storico entries

        # Check structure
        first_entry = data[0]
        assert "id" in first_entry
        assert "anno" in first_entry
        assert "artista_id" in first_entry
        assert "punteggio_finale" in first_entry

    def test_get_storico_by_anno(self, client_with_sample_data: TestClient):
        """Test GET /api/storico with year filter."""
        response = client_with_sample_data.get("/api/storico?anno=2021")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["anno"] == 2021

    def test_get_storico_anno_not_found(self, client_with_sample_data: TestClient):
        """Test GET /api/storico with non-existent year returns empty list."""
        response = client_with_sample_data.get("/api/storico?anno=2025")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 0

    def test_get_storico_by_artista(
        self,
        client: TestClient,
        sample_artisti: list[Artista],
        sample_storico: list[EdizioneFantaSanremo],
    ):
        """Test GET /api/storico/artista/{artista_id} returns artist's history."""
        artista = sample_artisti[0]  # Maneskin
        response = client.get(f"/api/storico/artista/{artista.id}")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
        assert data[0]["anno"] == 2021

    def test_get_storico_artista_not_found(self, client: TestClient, sample_artisti: list[Artista]):
        """Test GET /api/storico/artista/{id} returns 404 for non-existent artist."""
        response = client.get("/api/storico/artista/99999")

        assert response.status_code == 404
        data = response.json()
        assert "non trovato" in data["detail"].lower()


class TestPredizioniEndpoint:
    """Test cases for /api/predizioni endpoints."""

    def test_get_all_predizioni_success(self, client_with_sample_data: TestClient):
        """Test GET /api/predizioni returns all predictions ordered by score."""
        response = client_with_sample_data.get("/api/predizioni")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 10  # All predictions

        # Check ordered by punteggio_predetto (descending)
        scores = [p["punteggio_predetto"] for p in data]
        assert scores == sorted(scores, reverse=True)

        # Check structure
        first_pred = data[0]
        assert "id" in first_pred
        assert "artista_id" in first_pred
        assert "punteggio_predetto" in first_pred
        assert "prob_top10" in first_pred
        assert "livello_performer" in first_pred

        # Check valid performer levels
        valid_levels = ["HIGH", "MEDIUM", "LOW"]
        for pred in data:
            assert pred["livello_performer"] in valid_levels

    def test_get_predizione_by_artista_success(
        self,
        client_with_sample_data: TestClient,
        db_session: Session,
        sample_artisti: list[Artista],
    ):
        """Test GET /api/predizioni/{artista_id} returns specific prediction."""
        artista = sample_artisti[2]  # Mengoni
        response = client_with_sample_data.get(f"/api/predizioni/{artista.id}")

        assert response.status_code == 200
        data = response.json()

        assert data["artista_id"] == artista.id
        assert data["punteggio_predetto"] == 600
        assert data["livello_performer"] == "HIGH"
        assert 0 <= data["prob_top10"] <= 1

    def test_get_predizione_artista_not_found(self, client_with_sample_data: TestClient):
        """Test GET /api/predizioni/{id} returns 404 for non-existent artist."""
        response = client_with_sample_data.get("/api/predizioni/99999")

        assert response.status_code == 404
        data = response.json()
        assert "non trovata" in data["detail"].lower() or "not found" in data["detail"].lower()

    def test_get_predizione_missing_prediction(
        self, client: TestClient, db_session, sample_artisti: list[Artista]
    ):
        """Test GET /api/predizioni/{id} when artist exists but has no prediction."""
        # Create artist without prediction
        from models import Artista as ArtistaModel

        new_artista = ArtistaModel(nome="No Prediction", quotazione=14, debuttante=True)
        db_session.add(new_artista)
        db_session.commit()
        db_session.refresh(new_artista)

        response = client.get(f"/api/predizioni/{new_artista.id}")

        assert response.status_code == 404
        data = response.json()
        assert "predizione" in data["detail"].lower() or "non trovata" in data["detail"].lower()


@pytest.fixture
def budget_100(monkeypatch: pytest.MonkeyPatch) -> None:
    """Edizione con budget noto: quella corrente puo' non averlo ancora pubblicato."""
    monkeypatch.setattr(team, "roster", lambda: {**edizione.roster(), "budget": 100})


def squadra(artisti: list[Artista], indici: list[int], capitano: int) -> dict:
    ids = [artisti[i].id for i in indici]
    return {
        "titolari_ids": ids[:5],
        "riserve_ids": ids[5:],
        "capitano_id": artisti[capitano].id,
    }


@pytest.mark.usefixtures("budget_100", "sample_predizioni")
class TestTeamValidateEndpoint:
    """Test cases for POST /api/team/validate endpoint."""

    def valida(self, client: TestClient, dati: dict) -> dict:
        response = client.post("/api/team/validate", json=dati)
        assert response.status_code == 200
        return response.json()

    def test_valid_team_counts_only_starters_and_captain_twice(
        self,
        client: TestClient,
        sample_artisti: list[Artista],
        sample_predizioni: list[Predizione],
    ):
        data = self.valida(client, squadra(sample_artisti, [3, 4, 5, 6, 7, 8, 9], 3))
        punti = {p.artista_id: p.punteggio_predetto for p in sample_predizioni}
        attesi = [punti[sample_artisti[i].id] for i in [3, 4, 5, 6, 7]]

        assert data["valid"] is True
        assert (data["budget_totale"], data["budget_rimanente"]) == (99, 1)
        assert data["punteggio_simulato"] == pytest.approx(sum(attesi) + attesi[0])

    def test_rejects_duplicates(self, client: TestClient, sample_artisti: list[Artista]):
        data = self.valida(client, squadra(sample_artisti, [0, 0, 1, 2, 3, 4, 5], 0))
        assert data["valid"] is False
        assert "unici" in data["message"]

    @pytest.mark.parametrize("capitano", [0, 9])  # fuori squadra, riserva
    def test_captain_must_be_a_starter(
        self, client: TestClient, sample_artisti: list[Artista], capitano: int
    ):
        data = self.valida(client, squadra(sample_artisti, [3, 4, 5, 6, 7, 8, 9], capitano))
        assert data["valid"] is False
        assert "capitano" in data["message"].lower()

    def test_rejects_over_budget(self, client: TestClient, sample_artisti: list[Artista]):
        data = self.valida(client, squadra(sample_artisti, [0, 1, 2, 3, 4, 6, 7], 0))
        assert data["valid"] is False
        assert (data["budget_totale"], data["budget_rimanente"]) == (107, -7)

    @pytest.mark.parametrize("indici", [[3, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7, 8, 9]])
    def test_rejects_wrong_size(
        self, client: TestClient, sample_artisti: list[Artista], indici: list[int]
    ):
        data = self.valida(client, squadra(sample_artisti, indici, 3))
        assert data["valid"] is False
        assert "5 titolari e 2 riserve" in data["message"]

    def test_unknown_price_skips_budget_check(
        self, client: TestClient, db_session: Session, sample_artisti: list[Artista]
    ):
        sample_artisti[0].quotazione = None
        db_session.commit()
        data = self.valida(client, squadra(sample_artisti, [0, 1, 2, 3, 4, 6, 7], 0))
        assert data["valid"] is True
        assert data["budget_totale"] is None


class TestTeamSimulateEndpoint:
    """Test cases for POST /api/team/simulate endpoint."""

    def test_simulate_team_success(
        self,
        client: TestClient,
        sample_artisti: list[Artista],
        sample_predizioni: list[Predizione],
    ):
        """Test POST /api/team/simulate with valid team."""
        team_data = {
            "artisti_ids": [
                sample_artisti[0].id,  # Maneskin - 580
                sample_artisti[2].id,  # Mengoni - 600
                sample_artisti[3].id,  # Loredana - 380
                sample_artisti[6].id,  # Ultimo - 280
                sample_artisti[8].id,  # Rosa - 150
            ],
            "capitano_id": sample_artisti[0].id,  # Maneskin
        }

        response = client.post("/api/team/simulate", json=team_data)

        assert response.status_code == 200
        data = response.json()

        # Calculate expected scores
        # Titolari: 580 + 600 + 380 + 280 + 150 = 1990
        # Capitano bonus: 580 (Maneskin again)
        # Total: 2570
        expected_titolari = 580 + 600 + 380 + 280 + 150
        expected_capitano = 580
        expected_total = expected_titolari + expected_capitano

        assert data["punteggio_totale"] == expected_total
        assert data["punteggio_titolari"] == expected_titolari
        assert data["punteggio_capitano"] == expected_capitano

        # Check details
        assert len(data["punteggio_dettaglio"]) == 5
        assert data["punteggio_dettaglio"][0]["capitano"] is True
        assert data["punteggio_dettaglio"][0]["punteggio"] == 580

    def test_simulate_team_capitano_not_in_team(
        self, client: TestClient, sample_artisti: list[Artista]
    ):
        """Test POST /api/team/simulate with captain not in team."""
        team_data = {
            "artisti_ids": [
                sample_artisti[0].id,
                sample_artisti[2].id,
                sample_artisti[3].id,
                sample_artisti[6].id,
                sample_artisti[8].id,
            ],
            "capitano_id": sample_artisti[1].id,  # Not in team
        }

        response = client.post("/api/team/simulate", json=team_data)

        assert response.status_code == 400
        data = response.json()
        assert "capitano" in data["detail"].lower()

    def test_simulate_team_missing_predictions(
        self, client: TestClient, db_session, sample_artisti: list[Artista]
    ):
        """Test POST /api/team/simulate when some artists lack predictions."""
        # Create artists without predictions
        from models import Artista as ArtistaModel

        new_artista1 = ArtistaModel(nome="No Pred 1", quotazione=14, debuttante=True)
        new_artista2 = ArtistaModel(nome="No Pred 2", quotazione=14, debuttante=True)
        db_session.add(new_artista1)
        db_session.add(new_artista2)
        db_session.commit()
        db_session.refresh(new_artista1)
        db_session.refresh(new_artista2)

        team_data = {
            "artisti_ids": [
                sample_artisti[0].id,  # Has prediction
                sample_artisti[2].id,  # Has prediction
                sample_artisti[3].id,  # Has prediction
                new_artista1.id,  # No prediction
                new_artista2.id,  # No prediction
            ],
            "capitano_id": sample_artisti[0].id,
        }

        response = client.post("/api/team/simulate", json=team_data)

        assert response.status_code == 404
        data = response.json()
        assert "predizioni" in data["detail"].lower()

    def test_simulate_wrong_number_of_artists(
        self, client: TestClient, sample_artisti: list[Artista]
    ):
        """Test POST /api/team/simulate with wrong number of artists."""
        # Only 3 artists instead of 5
        team_data = {
            "artisti_ids": [
                sample_artisti[0].id,
                sample_artisti[2].id,
                sample_artisti[3].id,
            ],
            "capitano_id": sample_artisti[0].id,
        }

        response = client.post("/api/team/simulate", json=team_data)

        # Pydantic validation
        assert response.status_code == 422


def test_edizione_endpoint(client: TestClient):
    data = client.get("/api/edizione").json()
    assert data["anno"] == edizione.roster()["edizione"]
    assert data["numero_artisti"] == len(edizione.roster()["artisti"])
    assert data["albo"][0] == {
        "anno": 2026,
        "squadre": 4021544,
        "vincitore": "LDA & Aka 7even",
        "punteggio": 780,
    }
