from pydantic import BaseModel, ConfigDict, Field


class CreditoFoto(BaseModel):
    autore: str
    licenza: str
    licenza_url: str
    fonte: str


class Motivo(BaseModel):
    tratto: str
    punti: float


class ArtistaBase(BaseModel):
    nome: str
    quotazione: int | None = Field(default=None, ge=1, le=100)
    brano: str | None = None
    profilo: str | None = None
    anno_nascita: int | None = None
    prima_partecipazione: int | None = None
    debuttante: bool = True
    image_url: str | None = None
    genere: str | None = None
    bio: str | None = None
    foto: CreditoFoto | None = None
    spotify: str | None = None


class Artista(ArtistaBase):
    id: int

    model_config = ConfigDict(from_attributes=True)


class EdizioneFantaSanremoBase(BaseModel):
    anno: int
    punteggio_finale: int | None = None
    posizione: int | None = None
    quotazione_baudi: int | None = None


class EdizioneFantaSanremo(EdizioneFantaSanremoBase):
    id: int
    artista_id: int

    model_config = ConfigDict(from_attributes=True)


class CaratteristicheArtistaBase(BaseModel):
    viralita_social: int | None = Field(default=None, ge=1, le=100)
    social_followers_total: int | None = Field(default=None, ge=0)
    social_followers_by_platform: str | None = None
    social_followers_last_updated: str | None = None
    storia_bonus_ottenuti: int | None = Field(default=None, ge=0)
    ad_personam_bonus_count: int | None = Field(default=None, ge=0)
    ad_personam_bonus_points: int | None = Field(default=None, ge=0)


class CaratteristicheArtista(CaratteristicheArtistaBase):
    id: int
    artista_id: int

    model_config = ConfigDict(from_attributes=True)


class PredizioneBase(BaseModel):
    punteggio_predetto: float
    interval_lower: float | None = None
    interval_upper: float | None = None
    prob_top10: float | None = None
    livello_performer: str = Field(pattern="^(HIGH|MEDIUM|LOW|DEBUTTANTE)$")
    voto: float | None = None
    motivi: list[Motivo] | None = None
    senza_dati: bool | None = None


class Predizione(PredizioneBase):
    id: int
    artista_id: int

    model_config = ConfigDict(from_attributes=True)


class ArtistaWithPredizione(Artista):
    """Artista con predizione ML per la lista."""

    predizione: Predizione | None = None

    model_config = ConfigDict(from_attributes=True)


class ArtistaWithStorico(Artista):
    edizioni_fantasanremo: list[EdizioneFantaSanremo] = []
    caratteristiche: CaratteristicheArtista | None = None
    predizione: Predizione | None = None


class TeamValidateRequest(BaseModel):
    titolari_ids: list[int]
    riserve_ids: list[int]
    capitano_id: int


class TeamValidateResponse(BaseModel):
    valid: bool
    message: str
    budget_totale: int | None = None  # None se mancano quotazioni
    budget_rimanente: int | None = None  # None se mancano quotazioni o budget
    punteggio_simulato: float | None = None


class TeamSimulateRequest(BaseModel):
    artisti_ids: list[int] = Field(min_length=5, max_length=5)
    capitano_id: int


class TeamSimulateResponse(BaseModel):
    punteggio_totale: float
    punteggio_dettaglio: list[dict]
    punteggio_capitano: float
    punteggio_titolari: float
