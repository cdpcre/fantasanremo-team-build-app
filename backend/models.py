from database import Base
from sqlalchemy import JSON, Boolean, Column, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship


class Artista(Base):
    __tablename__ = "artisti"

    id = Column(Integer, primary_key=True, index=True)
    nome = Column(String, unique=True, index=True, nullable=False)
    quotazione = Column(Integer, nullable=True)  # Baudi; NULL finche' non e' pubblicata
    brano = Column(String)
    profilo = Column(String)  # Rapper, Solista, Gruppo / duo
    anno_nascita = Column(Integer)
    prima_partecipazione = Column(Integer)  # Anno prima partecipazione a Sanremo
    debuttante = Column(Boolean, default=True)
    image_url = Column(String, nullable=True)  # foto con licenza libera; NULL se non ne esiste una
    genere = Column(String, nullable=True)
    bio = Column(Text, nullable=True)
    spotify = Column(String, nullable=True)  # id della pagina ufficiale, solo se manca la foto
    foto = Column(JSON, nullable=True)  # crediti: autore, licenza, licenza_url, fonte

    # Relationships
    edizioni_fantasanremo = relationship("EdizioneFantaSanremo", back_populates="artista")
    caratteristiche = relationship(
        "CaratteristicheArtista", back_populates="artista", uselist=False
    )
    predizione = relationship("Predizione", back_populates="artista", uselist=False)


class EdizioneFantaSanremo(Base):
    __tablename__ = "edizioni_fantasanremo"

    id = Column(Integer, primary_key=True, index=True)
    artista_id = Column(Integer, ForeignKey("artisti.id"), nullable=False)
    anno = Column(Integer, nullable=False)
    punteggio_finale = Column(Integer)  # Punteggio FantaSanremo
    posizione = Column(Integer)  # Posizione classifica (NULL se NP)
    quotazione_baudi = Column(Integer)  # Quotazione dell'anno

    artista = relationship("Artista", back_populates="edizioni_fantasanremo")


class CaratteristicheArtista(Base):
    __tablename__ = "caratteristiche_artisti"

    id = Column(Integer, primary_key=True, index=True)
    artista_id = Column(Integer, ForeignKey("artisti.id"), unique=True, nullable=False)
    viralita_social = Column(Integer)  # 1-100 (derived from real followers)
    social_followers_total = Column(Integer)
    social_followers_by_platform = Column(Text)  # JSON string
    social_followers_last_updated = Column(String)
    storia_bonus_ottenuti = Column(Integer)  # Somma punti FantaSanremo storici (proxy bonus/malus)
    ad_personam_bonus_count = Column(Integer)
    ad_personam_bonus_points = Column(Integer)

    artista = relationship("Artista", back_populates="caratteristiche")


class Predizione(Base):
    __tablename__ = "predizioni"

    id = Column(Integer, primary_key=True, index=True)
    artista_id = Column(Integer, ForeignKey("artisti.id"), unique=True, nullable=False)
    punteggio_predetto = Column(Float, nullable=False)
    interval_lower = Column(Float)  # estremi dell'intervallo all'80%
    interval_upper = Column(Float)
    prob_top10 = Column(Float)  # 0-1
    livello_performer = Column(String)  # "HIGH", "MEDIUM", "LOW", "DEBUTTANTE"
    voto = Column(Float)  # 3-10, relativo al cast
    motivi = Column(JSON)  # [{"tratto", "punti"}]: scostamento dalla media del cast
    senza_dati = Column(Boolean)  # ne' edizioni passate ne' visite: vale come un debuttante medio

    artista = relationship("Artista", back_populates="predizione")
