"""
Module d'analyse du langage (étape 2 de l'agent).

Pipeline appliqué à chaque message :
    1. Normalisation (minuscules, espaces)
    2. Tokenisation       -> spaCy (fr_core_news_sm) si installé, sinon tokeniseur regex
    3. Lemmatisation      -> spaCy si installé
    4. Extraction d'entités -> expressions régulières (n° commande, email, téléphone, date, montant)
                               + entités nommées spaCy (PER, LOC, ORG) si installé
    5. Détection d'intention -> TF-IDF (mots + n-grammes de caractères) + régression logistique
    6. Analyse de sentiment  -> TF-IDF + régression logistique (positif / neutre / négatif)
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field, asdict
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# --- spaCy est optionnel : l'agent fonctionne sans, mais l'utilise s'il est présent ---
try:
    import spacy

    try:
        _NLP = spacy.load("fr_core_news_sm")
    except OSError:
        _NLP = None
except ImportError:
    _NLP = None

SPACY_DISPONIBLE = _NLP is not None

MOIS = ("janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
        "septembre|octobre|novembre|décembre|decembre")

PATTERNS_ENTITES = {
    "NUM_COMMANDE": re.compile(r"(?:commande|colis|n°|no|numéro|numero|#)\s*(?:n°|numéro|numero)?\s*:?\s*(\d{4,8})\b", re.I),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "TELEPHONE": re.compile(r"(?:\+212|0)[5-7](?:[ .-]?\d{2}){4}\b"),
    "DATE": re.compile(rf"\b(?:\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}|\d{{1,2}}\s+(?:{MOIS})(?:\s+\d{{4}})?)\b", re.I),
    "MONTANT": re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:dh|mad|dirhams?|€|euros?)\b", re.I),
}
# Numéro isolé de 4 à 8 chiffres : utilisé seulement si aucun numéro de commande explicite n'est trouvé
NOMBRE_SEUL = re.compile(r"\b(\d{4,8})\b")


def normaliser(texte: str) -> str:
    texte = unicodedata.normalize("NFC", texte).lower().strip()
    return re.sub(r"\s+", " ", texte)


def tokeniser(texte: str) -> list[str]:
    if SPACY_DISPONIBLE:
        return [t.text for t in _NLP(texte) if not t.is_space]
    return re.findall(r"\w+(?:['’]\w+)?|[^\w\s]", texte, re.UNICODE)


def lemmatiser(texte: str) -> list[str]:
    if SPACY_DISPONIBLE:
        return [t.lemma_ for t in _NLP(texte) if not (t.is_space or t.is_punct)]
    return []


def extraire_entites(texte: str) -> list[dict]:
    entites: list[dict] = []
    for label, pattern in PATTERNS_ENTITES.items():
        for m in pattern.finditer(texte):
            valeur = m.group(1) if m.groups() else m.group(0)
            entites.append({"label": label, "valeur": valeur.strip()})

    if not any(e["label"] == "NUM_COMMANDE" for e in entites):
        deja = {e["valeur"] for e in entites}
        for m in NOMBRE_SEUL.finditer(texte):
            if not any(m.group(1) in d for d in deja):
                entites.append({"label": "NUM_COMMANDE", "valeur": m.group(1)})

    if SPACY_DISPONIBLE:
        for ent in _NLP(texte).ents:
            if ent.label_ in {"PER", "LOC", "ORG"}:
                entites.append({"label": ent.label_, "valeur": ent.text})
    return entites


def _construire_vectoriseur() -> FeatureUnion:
    """Combine des n-grammes de mots (sens) et de caractères (robustesse aux fautes)."""
    return FeatureUnion([
        ("mots", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
        ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])


def construire_classifieur() -> Pipeline:
    return Pipeline([
        ("tfidf", _construire_vectoriseur()),
        ("clf", LogisticRegression(C=10, max_iter=2000, class_weight="balanced")),
    ])


def charger_donnees_intentions(exemples_appris: list[tuple[str, str]] | None = None):
    config = json.loads((DATA_DIR / "intents.json").read_text(encoding="utf-8"))
    X, y = [], []
    for intent in config["intents"]:
        for ex in intent["exemples"]:
            X.append(normaliser(ex))
            y.append(intent["tag"])
    for texte, tag in exemples_appris or []:
        X.append(normaliser(texte))
        y.append(tag)
    return X, y, config


def charger_donnees_sentiment():
    data = json.loads((DATA_DIR / "sentiment.json").read_text(encoding="utf-8"))
    X, y = [], []
    for label, phrases in data.items():
        for p in phrases:
            X.append(normaliser(p))
            y.append(label)
    return X, y


@dataclass
class Analyse:
    texte: str
    tokens: list[str]
    lemmes: list[str]
    entites: list[dict]
    intention: str
    confiance: float
    top_intentions: list[tuple[str, float]]
    sentiment: str
    score_sentiment: float
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class AnalyseurNLP:
    def __init__(self, exemples_appris: list[tuple[str, str]] | None = None):
        X, y, config = charger_donnees_intentions(exemples_appris)
        self.seuil = config.get("seuil_confiance", 0.40)
        self.config = config
        self.modele_intention = construire_classifieur().fit(X, y)

        Xs, ys = charger_donnees_sentiment()
        self.modele_sentiment = construire_classifieur().fit(Xs, ys)

    # Sauvegarde / chargement des modèles entraînés
    def sauvegarder(self, dossier: Path = MODELS_DIR) -> None:
        dossier.mkdir(exist_ok=True)
        joblib.dump(self.modele_intention, dossier / "intention.joblib")
        joblib.dump(self.modele_sentiment, dossier / "sentiment.joblib")

    def analyser(self, texte: str) -> Analyse:
        propre = normaliser(texte)

        probas = self.modele_intention.predict_proba([propre])[0]
        classes = self.modele_intention.classes_
        classement = sorted(zip(classes, probas), key=lambda c: c[1], reverse=True)
        intention, confiance = classement[0]
        if confiance < self.seuil:
            intention = "inconnu"

        p_sent = self.modele_sentiment.predict_proba([propre])[0]
        c_sent = self.modele_sentiment.classes_
        idx = int(p_sent.argmax())
        sentiment, score = c_sent[idx], float(p_sent[idx])

        # Indice d'intensité : majuscules et points d'exclamation renforcent un sentiment négatif
        intensite = texte.count("!") + sum(1 for mot in texte.split() if len(mot) > 3 and mot.isupper())
        if sentiment == "negatif" and intensite:
            score = min(1.0, score + 0.05 * intensite)

        return Analyse(
            texte=texte,
            tokens=tokeniser(texte),
            lemmes=lemmatiser(texte),
            entites=extraire_entites(texte),
            intention=str(intention),
            confiance=round(float(confiance), 3),
            top_intentions=[(str(c), round(float(p), 3)) for c, p in classement[:3]],
            sentiment=str(sentiment),
            score_sentiment=round(score, 3),
            details={"spacy": SPACY_DISPONIBLE, "intensite": intensite},
        )
