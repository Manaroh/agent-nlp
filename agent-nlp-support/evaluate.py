"""
Évaluation des modèles par validation croisée stratifiée (5 plis).
Lancement : python evaluate.py
Produit : métriques dans la console + outputs/evaluation.json
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from agent.nlp_analyzer import (construire_classifieur, charger_donnees_intentions,
                                charger_donnees_sentiment)

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
resultats = {}

for nom, (X, y) in {
    "intention": charger_donnees_intentions()[:2],
    "sentiment": charger_donnees_sentiment(),
}.items():
    pred = cross_val_predict(construire_classifieur(), X, y, cv=cv)
    rapport = classification_report(y, pred, output_dict=True, zero_division=0)
    labels = sorted(set(y))
    print(f"\n===== Modèle {nom} ({len(X)} exemples, {len(labels)} classes) =====")
    print(classification_report(y, pred, digits=3, zero_division=0))
    cm = confusion_matrix(y, pred, labels=labels)
    print("Matrice de confusion (lignes = vrai, colonnes = prédit) :", labels)
    print(cm)
    resultats[nom] = {
        "n_exemples": len(X), "classes": labels,
        "accuracy": round(rapport["accuracy"], 3),
        "f1_macro": round(rapport["macro avg"]["f1-score"], 3),
        "par_classe": {l: {k: round(v, 3) for k, v in rapport[l].items()} for l in labels},
        "matrice_confusion": cm.tolist(),
    }

(OUT / "evaluation.json").write_text(json.dumps(resultats, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nRésultats enregistrés dans outputs/evaluation.json")
