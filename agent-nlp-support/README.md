# Agent IA NLP — Support client

Agent conversationnel en français qui **comprend** un message client (tokenisation, intention,
entités, sentiment), **agit** (consulte une commande, crée un ticket, envoie un email, transfère
à un humain) et **apprend** des corrections de l'utilisateur.

## Installation

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/Mac : source venv/bin/activate)
pip install -r requirements.txt
python -m spacy download fr_core_news_sm   # optionnel
```

## Lancement

| Commande | Rôle |
|---|---|
| `streamlit run app.py` | Interface web (chat + panneau d'analyse NLP) |
| `python cli.py` | Version terminal (`/corriger <intention>`, `/quitter`) |
| `python evaluate.py` | Évaluation par validation croisée (5 plis) |
| `python -m unittest discover tests -v` | Tests des scénarios |

## Structure

```
agent-nlp-support/
├── agent/
│   ├── nlp_analyzer.py   # Étape 2 : tokenisation, entités, intention, sentiment
│   ├── actions.py        # Étape 3 : réponses et actions (ticket, email, escalade)
│   ├── learning.py       # Étape 4 : journal des échanges + exemples appris
│   └── agent.py          # Orchestrateur + mémoire de dialogue
├── data/
│   ├── intents.json      # 7 intentions × 15 exemples + réponses
│   ├── sentiment.json    # 75 phrases étiquetées positif / neutre / négatif
│   └── commandes.json    # Base de commandes fictive
├── outputs/              # tickets.csv, escalades.csv, interactions.csv, outbox/*.eml
├── app.py  cli.py  evaluate.py
└── tests/test_agent.py
```

## Scénarios de démonstration

1. `Bonjour`
2. `Je veux suivre mon colis` puis `c'est la 4521`
3. `Je veux être remboursé pour la commande 3310, mon email est sara@mail.com`
4. `C'est INADMISSIBLE, trois semaines sans réponse !!!`
5. `quelle est la capitale de l'Australie`
