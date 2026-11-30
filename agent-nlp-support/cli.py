"""
Interface en ligne de commande (fonctionne sans Streamlit).
Lancement : python cli.py
Commandes : /corriger <intention>  -> corrige l'intention du dernier message et réentraîne
            /quitter
"""
from agent import AgentSupport

agent = AgentSupport()
dernier = None
print("Agent IA NLP — support client. Tapez /quitter pour sortir.\n")

while True:
    msg = input("Vous > ").strip()
    if not msg:
        continue
    if msg == "/quitter":
        break
    if msg.startswith("/corriger") and dernier:
        intention = msg.split(maxsplit=1)[1]
        agent.retour_utilisateur(dernier, intention)
        print(f"[apprentissage] « {dernier} » -> {intention} ; modèle réentraîné.\n")
        continue
    rep = agent.traiter(msg)
    a = rep.analyse
    dernier = msg
    print(f"Agent > {rep.texte}")
    print(f"   tokens={a.tokens}")
    print(f"   intention={a.intention} ({a.confiance:.0%}) | sentiment={a.sentiment} ({a.score_sentiment:.0%})")
    print(f"   entités={a.entites} | actions={rep.actions}\n")
