"""
Interface web de l'agent (Streamlit).
Lancement : streamlit run app.py
"""
import streamlit as st

from agent import AgentSupport, SPACY_DISPONIBLE

st.set_page_config(page_title="Agent IA NLP - Support client", page_icon="💬", layout="wide")


@st.cache_resource
def charger_agent():
    return AgentSupport()


agent = charger_agent()
INTENTIONS = [i["tag"] for i in agent.nlp.config["intents"]]

if "historique" not in st.session_state:
    st.session_state.historique = []

st.title("💬 Agent IA NLP — Support client")
st.caption(f"Tokenisation/lemmes spaCy : {'activé' if SPACY_DISPONIBLE else 'non installé (tokeniseur regex)'}")

col_chat, col_nlp = st.columns([3, 2])

with col_chat:
    for i, (msg, rep) in enumerate(st.session_state.historique):
        st.chat_message("user").write(msg)
        with st.chat_message("assistant"):
            st.write(rep.texte)
            st.caption("Actions : " + ", ".join(rep.actions))
            with st.expander("Mauvaise compréhension ? Corriger l'intention"):
                choix = st.selectbox("Intention correcte", INTENTIONS, key=f"fix_{i}")
                if st.button("Enregistrer et réentraîner", key=f"btn_{i}"):
                    agent.retour_utilisateur(msg, choix)
                    st.success(f"Merci ! Exemple ajouté, modèle réentraîné.")

    message = st.chat_input("Écrivez votre message…")
    if message:
        rep = agent.traiter(message)
        st.session_state.historique.append((message, rep))
        st.rerun()

with col_nlp:
    st.subheader("🔍 Analyse NLP du dernier message")
    if st.session_state.historique:
        a = st.session_state.historique[-1][1].analyse
        st.markdown("**Tokens**")
        st.code(" | ".join(a.tokens))
        if a.lemmes:
            st.markdown("**Lemmes**")
            st.code(" | ".join(a.lemmes))
        st.markdown(f"**Intention :** `{a.intention}` (confiance {a.confiance:.0%})")
        st.bar_chart({c: p for c, p in a.top_intentions})
        st.markdown("**Entités**")
        st.table(a.entites) if a.entites else st.write("Aucune")
        emoji = {"positif": "🙂", "neutre": "😐", "negatif": "😠"}[a.sentiment]
        st.markdown(f"**Sentiment :** {emoji} {a.sentiment} ({a.score_sentiment:.0%})")
    else:
        st.info("Envoyez un message pour voir l'analyse.")
