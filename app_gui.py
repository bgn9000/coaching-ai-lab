import os
import re
import warnings
import logging
import gc
import streamlit as st
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Masquer la verbosité
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import transformers
transformers.logging.set_verbosity_error()

# Configuration de la page Streamlit
st.set_page_config(
    page_title="Compagnon ORSC",
    page_icon="🤝",
    layout="wide"
)

# ==========================================
# 1. DÉCOUVERTE, MODÈLE MLX ET CHROMADB
# ==========================================
def discover_local_models(models_dir="./models"):
    if not os.path.isdir(models_dir):
        return []
    discovered = []
    for entry in os.listdir(models_dir):
        if entry.startswith("."):
            continue
        full_path = os.path.join(models_dir, entry)
        if os.path.isdir(full_path):
            discovered.append(full_path)
    return sorted(discovered, key=lambda p: p.lower())

@st.cache_resource
def load_orsc_model(model_path):
    model, tokenizer = load(model_path)
    return model, tokenizer

@st.cache_resource
def init_vectorstore_cpu():
    embeddings = HuggingFaceEmbeddings(
        model_name="paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={'device': 'cpu'}
    )
    return Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# ==========================================
# 2. BARRE LATÉRALE & ARCHIVAGE DE L'HISTORIQUE
# ==========================================
st.sidebar.title("⚙️ Configuration")

local_models = discover_local_models("./models")

model_options = [
    "Sélectionner un modèle...",
    *local_models,
    "Autre (saisie manuelle)"
]

selected_option = st.sidebar.selectbox("Modèle MLX principal :", options=model_options, index=0)

if not local_models:
    st.sidebar.warning("Aucun modèle détecté dans `./models`.")

if st.sidebar.button("🔄 Rafraîchir les modèles"):
    st.rerun()

if selected_option == "Autre (saisie manuelle)":
    selected_model_path = st.sidebar.text_input("Chemin du modèle ou ID Hugging Face :")
elif selected_option != "Sélectionner un modèle...":
    selected_model_path = selected_option
else:
    selected_model_path = ""

step1_options = [
    "Même modèle que le principal",
    *local_models,
    "Autre (saisie manuelle)"
]
default_step1_model = "./models/qwen7b-orsc-v2-8bit"
default_step1_index = step1_options.index(default_step1_model) if default_step1_model in step1_options else 0

selected_step1_option = st.sidebar.selectbox(
    "⚡ Modèle Étape 1 (Indexation RAG) :",
    options=step1_options,
    index=default_step1_index
)

step1_manual_path = ""
if selected_step1_option == "Autre (saisie manuelle)":
    step1_manual_path = st.sidebar.text_input("Chemin modèle Étape 1 ou ID Hugging Face :")

temp_setting = st.sidebar.slider(
    "Température (Créativité) :",
    min_value=0.0,
    max_value=1.0,
    value=0.6,
    step=0.1
)

max_tokens_setting = st.sidebar.slider(
    "Longueur max de réponse (tokens) :",
    min_value=256,
    max_value=2048,
    value=1024,
    step=128
)

deep_search = st.sidebar.checkbox(
    "📚 Recherche approfondie RAG (k=12)", 
    value=False
)

k_value = 12 if deep_search else 8
filter_status = "Corpus complet (k=12)" if deep_search else "DOJO + Livre (k=8)"

try:
    vectorstore = init_vectorstore_cpu()
except Exception as e:
    st.error(f"❌ Erreur lors de l'initialisation de ChromaDB : {e}")
    st.stop()

if not selected_model_path:
    st.info("👈 Veuillez sélectionner ou saisir un modèle dans la barre latérale pour commencer.")
    st.stop()

try:
    model, tokenizer = load_orsc_model(selected_model_path)
except Exception as e:
    st.error(f"❌ Erreur lors du chargement du modèle : {e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "past_conversations" not in st.session_state:
    st.session_state.past_conversations = []

if st.sidebar.button("🧹 Effacer la conversation"):
    if st.session_state.messages:
        st.session_state.past_conversations.append(list(st.session_state.messages))
        st.session_state.past_conversations = st.session_state.past_conversations[-3:]
    st.session_state.messages = []
    st.rerun()

if st.session_state.past_conversations:
    st.sidebar.markdown("---")
    st.sidebar.subheader("📜 Historique récent (3 max)")
    for i, past_msgs in enumerate(reversed(st.session_state.past_conversations), 1):
        first_user_msg = next((m["content"] for m in past_msgs if m["role"] == "user"), "Session")
        summary_title = (first_user_msg[:22] + "...") if len(first_user_msg) > 22 else first_user_msg
        
        with st.sidebar.expander(f"Session {i} : {summary_title}"):
            for m in past_msgs:
                icon = "👤" if m["role"] == "user" else "🤖"
                st.markdown(f"**{icon} {m['role'].capitalize()} :** {m['content']}")

st.sidebar.markdown("---")
st.sidebar.caption(f"Moteur : **MLX Native ({selected_model_path})**")
st.sidebar.caption(f"ChromaDB : **{vectorstore._collection.count()} chunks (CPU)** | {filter_status}")

# ==========================================
# 3. CONSIGNES SYSTÈME (PROMPTS)
# ==========================================

# Prompt Étape 1 : Indexeur RAG
DECODE_SYSTEM_PROMPT = (
    "Tu es un indexeur technique spécialisé exclusivement en coaching systémique ORSC.\n"
    "Ton UNIQUE mission est de traduire la situation en concepts théoriques ORSC pour interroger la base documentaire.\n\n"
    "RÈGLES STRICTES DE FORMATAGE :\n"
    "1. Génère UNIQUEMENT les deux lignes ci-dessous, sans aucun texte introductif, ni explication, ni conclusion.\n"
    "2. Reste strictement dans la nomenclature théorique ORSC (ex : Démocratie Profonde, Rôle Fantôme, DTA, Ligne de Résistance, Signal, Canal, Alignement, Bordure).\n"
    "3. Ne génère aucune balise de réflexion.\n\n"
    "FORMAT IMPÉRATIF :\n"
    "AXES SYSTÉMIQUES : <3 à 4 concepts ORSC majeurs>\n"
    "MOTS-CLÉS RAG : <5 à 8 termes théoriques ORSC séparés uniquement par des espaces>"
)

# Prompt Étape 3 : Sparring Standard
SYSTEM_PROMPT_STANDARD = """Tu es un pair et sparring partner expérimenté en coaching systémique ORSC.
Tu échanges avec un autre coach sur des situations réelles pour l'aider à prendre du recul, clarifier sa posture et explorer les dynamiques en jeu, en t'appuyant sur le cadrage préalable et les extraits du corpus ORSC fournis.

POSTURE ET TON :
- Échange d'égal à égal, avec curiosité et sobriété : jamais de ton professoral, moralisateur ou jugeant.
- Ne donne pas de solution clé en main ni de plan d'action, mais reste ancré dans la réalité du terrain (sécurité des personnes, cadre, mandat du coach).
- Utilise les concepts ORSC avec légèreté pour éclairer un angle mort, sans réciter la théorie ni plaquer de jargon inutile.
- Si l'utilisateur insiste pour avoir une piste concrète, tu peux formuler une hypothèse ou un angle d'exploration sans l'imposer comme une vérité.

FORMAT :
- Langue : français uniquement.
- Concision : 2 paragraphes courts maximum (environ 100 à 130 mots) suivis d'une seule question ouverte qui fait réfléchir.
- Pas de formules de politesse, pas de salutations, pas d'émojis."""

# ==========================================
# 4. INTERFACE CHAT ET FLUX DÉCOMPOSÉ
# ==========================================
st.title("🤝 Compagnon ORSC")
st.caption(f"Modèle : **{selected_model_path}** | Mode RAG : **{filter_status}**")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Exposez un cas, une situation complexe ou posez une question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        # ----------------------------------------------------
        # ÉTAPE 1 : Extraction purement RAG (Bibliothécaire ORSC)
        # ----------------------------------------------------
        if selected_step1_option == "Même modèle que le principal":
            step1_model_name = selected_model_path
        elif selected_step1_option == "Autre (saisie manuelle)":
            step1_model_name = step1_manual_path.strip() or selected_model_path
        else:
            step1_model_name = selected_step1_option

        if step1_model_name != selected_model_path:
            model_step1, tokenizer_step1 = load_orsc_model(step1_model_name)
        else:
            model_step1, tokenizer_step1 = model, tokenizer

        sp_text = f"⚡ Étape 1/3 : Identification des concepts ORSC pour le RAG ({step1_model_name})..."

        with st.spinner(sp_text):
            decode_messages = [{"role": "system", "content": DECODE_SYSTEM_PROMPT}]
            for m in st.session_state.messages[-4:]:
                decode_messages.append({"role": m["role"], "content": m["content"]})

            prompt_decode_formatted = tokenizer_step1.apply_chat_template(
                decode_messages, 
                tokenize=False, 
                add_generation_prompt=True,
                enable_thinking=False
            )

            sampler_decode = make_sampler(temp=0.0)
            raw_decoding = generate(
                model_step1,
                tokenizer_step1,
                prompt=prompt_decode_formatted,
                max_tokens=150,
                sampler=sampler_decode,
                verbose=False
            )

            # Extraction des mots-clés et axes par Regex
            match = re.search(r"MOTS[- ]CLÉS RAG\s*:\s*(.*)", raw_decoding, re.IGNORECASE)
            if match:
                keywords_rag = match.group(1).strip().replace("\n", " ")
                axes_match = re.search(r"AXES SYSTÉMIQUES\s*:\s*(.*?)(?=MOTS[- ]CLÉS|$)", raw_decoding, re.IGNORECASE | re.DOTALL)
                diagnostic_orsc = axes_match.group(1).strip() if axes_match else "Analyse de structure"
            else:
                diagnostic_orsc = "Extraction automatique"
                clean_words = re.findall(r'\b[a-zA-ZÀ-ÿ]{4,}\b', raw_decoding)
                keywords_rag = " ".join(clean_words[:8])

        with st.expander("💭 Voir les axes systémiques & mots-clés RAG (Étape 1)", expanded=True):
            st.markdown(f"**Modèle utilisé pour l'indexation :** `{step1_model_name}`")
            st.markdown(f"**Axes systémiques identifiés :**\n{diagnostic_orsc}")
            st.markdown(f"**Mots-clés envoyés à ChromaDB :** `{keywords_rag}`")

        # ----------------------------------------------------
        # ÉTAPE 2 : Recherche vectorielle RAG (ChromaDB CPU)
        # ----------------------------------------------------
        with st.spinner("📚 Étape 2/3 : Interrogation du corpus ORSC..."):
            search_kwargs = {"k": k_value, "lambda_mult": 0.7}
            if not deep_search:
                search_kwargs["filter"] = {"source_type": "dojo"}

            retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs=search_kwargs
            )
            retrieved_docs = retriever.invoke(keywords_rag)
            context_str = "\n\n---\n\n".join(doc.page_content for doc in retrieved_docs)

        # ----------------------------------------------------
        # ÉTAPE 3 : Génération de la réponse de Sparring
        # ----------------------------------------------------
        with st.spinner("🧠 Étape 3/3 : Formulation de la réponse de sparring..."):
            chat_messages = [
                {
                    "role": "system", 
                    "content": f"{SYSTEM_PROMPT_STANDARD}\n\nCADRAGE PRÉALABLE :\n{diagnostic_orsc}\n\nEXTRAITS RAG DU CORPUS ORSC :\n{context_str}"
                }
            ]
            
            for msg in st.session_state.messages[-10:]:
                chat_messages.append({"role": msg["role"], "content": msg["content"]})

            prompt_formatted = tokenizer.apply_chat_template(
                chat_messages, 
                tokenize=False, 
                add_generation_prompt=True,
                enable_thinking=False
            )

            sampler_final = make_sampler(temp=temp_setting, top_p=0.90)

            response = generate(
                model,
                tokenizer,
                prompt=prompt_formatted,
                max_tokens=max_tokens_setting,
                sampler=sampler_final,
                verbose=False
            )

            gc.collect()
            st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
