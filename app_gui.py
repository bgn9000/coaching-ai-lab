import os
import re
import time
import warnings
import logging
import gc
from datetime import datetime
import streamlit as st
import mlx.core as mx
from mlx_lm import load as mlx_lm_load, generate as mlx_lm_generate
from mlx_lm.sample_utils import make_sampler
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from mlx_vlm import load as mlx_vlm_load, generate as mlx_vlm_generate
    HAS_MLX_VLM = True
except ImportError:
    HAS_MLX_VLM = False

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
# 1. DÉCOUVERTE, MÉMOIRE, MODÈLE MLX/VLM ET CHROMADB
# ==========================================

def format_conversation_markdown(messages, title="Session ORSC"):
    """Formate une liste de messages (user / assistant) en Markdown lisible."""
    current_date = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# {title}",
        f"\n*Session exportée le {current_date}*",
        "",
        "---"
    ]
    
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        
        if role == "user":
            lines.append(f"### 👤 Coach")
            lines.append(f"{content}")
        elif role == "assistant":
            lines.append(f"### 🤖 Compagnon ORSC")
            lines.append(f"{content}")
        lines.append("")
    
    lines.append("---")
    lines.append(f"\n*Modèles utilisés : {get_model_name_from_path(selected_model_path)} et {step1_model_name}*")
    
    return "\n".join(lines)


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

def get_model_name_from_path(path):
    """Extrait le nom du dossier du chemin d'un modèle."""
    if not path:
        return "Inconnu"
    return os.path.basename(path.rstrip("/\\")) or path

def clear_mlx_memory():
    gc.collect()
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()

def get_mlx_memory_gb():
    if hasattr(mx, "get_active_memory"):
        return mx.get_active_memory() / (1024 ** 3)
    if hasattr(mx, "metal") and hasattr(mx.metal, "get_active_memory"):
        return mx.metal.get_active_memory() / (1024 ** 3)
    return 0.0

def unload_all_models():
    for key in ("main_model_bundle", "step1_model_bundle", "loaded_main_path", "loaded_step1_path"):
        if key in st.session_state:
            st.session_state[key] = None
            del st.session_state[key]
    clear_mlx_memory()

def load_orsc_model_direct(model_path):
    try:
        model, tokenizer = mlx_lm_load(model_path)
        return model, tokenizer, "mlx-lm"
    except Exception as e_lm:
        if HAS_MLX_VLM:
            try:
                model, processor = mlx_vlm_load(model_path)
                return model, processor, "mlx-vlm"
            except Exception as e_vlm:
                raise RuntimeError(f"mlx-lm: {e_lm} | mlx-vlm: {e_vlm}") from e_vlm
        raise e_lm

def format_chat_prompt(tokenizer_or_processor, messages):
    tok = getattr(tokenizer_or_processor, "tokenizer", tokenizer_or_processor)
    try:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

def generate_text(model, tokenizer_or_processor, backend, prompt_formatted, max_tokens, temp, top_p=0.90):
    if backend == "mlx-vlm":
        res = mlx_vlm_generate(
            model,
            tokenizer_or_processor,
            prompt=prompt_formatted,
            max_tokens=max_tokens,
            temperature=temp,
            top_p=top_p,
            verbose=False
        )
        return res.text if hasattr(res, "text") else str(res)
    else:
        sampler = make_sampler(temp=temp, top_p=top_p)
        return mlx_lm_generate(
            model,
            tokenizer_or_processor,
            prompt=prompt_formatted,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False
        )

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

# Nettoyage MLX différé (après que Streamlit ait libéré les anciennes références)
if st.session_state.pop("pending_mlx_cleanup", False):
    clear_mlx_memory()

local_models = discover_local_models("./models")

model_options = [
    "Sélectionner un modèle...",
    *local_models,
    "Autre (saisie manuelle)"
]

selected_option = st.sidebar.selectbox("Modèle MLX principal :", options=model_options, index=0)

if not local_models:
    st.sidebar.warning("Aucun modèle détecté dans `./models`.")

if selected_option == "Autre (saisie manuelle)":
    chosen_main_path = st.sidebar.text_input("Chemin du modèle ou ID Hugging Face :").strip()
elif selected_option != "Sélectionner un modèle...":
    chosen_main_path = selected_option
else:
    chosen_main_path = ""

# Recherche du petit modèle Qwen dédié au RAG
rag_model_path = "./models/qwen7b-orsc-v2-8bit"
rag_model_exists = os.path.isdir(rag_model_path)

# Checkbox pour activer le petit modèle Qwen pour l'Étape 1
use_small_rag_model = st.sidebar.checkbox(
    "Utiliser le petit modèle Qwen dédié pour le RAG (Étape 1)",
    value=False
)

if not rag_model_exists:
    st.sidebar.warning("⚠️ Le petit modèle Qwen pour le RAG n'est pas présent dans `./models`. L'Étape 1 utilisera le modèle principal.")

# Détermination du chemin du modèle Étape 1
if use_small_rag_model and rag_model_exists:
    chosen_step1_path = rag_model_path
else:
    chosen_step1_path = chosen_main_path

is_loaded = st.session_state.get("main_model_bundle") is not None
already_loaded_same = (
    is_loaded
    and (st.session_state.get("loaded_main_path") == chosen_main_path)
    and (st.session_state.get("loaded_step1_path") == chosen_step1_path)
)

col_load, col_unload = st.sidebar.columns(2)
with col_load:
    load_clicked = st.button(
        "🚀 Charger",
        use_container_width=True,
        disabled=(not chosen_main_path) or already_loaded_same
    )
with col_unload:
    unload_clicked = st.button(
        "🗑️ Décharger",
        use_container_width=True,
        disabled=not is_loaded
    )

if unload_clicked:
    unload_all_models()
    st.rerun()

if load_clicked and chosen_main_path:
    # Décharge impérativement les anciens modèles AVANT de charger les nouveaux
    unload_all_models()
    with st.spinner(f"Chargement de {chosen_main_path}..."):
        try:
            st.session_state["main_model_bundle"] = load_orsc_model_direct(chosen_main_path)
            st.session_state["loaded_main_path"] = chosen_main_path
            if chosen_step1_path and chosen_step1_path != chosen_main_path:
                st.session_state["step1_model_bundle"] = load_orsc_model_direct(chosen_step1_path)
                st.session_state["loaded_step1_path"] = chosen_step1_path
            else:
                st.session_state["step1_model_bundle"] = None
                st.session_state["loaded_step1_path"] = chosen_main_path
        except Exception as e:
            unload_all_models()
            st.error(f"❌ Erreur lors du chargement du modèle : {e}")
            st.stop()
    st.rerun()

# Gestion dynamique du petit modèle quand on change la checkbox
if is_loaded and st.session_state.get("prev_use_small_rag_model") != use_small_rag_model:
    main_path = st.session_state.get("loaded_main_path", chosen_main_path)
    current_step1_path = st.session_state.get("loaded_step1_path", main_path)
    small_model_was_loaded = current_step1_path != main_path

    if use_small_rag_model and rag_model_exists and main_path != rag_model_path:
        # Activer le petit modèle (si on ne l'avait pas déjà chargé)
        if not small_model_was_loaded:
            with st.spinner("Chargement du petit modèle Qwen pour le RAG..."):
                try:
                    st.session_state["step1_model_bundle"] = load_orsc_model_direct(rag_model_path)
                    st.session_state["loaded_step1_path"] = rag_model_path
                except Exception as e:
                    st.error(f"❌ Erreur lors du chargement du petit modèle : {e}")
                    st.stop()
    elif not use_small_rag_model and small_model_was_loaded:
        # Retirer complètement le bundle du petit modèle et marquer pour nettoyage MLX différé
        st.session_state.pop("step1_model_bundle", None)
        st.session_state["loaded_step1_path"] = main_path
        st.session_state["pending_mlx_cleanup"] = True
    st.session_state["prev_use_small_rag_model"] = use_small_rag_model
    st.rerun()

st.session_state["prev_use_small_rag_model"] = use_small_rag_model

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

st.sidebar.caption(f"Mémoire MLX active : **{get_mlx_memory_gb():.2f} Go**")

try:
    vectorstore = init_vectorstore_cpu()
except Exception as e:
    st.error(f"❌ Erreur lors de l'initialisation de ChromaDB : {e}")
    st.stop()

if not is_loaded:
    st.info("👈 Choisissez vos modèles dans la barre latérale puis cliquez sur **🚀 Charger**.")
    st.stop()

model, tokenizer, backend = st.session_state["main_model_bundle"]
selected_model_path = st.session_state["loaded_main_path"]
step1_model_path = st.session_state.get("loaded_step1_path", selected_model_path)
step1_model_name = get_model_name_from_path(step1_model_path)

if st.session_state.get("step1_model_bundle") is not None:
    model_step1, tokenizer_step1, backend_step1 = st.session_state["step1_model_bundle"]
else:
    model_step1, tokenizer_step1, backend_step1 = model, tokenizer, backend

if "messages" not in st.session_state:
    st.session_state.messages = []
if "past_conversations" not in st.session_state:
    st.session_state.past_conversations = []

st.sidebar.markdown("**Conversation en mémoire :**")
col_clear, col_export = st.sidebar.columns(2)
with col_clear:
    if st.button("🧹 Effacer", use_container_width=True):
        if st.session_state.messages:
            st.session_state.past_conversations.append(list(st.session_state.messages))
            st.session_state.past_conversations = st.session_state.past_conversations[-3:]
        st.session_state.messages = []
        st.rerun()
with col_export:
    export_placeholder = st.empty()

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
            
            past_timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            past_filename = f"orsc_session_archived_{i}_{past_timestamp}.md"
            past_markdown = format_conversation_markdown(past_msgs, f"Session ORSC Archivée {i}")
            st.download_button(
                label="💾 Exporter cette session",
                data=past_markdown,
                file_name=past_filename,
                mime="text/markdown",
                key=f"export_past_{i}"
            )

st.sidebar.markdown("---")
st.sidebar.caption(f"Principal : **{get_model_name_from_path(selected_model_path)}** (`{backend}`)")
st.sidebar.caption(f"Indexation RAG : **{step1_model_name}** (`{backend_step1}`)")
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
st.caption(
    f"Modèle principal : **{get_model_name_from_path(selected_model_path)}** (`{backend}`) | "
    f"Indexation RAG : **{step1_model_name}** (`{backend_step1}`) | "
    f"Mode RAG : **{filter_status}**"
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Exposez un cas, une situation complexe ou posez une question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        t_start = time.perf_counter()

        # ----------------------------------------------------
        # ÉTAPE 1 : Extraction purement RAG (Bibliothécaire ORSC)
        # ----------------------------------------------------
        sp_text = f"⚡ Étape 1/3 : Identification des concepts ORSC pour le RAG ({step1_model_name})..."

        with st.spinner(sp_text):
            decode_messages = [{"role": "system", "content": DECODE_SYSTEM_PROMPT}]
            for m in st.session_state.messages[-4:]:
                decode_messages.append({"role": m["role"], "content": m["content"]})

            prompt_decode_formatted = format_chat_prompt(tokenizer_step1, decode_messages)

            raw_decoding = generate_text(
                model_step1,
                tokenizer_step1,
                backend_step1,
                prompt_decode_formatted,
                max_tokens=150,
                temp=0.0,
                top_p=1.0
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
            st.markdown(f"**Modèle utilisé pour l'indexation :** `{step1_model_name}` (`{backend_step1}`)")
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

            prompt_formatted = format_chat_prompt(tokenizer, chat_messages)

            response = generate_text(
                model,
                tokenizer,
                backend,
                prompt_formatted,
                max_tokens=max_tokens_setting,
                temp=temp_setting,
                top_p=0.90
            )

            clear_mlx_memory()
            st.markdown(response)

            t_total = time.perf_counter() - t_start
            st.caption(f"⏱️ Généré en {t_total:.1f}".replace(".", ",") + " s")

    st.session_state.messages.append({"role": "assistant", "content": response})

# Export Markdown à la fin du script, après le bloc chat_input
with export_placeholder:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    filename = f"orsc_session_{timestamp}.md"
    if st.session_state.messages:
        markdown_content = format_conversation_markdown(st.session_state.messages)
        st.download_button(
            label="💾 Exporter (.md)",
            data=markdown_content,
            file_name=filename,
            mime="text/markdown",
            disabled=False,
            use_container_width=True
        )
    else:
        st.download_button(
            label="💾 Exporter (.md)",
            data="",
            file_name=filename,
            mime="text/markdown",
            disabled=True,
            use_container_width=True
        )
