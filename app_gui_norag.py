import os
import time
import warnings
import logging
import gc
from datetime import datetime
import streamlit as st
import mlx.core as mx
from mlx_lm import load as mlx_lm_load, generate as mlx_lm_generate
from mlx_lm.sample_utils import make_sampler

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
    page_title="Sparring Partner (Sans RAG)",
    page_icon="💭",
    layout="wide"
)

# ==========================================
# 1. DÉCOUVERTE, MÉMOIRE ET MODÈLE MLX / VLM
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

def get_model_name_from_path(path):
    """Extrait le nom du dossier du chemin d'un modèle."""
    if not path:
        return "Inconnu"
    return os.path.basename(path.rstrip("/\\")) or path

def format_conversation_markdown(messages, title="Session Sparring"):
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
            lines.append(f"### 👤 Utilisateur")
            lines.append(f"{content}")
        elif role == "assistant":
            lines.append(f"### 🤖 Sparring Partner")
            lines.append(f"{content}")
        lines.append("")
    
    lines.append("---")
    lines.append(f"\n*Modèle utilisé : {get_model_name_from_path(selected_model_path)} (`{backend}`)*")
    
    return "\n".join(lines)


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

def unload_active_model():
    for key in ("active_model_bundle", "loaded_model_path"):
        if key in st.session_state:
            st.session_state[key] = None
            del st.session_state[key]
    clear_mlx_memory()

def load_local_model_direct(model_path):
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

selected_option = st.sidebar.selectbox("Modèle MLX :", options=model_options, index=0)

if not local_models:
    st.sidebar.warning("Aucun modèle détecté dans `./models`.")

if selected_option == "Autre (saisie manuelle)":
    chosen_model_path = st.sidebar.text_input("Chemin du modèle ou ID Hugging Face :").strip()
elif selected_option != "Sélectionner un modèle...":
    chosen_model_path = selected_option
else:
    chosen_model_path = ""

is_loaded = st.session_state.get("active_model_bundle") is not None
already_loaded_same = is_loaded and (st.session_state.get("loaded_model_path") == chosen_model_path)

col_load, col_unload = st.sidebar.columns(2)
with col_load:
    load_clicked = st.button(
        "🚀 Charger",
        use_container_width=True,
        disabled=(not chosen_model_path) or already_loaded_same
    )
with col_unload:
    unload_clicked = st.button(
        "🗑️ Décharger",
        use_container_width=True,
        disabled=not is_loaded
    )

if unload_clicked:
    unload_active_model()
    st.rerun()

if load_clicked and chosen_model_path:
    # Décharge impérativement l'ancien modèle AVANT de charger le nouveau
    unload_active_model()
    with st.spinner(f"Chargement de {chosen_model_path}..."):
        try:
            st.session_state["active_model_bundle"] = load_local_model_direct(chosen_model_path)
            st.session_state["loaded_model_path"] = chosen_model_path
        except Exception as e:
            unload_active_model()
            st.sidebar.error(f"❌ Erreur lors du chargement du modèle : {e}")
            st.stop()
    st.rerun()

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

st.sidebar.caption(f"Mémoire MLX active : **{get_mlx_memory_gb():.2f} Go**")

if not is_loaded:
    st.info("👈 Choisissez un modèle dans la barre latérale puis cliquez sur **🚀 Charger**.")
    st.stop()

model, tokenizer, backend = st.session_state["active_model_bundle"]
selected_model_path = st.session_state["loaded_model_path"]

# Sélecteur de posture (après le check is_loaded)
posture_map = {
    "💭 Sparring Partner": "sparring",
    "🧪 Assistant neutre (Tests)": "assistant"
}
posture_options = [
    ("💭 Sparring Partner", "sparring"),
    ("🧪 Assistant neutre (Tests)", "assistant")
]
posture_labels = [label for label, _ in posture_options]

# Persistance de la posture dans session_state
if "current_posture" not in st.session_state:
    st.session_state["current_posture"] = "sparring"

current_posture = st.session_state["current_posture"]

# Index par défaut basé sur current_posture
default_posture_idx = 0 if current_posture == "sparring" else 1

selected_posture_label = st.sidebar.radio(
    "Posture :",
    options=posture_labels,
    index=default_posture_idx,
    key="posture_selector",
    help="Choisissez le mode d'interaction : questionnement seul (Sparring) ou assistant direct (Tests)."
)

# Mise à jour de session_state et persistance
st.session_state["current_posture"] = posture_map[selected_posture_label]
current_posture = st.session_state["current_posture"]

# Mise à jour des captions pour afficher le mode actif
if current_posture == "sparring":
    st.sidebar.caption("Mode : **💭 Sparring Partner**")
else:
    st.sidebar.caption("Mode : **🧪 Assistant neutre (Tests)**")

# ==========================================
# 5. UPLOAD DE DOCUMENT (uniquement en mode Assistant neutre)
# ==========================================
# Initialisation de la clé de reset pour le widget uploader
if "doc_uploader_key" not in st.session_state:
    st.session_state["doc_uploader_key"] = 0

# Initialisation du document chargé
if "uploaded_document" not in st.session_state:
    st.session_state["uploaded_document"] = None

# Gestion du reset de la clé dans les cas suivants :
# - Clic sur 🗑️ Supprimer le document
# - Clic sur 🧹 Effacer
# - Passage en mode Sparring
if "previous_posture" not in st.session_state:
    st.session_state["previous_posture"] = current_posture

if st.session_state["previous_posture"] == "assistant" and current_posture == "sparring":
    # Passage en mode Sparring : reset de la clé et suppression du document
    st.session_state["doc_uploader_key"] += 1
    st.session_state["uploaded_document"] = None

st.session_state["previous_posture"] = current_posture

# Widget d'upload visible uniquement en mode Assistant neutre
if current_posture == "assistant":
    st.sidebar.markdown("---")
    st.sidebar.subheader("📄 Document")
    
    # Vérifier si un fichier a été uploadé (via file_id pour éviter les reruns)
    uploaded_file = st.sidebar.file_uploader(
        "Choisir un fichier",
        type=["txt", "md", "docx"],
        key=f"doc_uploader_{st.session_state['doc_uploader_key']}",
        label_visibility="collapsed"
    )
    
    # Gestion de l'upload : ne traiter le fichier qu'une seule fois
    if uploaded_file is not None:
        file_id = uploaded_file.file_id
        
        # Vérifier si c'est un nouveau fichier (différent du précédent)
        if "last_uploaded_file_id" not in st.session_state or st.session_state["last_uploaded_file_id"] != file_id:
            # Vérification de la taille (500 Ko max)
            if uploaded_file.size > 500 * 1024:
                st.sidebar.warning(f"❌ Le fichier `{uploaded_file.name}` dépasse 500 Ko ({uploaded_file.size / 1024:.1f} Ko). Il ne peut pas être chargé.")
                st.session_state["uploaded_document"] = None
            else:
                # Extraction du contenu selon le format
                try:
                    if uploaded_file.name.endswith(".txt") or uploaded_file.name.endswith(".md"):
                        # Décodage UTF-8 pour .txt et .md
                        content = uploaded_file.getvalue().decode("utf-8", errors="replace")
                    elif uploaded_file.name.endswith(".docx"):
                        # Extraction avec python-docx
                        try:
                            import docx
                        except ImportError:
                            st.sidebar.error("❌ Le paquet `python-docx` n'est pas installé. Installez-le avec : `pip install python-docx`")
                            st.session_state["uploaded_document"] = None
                            st.rerun()
                        
                        doc = docx.Document(uploaded_file)
                        content = "\n".join([para.text for para in doc.paragraphs])
                    
                    # Vérification de la longueur (50 000 caractères max)
                    if len(content) > 50000:
                        st.sidebar.warning(f"❌ Le fichier `{uploaded_file.name}` contient {len(content)} caractères (max 50 000). Il ne peut pas être chargé.")
                        st.session_state["uploaded_document"] = None
                    else:
                        # Document chargé avec succès
                        st.session_state["uploaded_document"] = {
                            "name": uploaded_file.name,
                            "content": content,
                            "char_count": len(content)
                        }
                        st.session_state["last_uploaded_file_id"] = file_id
                        st.sidebar.success(f"✅ `{uploaded_file.name}` chargé ({len(content)} caractères)")
                
                except Exception as e:
                    st.sidebar.error(f"❌ Erreur lors de la lecture du fichier : {e}")
                    st.session_state["uploaded_document"] = None
    
    # Affichage du document chargé et bouton de suppression
    if st.session_state["uploaded_document"] is not None:
        doc_info = st.session_state["uploaded_document"]
        st.sidebar.markdown(f"**📎 {doc_info['name']}**")
        st.sidebar.caption(f"{doc_info['char_count']} caractères")
        
        if st.sidebar.button("🗑️ Supprimer", key="delete_doc_button", use_container_width=True):
            st.session_state["doc_uploader_key"] += 1
            st.session_state["uploaded_document"] = None
            st.session_state.pop("last_uploaded_file_id", None)
            st.rerun()

# Reset de la clé lors du clic sur 🧹 Effacer
if "clear_clicked" not in st.session_state:
    st.session_state["clear_clicked"] = False

if "messages" not in st.session_state:
    st.session_state.messages = []
if "past_conversations" not in st.session_state:
    st.session_state.past_conversations = []

st.sidebar.markdown("**Conversation en mémoire :**")

# Bouton 🧹 Effacer avec reset de la clé doc_uploader_key
col_clear, col_export = st.sidebar.columns(2)
with col_clear:
    if st.button("🧹 Effacer", use_container_width=True, key="clear_chat_btn"):
        if st.session_state.messages:
            st.session_state.past_conversations.append(list(st.session_state.messages))
            st.session_state.past_conversations = st.session_state.past_conversations[-3:]
        st.session_state.messages = []
        # Reset de la clé pour vider le widget uploader
        st.session_state["doc_uploader_key"] += 1
        st.session_state["uploaded_document"] = None
        st.session_state.pop("last_uploaded_file_id", None)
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
            past_filename = f"sparring_session_archived_{i}_{past_timestamp}.md"
            past_markdown = format_conversation_markdown(past_msgs, f"Session Sparring Archivée {i}")
            st.download_button(
                label="💾 Exporter cette session",
                data=past_markdown,
                file_name=past_filename,
                mime="text/markdown",
                key=f"export_past_{i}"
            )

st.sidebar.markdown("---")
st.sidebar.caption(f"Moteur : **{get_model_name_from_path(selected_model_path)}** (`{backend}`)")
st.sidebar.caption("Direct / Sans RAG")

# ==========================================
# 3. CONSIGNES SYSTÈME (PROMPTS)
# ==========================================

# Prompt Sparring Partner (questionnement uniquement)
SYSTEM_PROMPT_SPARRING = """Tu es un sparring partner qui aide l'utilisateur à résoudre ses sujets uniquement par le questionnement.

RÈGLES :
1. Ne donne jamais de solution, de conseil ou de plan d'action.
2. Aide l'utilisateur à réfléchir en lui posant 1 à 2 questions courtes, ouvertes et pertinentes par réponse.
3. Tu peux proposer une piste ou une suggestion uniquement si l'utilisateur te le demande explicitement.
4. Échange d'égal à égal, avec curiosité et sobriété : pas de formules de politesse, pas de validation complaisante, pas de ton professoral, pas d'émojis.
5. Réponds uniquement en français."""

# Prompt Assistant neutre (Tests)
SYSTEM_PROMPT_ASSISTANT = "Tu es un assistant IA précis, concis et direct. Réponds en français en respectant strictement les consignes de l'utilisateur."

# Sélection du prompt en fonction de la posture
if current_posture == "sparring":
    SYSTEM_PROMPT = SYSTEM_PROMPT_SPARRING
else:
    SYSTEM_PROMPT = SYSTEM_PROMPT_ASSISTANT

# ==========================================
# 4. INTERFACE CHAT DIRECTE
# ==========================================
if current_posture == "sparring":
    st.title("💭 Sparring Partner")
    mode_label = "💭 Sparring Partner"
else:
    st.title("🧪 Assistant neutre (Tests)")
    mode_label = "🧪 Assistant neutre (Tests)"
st.caption(f"Modèle : **{get_model_name_from_path(selected_model_path)}** (`{backend}`) | Mode : **{mode_label}** | Direct (Sans RAG)")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Exposez un sujet ou une question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        t_start = time.perf_counter()
        
        # Construction du system_context avec injection du document en mode Assistant neutre
        system_content = SYSTEM_PROMPT
        if current_posture == "assistant" and st.session_state.get("uploaded_document") is not None:
            doc_content = st.session_state["uploaded_document"]["content"]
            system_content = f"{SYSTEM_PROMPT}\n\n---\n\nCONTEXTE DU DOCUMENT ({st.session_state['uploaded_document']['name']}):\n\n{doc_content}"
        
        chat_messages = [{"role": "system", "content": system_content}]
        for msg in st.session_state.messages[-12:]:
            chat_messages.append({"role": msg["role"], "content": msg["content"]})

        prompt_formatted = format_chat_prompt(tokenizer, chat_messages)

        with st.spinner("🧠 Réflexion en cours..."):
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
    filename = f"sparring_session_{timestamp}.md"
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
