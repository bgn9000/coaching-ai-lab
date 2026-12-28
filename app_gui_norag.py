import os
import warnings
import logging
import gc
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

def clear_mlx_memory():
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()

@st.cache_resource(max_entries=1)
def load_local_model(model_path):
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

if st.sidebar.button("🔄 Rafraîchir les modèles"):
    st.rerun()

if selected_option == "Autre (saisie manuelle)":
    selected_model_path = st.sidebar.text_input("Chemin du modèle ou ID Hugging Face :")
elif selected_option != "Sélectionner un modèle...":
    selected_model_path = selected_option
else:
    selected_model_path = ""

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

if not selected_model_path:
    if st.session_state.get("loaded_model_path"):
        load_local_model.clear()
        clear_mlx_memory()
        st.session_state.loaded_model_path = ""
    st.info("👈 Veuillez sélectionner ou saisir un modèle dans la barre latérale pour commencer.")
    st.stop()

# Libération explicite de la RAM/VRAM lors d'un changement de modèle
if st.session_state.get("loaded_model_path") != selected_model_path:
    load_local_model.clear()
    clear_mlx_memory()
    st.session_state.loaded_model_path = selected_model_path

try:
    model, tokenizer, backend = load_local_model(selected_model_path)
except Exception as e:
    load_local_model.clear()
    clear_mlx_memory()
    st.session_state.loaded_model_path = ""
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
st.sidebar.caption(f"Moteur : **{backend} ({selected_model_path})**")
st.sidebar.caption("Mode : **Direct / Sans RAG**")

# ==========================================
# 3. CONSIGNE SYSTÈME (QUESTIONNEMENT SIMPLE)
# ==========================================

SYSTEM_PROMPT = """Tu es un sparring partner qui aide l'utilisateur à résoudre ses sujets uniquement par le questionnement.

RÈGLES :
1. Ne donne jamais de solution, de conseil ou de plan d'action.
2. Aide l'utilisateur à réfléchir en lui posant 1 à 2 questions courtes, ouvertes et pertinentes par réponse.
3. Tu peux proposer une piste ou une suggestion uniquement si l'utilisateur te le demande explicitement.
4. Échange d'égal à égal, avec curiosité et sobriété : pas de formules de politesse, pas de validation complaisante, pas de ton professoral, pas d'émojis.
5. Réponds uniquement en français."""

# ==========================================
# 4. INTERFACE CHAT DIRECTE
# ==========================================
st.title("💭 Sparring Partner")
st.caption(f"Modèle : **{selected_model_path}** (`{backend}`) | Mode : **Direct (Sans RAG)**")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Exposez un sujet ou une question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        chat_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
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

    st.session_state.messages.append({"role": "assistant", "content": response})
