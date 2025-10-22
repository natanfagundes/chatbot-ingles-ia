import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch

st.set_page_config(page_title="Chatbot IA Grátis", page_icon="🤖")
st.title("🤖 Chatbot -  Treinando Inglês")

# Inicializa sessão de histórico
if "history" not in st.session_state:
    st.session_state.history = []

# Carrega modelo e tokenizer
try:
    model_name = "facebook/blenderbot-400M-distill"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
except Exception as e:
    st.error(f"Erro ao carregar o modelo: {str(e)}")
    st.stop()

# Entrada do usuário
user_input = st.text_input("Você:", placeholder="Digite algo e pressione Enter...")

if user_input:
    try:
        # Tokeniza a entrada
        inputs = tokenizer(user_input, return_tensors="pt")
        # Gera resposta
        outputs = model.generate(**inputs, max_new_tokens=100)
        bot_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Adiciona ao histórico
        st.session_state.history.append(("Você", user_input))
        st.session_state.history.append(("Bot", bot_text))
    except Exception as e:
        st.error(f"Erro ao gerar resposta: {str(e)}")

# Mostra histórico
for speaker, text in st.session_state.history:
    if speaker == "Você":
        st.markdown(f"**🧑 {speaker}:** {text}")
    else:
        st.markdown(f"**🤖 {speaker}:** {text}")

# Botão limpar
if st.button("🗑️ Limpar conversa"):
    st.session_state.history = []
    st.rerun()