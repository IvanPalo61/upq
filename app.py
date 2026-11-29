
# app.py - Interfaz grafica del chatbot UPQ

import streamlit as st

from motor_chatbot import (
    responder,
    crear_contexto,
    limpiar_contexto
)


# ==========================================
# CONFIGURACION DE LA PAGINA
# ==========================================

st.set_page_config(
    page_title="Chatbot UPQ",
    page_icon="🎓"
)

st.title("🎓 Chatbot Oficial UPQ")

st.caption(
    "Asistente virtual para información oficial "
    "de la Universidad Politécnica de Querétaro"
)


# ==========================================
# INICIALIZAR HISTORIAL
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ==========================================
# INICIALIZAR MEMORIA DE CONTEXTO
# ==========================================

if "contexto" not in st.session_state:

    st.session_state.contexto = crear_contexto()


# ==========================================
# LIMPIAR CONVERSACION
# ==========================================

if st.button("Limpiar conversación"):

    # Eliminar mensajes de la interfaz
    st.session_state.messages = []

    # Eliminar memoria del chatbot
    limpiar_contexto(
        st.session_state.contexto
    )

    st.rerun()


# ==========================================
# MOSTRAR HISTORIAL DE MENSAJES
# ==========================================

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):

        st.write(msg["content"])

        if "extra" in msg:

            st.caption(msg["extra"])


# ==========================================
# ENTRADA DEL USUARIO
# ==========================================

prompt = st.chat_input(
    "Escribe tu pregunta..."
)


# ==========================================
# PROCESAR PREGUNTA
# ==========================================

if prompt:

    # Guardar mensaje del usuario
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    # Ejecutar motor utilizando el contexto
    # correspondiente a la sesion del usuario
    resultado = responder(
        prompt,
        contexto=st.session_state.contexto
    )

    respuesta = resultado["respuesta"]


    # ======================================
    # INFORMACION DE CLASIFICACION
    # ======================================

    if resultado["fallback"]:

        extra = (
            f"Fallback activado | "
            f"Confianza: {resultado['confianza']:.2f}"
        )

    else:

        extra = (
            f"Intención: {resultado['intencion']} | "
            f"Confianza: {resultado['confianza']:.2f}"
        )

        # Indicar si se utilizo el contexto
        if resultado.get("contexto", False):

            extra += " | Contexto utilizado"


    # ======================================
    # GUARDAR RESPUESTA DEL CHATBOT
    # ======================================

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": respuesta,
            "extra": extra
        }
    )

    st.rerun()
