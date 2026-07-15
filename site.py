import streamlit as st
import tempfile
import os
from langchain_classic.memory import ConversationBufferMemory
from class2 import create_agent1_executor, create_agent2_executor

st.set_page_config(page_title="Ассистент для водителей", layout="wide")

if 'last_audio_path' not in st.session_state:
    st.session_state.last_audio_path = None
if 'legal_messages' not in st.session_state:
    st.session_state.legal_messages = []

if 'memory' not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="output"
    )
agent1_executor = create_agent1_executor(memory=st.session_state.memory)
agent2_executor = create_agent2_executor()

with st.container():
    st.title("Ассистент по проверке водителей грузового транспорта")
    mode = st.radio("Выберите способ ввода:", ["Текстовый ввод", "Голосовое сообщение"])

    if mode == "Текстовый ввод":
        user_input = st.text_area("Введите данные водителя:",
                                  placeholder="Ваш возраст, наличие прав, водительский стаж")
        st.session_state.last_audio_path = None

        if st.button("Проверить", type="primary", key="ass1_text"):
            with st.spinner("Проверяю данные..."):
                response = agent2_executor.invoke({"input": user_input})
                st.success(response["output"])

    else:
        uploaded_file = st.file_uploader("Загрузите аудиофайл (.wav)", type=["wav"])
        if uploaded_file is not None:
            st.audio(uploaded_file, format="audio/wav")
            if st.button("Проверить", type="primary", key="ass1_audio"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name

                with st.spinner("Распознаю речь и проверяю данные..."):
                    response = agent2_executor.invoke({
                      "input": f"Проверь водителя по аудиофайлу: {tmp_path}"
                    })
                    st.session_state.last_audio_path = "D:/diskC/ii/drivers_assistant/files/output.wav"

                os.unlink(tmp_path)

    if st.session_state.last_audio_path and os.path.exists(st.session_state.last_audio_path):
        st.write("Аудио-ответ ассистента:")
        st.audio(st.session_state.last_audio_path, format="audio/wav")

st.divider()

with st.container():
    st.title("Юридическая консультация")
    st.write("Задайте вопрос о законах и правилах для водителей грузового транспорта")

    if len(st.session_state.legal_messages) != 0:
        if st.button("Очистить чат"):
            st.session_state.legal_messages = []
            st.rerun()

        for msg in st.session_state.legal_messages:
            if msg["role"] == "user":
                st.write(f"**Вы**: {msg['content']}")
            else:
                st.write(f"**Юрист**: {msg['content']}")


    question = st.chat_input("Что вас интересует?")
    if question:
        st.session_state.legal_messages.append({"role": "user", "content": question})
        with st.spinner("Ищу ответ в законах..."):
            response = agent1_executor.invoke({"input": question})
            answer = response["output"]
            st.session_state.legal_messages.append({"role": "assistant", "content": answer})
            st.rerun()