import os
import re
from dotenv import load_dotenv
from langchain_gigachat import GigaChat
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from langchain_core.prompts import PromptTemplate
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import tool
import requests
import uuid
import string
from langchain_community.retrievers import BM25Retriever
from datetime import datetime
from langchain_classic.memory import ConversationBufferMemory
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv(dotenv_path="D:/diskC/ii/drivers_assistant/key.env")
GigaChatKey = os.getenv("GIGACHAT_API_KEY")

llm = GigaChat(
    credentials=GigaChatKey,
    scope="GIGACHAT_API_PERS",
    model="GigaChat",
    temperature=0.7,         # отвечает за креативность ответов
    verify_ssl_certs=False,  # отключает проверку наличия сертификатов НУЦ Минцифры
    max_tokens=1000,         # ограничивает максимальную длину ответа
)

rq_uid = str(uuid.uuid4()) # уникальный идентификатор запроса
url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
load_dotenv(dotenv_path="D:/diskC/ii/drivers_assistant/salut.env")
auth_token = os.getenv("SALUT")
headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "RqUID": rq_uid,
        "Authorization": f"Basic {auth_token}"
}
payload = {"scope": "SALUTE_SPEECH_PERS"}
salute_token = ""
try:
    response = requests.post(url, headers=headers, data=payload, verify=False) # response
    if response.status_code == 200:
        salute_token = response.json()['access_token'] # извлекает токен из json ответа
except requests.RequestException as e:
    print(f"Ошибка с получением токена для Salute Speech: {e}")

files = []
pdf_reader = PdfReader("D:/diskC/ii/drivers_assistant/files/196-fz.pdf")
for page_num, page in enumerate(pdf_reader.pages, start=1):
    doc = Document(  # объект который понимает langchain
        page_content=page.extract_text(), # извлекает текст со страницы
        metadata={"source": "196-fz.pdf", "page": page_num}
    )
    files.append(doc)
with open("D:/diskC/ii/drivers_assistant/files/st328tk.txt", "r", encoding="utf-8") as f:
    text = f.read()
files.append(Document(page_content=text, metadata={"source": "st328tk.txt"}))
with open("D:/diskC/ii/drivers_assistant/files/287.txt", "r", encoding="utf-8") as f:
    text = f.read()
files.append(Document(page_content=text, metadata={"source": "287.txt"}))

text_splitter = RecursiveCharacterTextSplitter(separators=["\n\n", "\n"],
                                               chunk_size=500, chunk_overlap=100)
split_docs = text_splitter.split_documents(files)

df = pd.read_csv("D:/diskC/ii/drivers_assistant/files/drivergits.csv")
X = df[["experience", "age", "license"]] # двумерная таблица
y = df["result"] # список

model = DecisionTreeClassifier(max_depth=3, random_state=42) # глубиной три
model.fit(X, y)

def predict(experience, age, license):
    input_df = pd.DataFrame(
        [[experience, age, license]],
        columns=["experience", "age", "license"]
    )
    prediction = model.predict(input_df)
    return prediction[0]

@tool
def audio_to_text(input: str) -> str:
    """Преобразует голосовое сообщение в текст"""
    if ".wav" in input:
        audio_path = re.search(r'([A-Za-z]:[^\s]+\.wav)', input).group(1)

        url_audio = "https://smartspeech.sber.ru/rest/v1/speech:recognize"
        headers = {
            "Authorization": f"Bearer {salute_token}",
            "Content-Type": "audio/x-pcm;bit=16;rate=16000"
        }
        with open(audio_path, "rb") as audio_file:
            audio_data = audio_file.read()
        response = requests.post(url_audio, headers=headers, data=audio_data, verify=False)
        if response.status_code == 200:
            result = response.json()
            return result['result'] # извлекает текст из json объекта
        else:
            return "Не удалось распознать текст"

@tool
def driver_check(text: str) -> str:
    """Проверяет водителя по тексту (голос или ввод с клавиатуры)"""

    age_match = re.search(r'(\d+)\s*(?:лет|год|года)', text)
    age = int(age_match.group(1)) if age_match else 0

    has_license = 1 if re.search(
        r'(?:права|удостоверение|категория).{0,20}(?:есть|имеются|категории)', text, re.IGNORECASE) else 0

    exp_match = re.search(r'(?:стаж|стажа|стаж вождения)\D*(\d+)\D*(?:лет|год|года)', text, re.IGNORECASE)
    if exp_match:
        experience = int(exp_match.group(1))
    else:
        year_match = re.search(r'(\d{4})\s*год', text, re.IGNORECASE)
        current_year = datetime.now().year
        experience = (current_year - int(year_match.group(1))) \
            if (current_year >= int(year_match.group(1)) > 1950) else 0

    if age == 0 or experience == 0:
        return "Не удалось определить возраст или стаж. Пожалуйста, укажите их явно."

    result = predict(experience, age, has_license)
    return f"Результат проверки: {'Допущен' if result == 1 else 'Не допущен'}"

@tool
def text_to_audio(text: str) -> str:
    """Преобразует текст в голосовое сообщение и сохраняет в output.wav"""
    url = "https://smartspeech.sber.ru/rest/v1/text:synthesize"
    headers = {
        "Authorization": f"Bearer {salute_token}",
        "Content-Type": "application/text"
    }
    params = {
        "format": 'wav16',
        "voice": 'Bys_24000'
    }
    response_sint = requests.post(url, headers=headers, params=params,
                                  data=text.encode("utf-8"), verify=False) # преобразует текст в байты для отправки
    if response_sint.status_code == 200:
        output_path = "D:/diskC/ii/drivers_assistant/files/output.wav"
        with open(output_path, 'wb') as f:
            f.write(response_sint.content) # сохраняет аудиофайл от апи в файл
            return output_path
    else:
        return "Не удалось синтезировать аудио"

# превращает текст в список слов, по которым ретривер ищет совпадения с запросом
def tokenize(s):
    return s.lower().translate(str.maketrans("", "", string.punctuation)).split(" ")

bm25_retriever = BM25Retriever.from_documents(
    documents=split_docs,
    preprocess_func=tokenize,
    k=5,
)
@tool
def answer_the_question(query: str) -> str:
    """Отвечает на вопросы, используя информацию из законов"""
    docs_retriver = bm25_retriever.invoke(query)  # ищем среди чангов наиболее подходящие
    context = "\n\n".join([doc.page_content for doc in docs_retriver]) # склеиваем тексты всех чангов

    # шаблон, в который подставятся найденные чанги и вопрос пользователя
    prompt_template = PromptTemplate.from_template(
        f"""Ответь на вопрос пользователя. Используй при этом только информацию из контекста.
        Если в контексте нет информации для ответа, сообщи об этом пользователю.
        Контекст: {context}
        Вопрос {query}
        Ответ:""")

    rag_chain = prompt_template | llm  # Langchain RAG
    text = rag_chain.invoke({"context": context, "query": query}).content

    format_chain = PromptTemplate.from_template(f"Саммаризируй ответ: {text}") | llm  # Langchain Summary
    res_format = format_chain.invoke({"text": text}).content

    return res_format

def create_agent1_executor(memory):
    agent1_prompt = ChatPromptTemplate.from_messages([
        ("system",
         """Ты юрист по транспортному праву. Отвечай на вопросы о законах для водителей. 
         Используй информацию из законов. Если не знаешь ответ — скажи об этом."""),
        ("placeholder", "{chat_history}"),      # история диалога
        ("human", "{input}"),                   # сообщение пользователя
        ("placeholder", "{agent_scratchpad}"),  # черновик агента для записи промежуточных рассуждений
    ])
    agent1 = create_tool_calling_agent(llm, [answer_the_question], agent1_prompt)
    agent1_executor = AgentExecutor(agent=agent1, tools=[answer_the_question], verbose=True, memory=memory)
    return agent1_executor

def create_agent2_executor():
    agent2_tools = [audio_to_text, driver_check, text_to_audio]
    agent2_prompt = ChatPromptTemplate.from_messages([
        ("system", """Ты диспетчер автопарка. Твоя задача — проверять водителей.
        Твой алгоритм:
        1. Если передали аудиофайл: audio_to_text -> driver_check (выводи результат) -> text_to_audio.
        2. Если передали текстовый запрос, используй только driver_check 
            и в ответе выведи только допуск/недопуск и объяснение почему."""),
        ("human", "{input}"),                   # сообщение пользователя
        ("placeholder", "{agent_scratchpad}"),  # черновик агента для записи промежуточных рассуждений
    ])
    agent2 = create_tool_calling_agent(llm, agent2_tools, agent2_prompt)
    agent2_executor = AgentExecutor(agent=agent2, tools=agent2_tools, verbose=True)
    return agent2_executor

# if __name__ == "__main__":

    # print(predict(5,40, 1))
#     # print("\n=== Тест агента-юриста ===")
#     # res1 = agent1_executor.invoke({"input": "Может ли компания допустить водителя с 1 годом стажа к перевозке опасных грузов?"})
#     # print(f"Ответ: {res1['output']}\n")

# Можно ли управлять грузовиком с прицепом с категорией C?
# Какие дополнительные требования предъявляются к водителям, перевозящим опасные грузы?

#
#     # print("=== Тест агента-диспетчера ===")
#     # res2 = agent2_executor.invoke({"input": "Мне 32 года, права категории B и C, стаж вождения 7 лет."})
#     # print(f"Ответ: {res2['output']}")
#
    # test_audio_path = "D:/diskC/ii/drivers_assistant/files/audio1.wav"
    # res3 = agent2_executor.invoke({"input": f"Проверь водителя по аудиофайлу: {test_audio_path}"})
    # print(f"Ответ: {res3['output']}\n")


