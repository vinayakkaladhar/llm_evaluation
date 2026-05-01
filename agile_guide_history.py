import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_core.globals import set_debug
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory, StreamlitChatMessageHistory

llm = ChatOllama(model="gemma:2b", temperature=0)

first_prompt_template = ChatPromptTemplate.from_messages(
    [
        "system", "you are an agile coach", "answer questions related to agile",
        MessagesPlaceholder(variable_name="chat_history"),
        "human", "{input}"
    ]

)
chain = first_prompt_template | llm
history_for_chain = StreamlitChatMessageHistory()

chain_with_history = RunnableWithMessageHistory(chain,
                                                lambda session_id: history_for_chain,
                                                input_messages_key="input",
                                                history_messages_key="chat_history")
set_debug(True)


st.title("Agile Guide")
input = st.text_input("Enter the question: ")


response = chain_with_history.invoke({"input":input}, {"configurable":{"session_id":"abc123"}})
set_debug(True)
st.title("Agile Guide")
st.write(response.content)
st.write("HISTORY")
st.write(history_for_chain)