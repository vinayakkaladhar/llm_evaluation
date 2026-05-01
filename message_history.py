import streamlit as st
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

llm = ChatOpenAI()
chat_template = ChatPromptTemplate.from_messages([
        "system", "you are an agile coach", "answer questions related to agile",
        MessagesPlaceholder(variable_name="chat_history"),
        "human", "{input}"
    ])
history_for_chain = StreamlitChatMessageHistory()
chain = chat_template | llm
chain_with_history = RunnableWithMessageHistory(chain,
                                                lambda session_id: history_for_chain,
                                                input_messages_key="input",
                                                history_messages_key="chat_history")


st.title("Agile Guide")
input = st.text_input("Enter your message here")
response = chain_with_history.invoke({"input":input}, {"configurable":{"session_id":"abc123"}})
st.write(response.content)
st.write("HISTORY")
st.write(history_for_chain)