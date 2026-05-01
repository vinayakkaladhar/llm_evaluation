import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_core.globals import set_debug
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_openai import ChatOpenAI

llm = ChatOllama(model="gemma:2b", temperature=0)

first_prompt_template = ChatPromptTemplate.from_messages(
    [
        "system", "you are an agile coach", "answer questions related to agile"
        "human", "{input}"
    ]

)

st.title("Agile Guide")
input = st.text_input("Enter the question: ")
chain = first_prompt_template | llm
response = chain.invoke({"input":input})
set_debug(True)
st.write(response.content)