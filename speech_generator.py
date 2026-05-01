import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_core.globals import set_debug
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_openai import ChatOpenAI

llm1 = ChatOpenAI(model="gpt-4", temperature=0)
llm2 = ChatOllama(model="mistral", temperature=0)
first_prompt_template = PromptTemplate(
    input_variables=["topic"],
    template = """you are an experienced speech writer. you need to craft an impactful title for a speech on the following topic:{topic}
    Answer exactly with one title."""

)
speech_prompt_template = PromptTemplate(
    input_variables=["title", "emotion"],
    template = """you need to write a powerful {emotion} speech of 350 words for the following title:{title}
    Give the response as json with key topic, emotion and speech"""

)

st.title("Speech generator")
topic = st.text_input("Enter the topic: ")
emotion = st.text_input("Enter the emotion: ")

first_chain = first_prompt_template | llm1 | StrOutputParser() | (lambda title: (st.write(title), title)[1])
second_chain = speech_prompt_template | llm2 | JsonOutputParser()
final_chain = first_chain | (lambda title:{"title": title, "emotion": emotion})| second_chain

response = final_chain.invoke({"topic":topic})
set_debug(True)
st.write(response["speech"])