import os
from langchain_community.chat_models import ChatOllama
import streamlit as st
from langchain_core.globals import set_debug
from langchain_core.prompts import PromptTemplate
llm = ChatOllama(model="mistral", temperature=0)
prompt_template = PromptTemplate(
    input_variables=["country"],
    template = """you are an expert in traditional cuisines you provide information about a specific dish from a specific country
       Answer the question: What is the traditional cuisine of {country}?"""

)
st.title("Cuisine Suggestor")
country = st.text_input("Enter the country: ")
response = llm.invoke(prompt_template.format(country=country))
set_debug(True)
st.write(response.content)