from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.globals import set_debug
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
from langchain_openai import OpenAIEmbeddings
import numpy as np

embed = OpenAIEmbeddings()
embed2 = OllamaEmbeddings(model="gemma:2b")
text1= input("Enter the text1: ")
text2 = input("Enter the text2: ")
response1 = embed2.embed_query(text1)
response2 = embed2.embed_query(text1)
print(np.dot(response1, response2)*100,'%')