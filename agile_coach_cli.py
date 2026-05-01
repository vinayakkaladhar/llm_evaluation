from langchain_community.chat_models import ChatOllama
from langchain_core.globals import set_debug
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
llm = ChatOllama(model="gemma:2b", temperature=0)

first_prompt_template = ChatPromptTemplate.from_messages(
    [
        "system", "you are an agile coach", "answer questions related to agile",
        MessagesPlaceholder(variable_name="chat_history"),
        "human", "{input}"
    ]

)
chain = first_prompt_template | llm
history_for_chain = ChatMessageHistory()

chain_with_history = RunnableWithMessageHistory(chain,
                                                lambda session_id: history_for_chain,
                                                input_messages_key="input",
                                                history_messages_key="chat_history")

print("Agile Guide")
while True:
    question = input("Enter the question:")
    if question:
        response = chain_with_history.invoke({"input": question}, {"configurable": {"session_id": "abc123"}})
        set_debug(True)
        print(response.content)
