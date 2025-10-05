"""
langchain + ollama
"""

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama
from langchain.prompts import HumanMessagePromptTemplate, SystemMessagePromptTemplate
from langchain.memory import ConversationSummaryMemory
from langchain.chains import ConversationChain

import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# LLM
llm = ChatOllama(
    model='mistral:7b',
    temperature=0.7,
    num_predict=100,
)

# Memory
memory = ConversationSummaryMemory(llm=llm)

# Chain
chain = ConversationChain(
    llm=llm,
    memory = memory,
    verbose=True
)

chain.invoke({'input': 'hello there my name is James'})
chain.invoke({'input': 'I am researching the different types of conversational memory.'})
chain.invoke({'input': 'I have been looking at ConversationBufferMemory and ConversationBufferWindowMemory.'})
chain.invoke({'input': 'Buffer memory just stores the entire conversation'})
chain.invoke({'input': 'Buffer window memory stores the last k messages, dropping the rest.'})

llm_response = chain.invoke({'input': 'What is my name again?'})

print(f'summary:\n{llm_response["history"]}')

print(f'llm response:\n{llm_response["response"]}')
