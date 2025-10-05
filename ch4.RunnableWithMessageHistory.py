"""
langchain + ollama
"""

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama
from langchain.prompts import HumanMessagePromptTemplate, SystemMessagePromptTemplate

# LLM
llm = ChatOllama(
    model='mistral:7b',
    temperature=0.7,
    num_predict=100,
)

# Prompt
prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template('You are a helpful assistant called Zeta.'),
    MessagesPlaceholder('history'),
    HumanMessagePromptTemplate.from_template('{query}'),
])

# LCEL chain
chain = prompt | llm

# Session-based chat history
_store = {}

def get_session_history(session_id: str) -> ChatMessageHistory:
    print(f'Getting history for session_id: {session_id}')
    if session_id not in _store:
        _store[session_id] = ChatMessageHistory()
    return _store[session_id]

chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history=get_session_history,
    input_messages_key='query',
    history_messages_key='history',
)

config = {
    'configurable': {
        'session_id': 'default'
    }
}

resp1 = chain_with_memory.invoke(
    {'query': 'What color is the sky? Short answer.'},
    config=config, # inject session_id
)

print('llm response 1:\n', resp1.content)

resp2 = chain_with_memory.invoke(
    {'query': 'What was my first question? Return it verbatim.'},
    config=config, # inject session_id
)

print('llm response 2:\n', resp2.content)
print('memory:\n', [item.content for item in get_session_history('default').messages])
