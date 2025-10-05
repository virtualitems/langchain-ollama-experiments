"""
langchain + ollama
"""

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama
from langchain.agents import create_tool_calling_agent, AgentExecutor

# Mathematical tools
@tool
def add(x: float, y: float) -> float:
    """Add 'x' and 'y'."""
    return x + y

@tool
def multiply(x: float, y: float) -> float:
    """Multiply 'x' and 'y'."""
    return x * y

@tool
def exponentiate(x: float, y: float) -> float:
    """Raise 'x' to the power of 'y'."""
    return x ** y

@tool
def subtract(x: float, y: float) -> float:
    """Subtract 'y' from 'x'."""
    return x - y

@tool
def divide(x: float, y: float) -> float:
    """Divide 'x' by 'y'."""
    if y == 0:
        return float('inf')
    return x / y

# LLM
llm = ChatOllama(
    model='llama3.1',
    temperature=0.0,
)

# Prompt for agent with tools
prompt = ChatPromptTemplate.from_messages([
    ('system', 'You are a helpful mathematical assistant called Zeta. You can perform calculations using the available tools.'),
    MessagesPlaceholder('history'),
    ('human', '{input}'),
    ('placeholder', '{agent_scratchpad}'),
])

# Create tools list
tools = [add, subtract, multiply, divide, exponentiate]

# Create the agent
agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

# Create agent executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)

# Session-based chat history store
_store = {}

def get_session_history(session_id: str) -> ChatMessageHistory:
    print(f'Getting history for session_id: {session_id}')
    if session_id not in _store:
        _store[session_id] = ChatMessageHistory()
    return _store[session_id]

# Create runnable with message history
agent_with_memory = RunnableWithMessageHistory(
    agent_executor,
    get_session_history=get_session_history,
    input_messages_key='input',
    history_messages_key='history',
)

# Configuration for session
config = {
    'configurable': {
        'session_id': 'math_session'
    }
}

if __name__ == '__main__':
    print('=== Mathematical Agent with Runnable Pattern ===\n')

    # Example 1: Basic calculation
    print('1. Basic multiplication:')
    response1 = agent_with_memory.invoke(
        {'input': 'What is 7 multiplied by 9?'},
        config=config
    )
    print('Response:', response1['output'])
    print()

    # Example 2: Division
    print('2. Division:')
    response2 = agent_with_memory.invoke(
        {'input': 'What is 84 divided by 12?'},
        config=config
    )
    print('Response:', response2['output'])
    print()

    # Example 3: Multi-step calculation
    print('3. Multi-step calculation:')
    response3 = agent_with_memory.invoke(
        {'input': 'What is 5 times 3, then add 7 to that result?'},
        config=config
    )
    print('Response:', response3['output'])
    print()

    # Example 4: Exponentiation
    print('4. Exponentiation:')
    response4 = agent_with_memory.invoke(
        {'input': 'What is 2 to the power of 8?'},
        config=config
    )
    print('Response:', response4['output'])
    print()

    # Example 5: Testing conversation memory
    print('5. Testing conversation memory:')
    response5 = agent_with_memory.invoke(
        {'input': 'What was the result of the first calculation we did?'},
        config=config
    )
    print('Response:', response5['output'])
    print()

    # Show conversation history
    print('=== Conversation History ===')
    history = get_session_history('math_session')
    for i, message in enumerate(history.messages):
        role = 'Human' if message.type == 'human' else 'Assistant'
        print(f'{i+1}. {role}: {message.content}')
