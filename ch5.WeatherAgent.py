import os
import requests
from getpass import getpass
from datetime import datetime
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_ollama import ChatOllama
from langchain.agents import create_react_agent, AgentExecutor

@tool
def get_location_from_ip():
    """Get the geographical location based on the IP address."""
    try:
        response = requests.get('https://ipinfo.io/json')
        data = response.json()
        if 'loc' in data:
            latitude, longitude = data['loc'].split(',')
            data = (
                f'Latitude: {latitude},\n'
                f'Longitude: {longitude},\n'
                f'City: {data.get("city", "N/A")},\n'
                f'Country: {data.get("country", "N/A")}'
            )
            return data
        else:
            return 'Location could not be determined.'
    except Exception as e:
        return f'Error occurred: {e}'

@tool
def get_current_datetime() -> str:
    """Return the current date and time."""
    # the data must be:
    # >>> datetime.datetime.now()
    # <<< datetime.datetime(2025, 10, 5, 8, 38, 30, 932947)
    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"DEBUG: get_current_datetime() returning: {current_time}")
    return current_time

@tool
def search_web(query: str) -> str:
    """Search the web for information using Serper API."""
    try:
        api_key = os.getenv('SERPAPI_API_KEY')  # Using same env var for consistency
        if not api_key:
            return "API key not found"

        url = f"https://google.serper.dev/search?q={query}&apiKey={api_key}"
        response = requests.get(url)
        data = response.json()

        if 'error' in data:
            return f"Search error: {data['error']}"

        # Extract useful information from the search results (Serper API format)
        results = []
        if 'organic' in data:
            for result in data['organic'][:3]:  # Get top 3 results
                title = result.get('title', 'No title')
                snippet = result.get('snippet', 'No snippet')
                results.append(f"{title}: {snippet}")

        return "\n".join(results) if results else "No results found"

    except Exception as e:
        return f"Error during search: {e}"

# Set SerpAPI key
serpapi_key = os.getenv('SERPAPI_API_KEY')
print(f"DEBUG: SERPAPI_API_KEY from environment: {serpapi_key}")
os.environ['SERPAPI_API_KEY'] = serpapi_key or getpass('Enter your SerpAPI API key: ')
print(f"DEBUG: Final SERPAPI_API_KEY: {os.environ.get('SERPAPI_API_KEY')}")

llm = ChatOllama(
    model='llama3.1',
    temperature=0.0,
)

prompt = ChatPromptTemplate.from_messages([
    ('system', '''You are a helpful assistant that can use tools to answer questions. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!'''),
    MessagesPlaceholder('history'),
    ('human', 'Question: {input}\nThought: {agent_scratchpad}')
])

tools = [get_current_datetime, get_location_from_ip, search_web]

agent = create_react_agent(
    llm=llm, tools=tools, prompt=prompt
)

agent_executor = AgentExecutor(
    agent=agent, tools=tools, verbose=True, handle_parsing_errors=True
)

# Session-based chat history
_store = {}

def get_session_history(session_id: str) -> ChatMessageHistory:
    print(f'Getting history for session_id: {session_id}')
    if session_id not in _store:
        _store[session_id] = ChatMessageHistory()
    return _store[session_id]

agent_with_memory = RunnableWithMessageHistory(
    agent_executor,
    get_session_history=get_session_history,
    input_messages_key='input',
    history_messages_key='history',
)

if __name__ == '__main__':
    config = {
        'configurable': {
            'session_id': 'weather_session'
        }
    }

    out = agent_with_memory.invoke({
        'input': (
            'What is the date and time right now? '
            'How is the weather where I am? Please give me degrees in Celsius'
        )
    }, config=config)

    print('Weather Agent Response:')
    print(out['output'])
