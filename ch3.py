"""
langchain + ollama
"""

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain.prompts import HumanMessagePromptTemplate
from langchain.prompts import SystemMessagePromptTemplate

class PrintMiddleware(BaseCallbackHandler):

    def on_chain_start(self, serialized, inputs, **kwargs):
        line = '\n==========\n'
        print(line, 'IN:\n', inputs, line)

    def on_chain_end(self, outputs, **kwargs):
        line = '\n==========\n'
        print(line, 'OUT:\n', outputs, line)

prompt = '''
Answer the user's query based on the context below.
If you cannot answer the question using the
provided information answer with "I don't know".

Context: {context}
'''

prompt_template = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(prompt),
    HumanMessagePromptTemplate.from_template('{query}'),
])

llm = ChatOllama(
    model='mistral:7b',
    temperature=0.7,
)

# print(prompt_template.input_variables)

# print(prompt_template.messages)

def print_and_pass(data):
    line = '\n----------\n'
    print(line, data, line)
    return data

pipeline = (
    {
        'query': lambda x: x['query'],
        'context': lambda x: x['context']
    }
    | prompt_template
    # | RunnableLambda(print_and_pass)
    | llm
)
# ).with_config(callbacks=[PrintMiddleware()])

response = pipeline.invoke({
    'context': 'The sky is blue.',
    'query': 'What color is the sky? Answer with one word.',
})

print(response.content)
