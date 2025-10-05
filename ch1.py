"""
langchain + ollama
"""
import logging

from article import article
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain.prompts import HumanMessagePromptTemplate
from langchain.prompts import SystemMessagePromptTemplate
from pydantic import BaseModel
from pydantic import Field

class ArticleProposal(BaseModel):
    reason: str = Field(description='The reason to write and publish the article')
    title: str = Field(description='The title of the article')
    summary: str = Field(description='The summary of the article')

logging.basicConfig(level=logging.DEBUG)

LLM_MODEL = 'mistral:7b'
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 1024

llm = ChatOllama(model=LLM_MODEL, temperature=LLM_TEMPERATURE, max_new_tokens=LLM_MAX_TOKENS)

system_prompt = SystemMessagePromptTemplate.from_template(
    'You are an AI assistant that helps generate article titles.'
)

user_prompt = HumanMessagePromptTemplate.from_template(
    '''
    You are tasked with creating a name for a article.
    The article is here for you to examine {article}

    The name should be based of the context of the article.
    Be creative, but make sure the names are clear, catchy,
    and relevant to the theme of the article.

    Only output the article name, no other explanation or
    text can be provided.
    '''
    , input_variables=['article']
)

first_prompt = ChatPromptTemplate.from_messages([system_prompt, user_prompt])

# print(user_prompt.format(article='TEST STRING'))

# print(first_prompt.format(article="TEST STRING"))

# <class 'langchain_core.runnables.base.RunnableSequence'>
chain_one = (
      {'article': lambda x: x['article']} # x: <class 'dict'>
    | first_prompt
    | llm
    | {'article_title': lambda x: x.content} # x: <class 'langchain_core.messages.ai.AIMessage'>
)

# <class 'dict'>
article_title_message = chain_one.invoke({'article': article})

second_user_prompt = HumanMessagePromptTemplate.from_template(
    '''
    You are tasked with creating a description for
    the article. The article is here for you to examine:

    ---

    {article}

    ---

    Here is the article title '{article_title}'.

    Output the SEO friendly article description. Do not output
    anything other than the description.'''
    , input_variables=['article', 'article_title']
)

second_prompt = ChatPromptTemplate.from_messages([
    system_prompt,
    second_user_prompt
])

chain_two = (
    {
        'article': lambda x: x['article'],
        'article_title': lambda x: x['article_title']
    }
    | second_prompt
    | llm
    | {'summary': lambda x: x.content}
)

# <class 'dict'>
article_summary_message = chain_two.invoke({
    'article': article,
    'article_title': article_title_message['article_title']
})


third_user_prompt = HumanMessagePromptTemplate.from_template(
    '''
    You are tasked with creating the article proposal.
    The article is here for you to examine:

    ---

    {article}

    ---

    This is the article proposed title:

    {article_title}

    ---

    This is the article proposed summary:

    {article_summary}

    ---
    '''
    , input_variables=['article', 'article_title', 'article_summary']
)


third_prompt = ChatPromptTemplate.from_messages([
    system_prompt,
    third_user_prompt
])

structured_llm = ChatOllama(model='mistral:7b', temperature=0.3).with_structured_output(ArticleProposal)

chain_three = (
    {
        'article': lambda x: x['article'],
        'article_title': lambda x: x['article_title'],
        'article_summary': lambda x: x['article_summary']
    }
    | third_prompt
    | structured_llm
    |
    {
        'reason': lambda x: x.reason,
        'title': lambda x: x.title,
        'summary': lambda x: x.summary,
    }
)

# <class 'dict'>
article_proposal = chain_three.invoke({
    'article': article,
    'article_title': article_title_message['article_title'],
    'article_summary': article_summary_message['summary']
})

print(article_proposal)
