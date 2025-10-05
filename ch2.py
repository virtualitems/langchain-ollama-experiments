"""
langsmith example
"""

import logging
import os
import random
import time

from langsmith import traceable
from tqdm.auto import tqdm

os.environ['LANGSMITH_TRACING'] = 'true'
os.environ['LANGSMITH_API_KEY'] = '<your-api-key>'

logging.basicConfig(level=logging.INFO)
logging.getLogger('langsmith').setLevel(logging.DEBUG)

@traceable
def generate_random_number():
    return random.randint(0, 100)

@traceable
def generate_string_delay(input_str: str):
    number = random.randint(1, 5)
    time.sleep(number)
    return f'{input_str} ({number})'

@traceable
def random_error():
    number = random.randint(0, 1)
    if number == 0:
        raise ValueError('Random error')
    else:
        return 'No error'


for _ in tqdm(range(10)):
    generate_random_number()
    generate_string_delay('Hello')
    try:
        random_error()
    except ValueError:
        pass
