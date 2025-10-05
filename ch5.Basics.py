from langchain_core.tools import tool
import json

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
    """Subtract 'x' from 'y'."""
    return y - x

if __name__ == '__main__':
    print(f'{add.name=}')
    print(f'{add.description=}')
    print()

    print('add.args_schema.model_json_schema():')
    print(add.args_schema.model_json_schema())
    print()

    print('exponentiate.args_schema.model_json_schema():')
    print(exponentiate.args_schema.model_json_schema())
    print()

    llm_output_string = '{"x": 5, "y": 2}'
    llm_output_dict = json.loads(llm_output_string)
    print(f'LLM output dict: {llm_output_dict}')

    result = exponentiate.func(**llm_output_dict)
    print(f'Exponentiate result: {result}')
