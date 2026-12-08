from .models import Prompt, FunctionDefinition, OutputCall
from llm_sdk import Small_LLM_Model
import numpy as np


def masked_argmax(
        model: Small_LLM_Model,
        current_ids: list[int],
        allowed_ids: set[int]) -> int:
    """return the highest scored token for the next step"""
    logits = model.get_logits_from_input_ids(current_ids)
    arr = np.array(logits)
    masked = np.full(len(arr), -np.inf)
    allowed_arr = np.array(sorted(allowed_ids))
    masked[allowed_arr] = arr[allowed_arr]
    return int(np.argmax(masked))


def choose_name(
        model: Small_LLM_Model,
        current_ids: list[int],
        seqs: dict[str, list[int]]) -> str:
    """generate the function name, according to the name values
    limited to those names"""
    generated: list[int] = []
    while True:
        length = len(generated)
        allowed = {
            seq[length]
            for seq in seqs.values()
            if seq[:length] == generated and len(seq) > length
        }
        if not allowed:
            break
        next_id = masked_argmax(model, current_ids, allowed)
        generated.append(next_id)
        current_ids.append(next_id)
    return next(name for name, seq in seqs.items() if seq == generated)


def generate_number(
        model: Small_LLM_Model,
        current_ids: list[int]) -> float:
    """generate a numeric value and return it as a float"""
    allowed = set(range(15, 25)) | {13}
    stops = {11, 92, 220}
    collected: list[int] = []
    for _ in range(12):
        next_id = masked_argmax(model, current_ids, allowed | stops)
        if next_id in stops:
            break
        current_ids.append(next_id)
        collected.append(next_id)
    return float(model.decode(collected))


def generate_string(
        model: Small_LLM_Model,
        current_ids: list[int]) -> str:
    """generate a string value, it stops with quotes"""
    allowed = set(range(151643))
    collected: list[int] = []
    for _ in range(50):
        next_id = masked_argmax(model, current_ids, allowed)
        collected.append(next_id)
        text = model.decode(collected)
        if '"' in text:
            return str(text.split('"', 1)[0])
        current_ids.append(next_id)
    return str(model.decode(collected))

def generate_integer(
        model: Small_LLM_Model,
        current_ids: list[int]) -> int:
    """Constrained-generate an integer value."""
    allowed = set(range(15, 25))        # digits only, no '.'
    stops = {11, 92, 220}
    collected: list[int] = []
    for _ in range(12):
        next_id = masked_argmax(model, current_ids, allowed | stops)
        if next_id in stops:
            break
        current_ids.append(next_id)
        collected.append(next_id)
    return int(model.decode(collected))


def pipeline_cog(
        prompt: Prompt,
        functions: list[FunctionDefinition],
        model: Small_LLM_Model,
        seqs: dict[str, list[int]]) -> OutputCall:
    """translate a prompt into a valid structured function call"""
    text = "Available functions:\n"
    for f in functions:
        text += f"- {f.name}: {f.description}\n"
    text += f"\nUser request: {prompt.prompt}\nFunction to call: "
    name_ctx = model.encode(text)[0].tolist()
    name = choose_name(model, name_ctx, seqs)
    func = next(f for f in functions if f.name == name)
    params: dict[str, float | str] = {}
    skeleton = f'{prompt.prompt}\n{{"name": "{name}", "parameters": {{'
    for pname, spec in func.parameters.items():
        skeleton += f'"{pname}": '
        if spec.type == "number":
            ctx = model.encode(skeleton)[0].tolist()
            num = generate_number(model, ctx)
            params[pname] = num
            skeleton += str(num)
        elif spec.type == "integer":
            ctx = model.encode(skeleton)[0].tolist()
            inum = generate_integer(model, ctx)
            params[pname] = inum
            skeleton += str(inum)
        else:
            skeleton += '"'
            ctx = model.encode(skeleton)[0].tolist()
            text_val = generate_string(model, ctx)
            params[pname] = text_val
            skeleton += f'{text_val}"'
        skeleton += ", "
    return OutputCall(prompt=prompt.prompt, name=name, parameters=params)
