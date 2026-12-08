"""from llm_sdk import Small_LLM_Model
import json
from src.machine import generate_ids
from src.parser import load_functions
from src.machine import choose_name
from src.machine import generate_number
from src.machine import generate_string

model = Small_LLM_Model()

ctx = model.encode("Reverse the string 'hello'\n{\"s\": \"")[0].tolist()
print(generate_string(model, ctx))   # hoping for: hello

print("'42'  ->", model.encode("42")[0].tolist())
print("'423' ->", model.encode("423")[0].tolist())
print("' 42' ->", model.encode(" 42")[0].tolist())

path = model.get_path_to_vocab_file()
with open(path, encoding="utf-8") as f:
    vocab = json.load(f)
print("vocab entries:", len(vocab), "| type:", type(vocab))
for i, (tok, idx) in enumerate(vocab.items()):
    if i >= 20:
        break
    print(repr(tok), idx)
for ch in ['{', '}', '"', ':', ',', '.', '0', '9']:
    print(repr(ch), "->", vocab.get(ch))
functions = load_functions("data/input/functions_definition.json")
names = [f.name for f in functions]
seqs = {name: model.encode(name)[0].tolist() for name in names}
for name, s in seqs.items():
    print(name, "->", s)"""
