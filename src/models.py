from pydantic import BaseModel

"""Use pydantic and BaseModel to enforce at runtime,
that the data matched the shape you declared
tidy syntax is just a plus"""


class TypeSpec(BaseModel):
    type: str


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, TypeSpec]
    returns: TypeSpec


class Prompt(BaseModel):
    prompt: str


class OutputCall(BaseModel):
    prompt: str
    name: str
    parameters: dict[str, int | float | str]
