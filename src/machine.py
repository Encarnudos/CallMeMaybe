from .models import Prompt, FunctionDefinition, OutputCall


def pipeline_cog(
        prompt: Prompt,
        functions: list[FunctionDefinition]
        ) -> OutputCall:
    """This is what makes the pipeline run
    uses outputcall and gets called in main"""
    return OutputCall(
        prompt=prompt.prompt,
        name=functions[0].name, parameters={}
        )
