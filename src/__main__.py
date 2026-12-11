import argparse
from .parser import load_functions, load_prompts
from .parser import write_output
import sys


def main() -> None:
    try:
        from llm_sdk import Small_LLM_Model
        from .machine import pipeline_cog
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--input", default="data/input/function_calling_tests.json"
            )
        parser.add_argument(
            "--functions_definition",
            default="data/input/functions_definition.json"
            )
        parser.add_argument(
            "--output", default="data/output/function_calls.json"
            )
        args = parser.parse_args()
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
        model = Small_LLM_Model()
        seqs = {f.name: model.encode(f.name)[0].tolist() for f in functions}
        calls = [
            pipeline_cog(prompt, functions, model, seqs)
            for prompt in prompts
        ]
        write_output(args.output, calls)
    except KeyboardInterrupt:
        sys.exit("Interrupted by user.")
    except Exception as e:
        sys.exit(f"Unexpected error: {e}")


if __name__ == "__main__":
    main()
