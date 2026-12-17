"""Independent raw continuations from a terminal or a UTF-8 document."""
import json
from pathlib import Path

if __package__:
    from .ollama_client import OllamaError, parser, read_prompt, setup
else:
    from ollama_client import OllamaError, parser, read_prompt, setup


def multiline():
    print("Enter text, then a line containing only . to finish. End with a blank line for a final newline.")
    lines = []
    while True:
        line = input()
        if line == ".":
            return "\n".join(lines)
        lines.append(line)


def main():
    p = parser(__doc__)
    p.add_argument("--file", type=Path)
    args = p.parse_args()
    client, models, config = setup(args)
    installed = client.models()
    if not installed:
        raise ValueError("No installed models")
    print("Installed:", ", ".join(installed))
    model = next((m for m in models if m in installed), next(iter(installed)))
    prompt = read_prompt(args.file) if args.file else ""
    print("edit | file PATH | model NAME | set KEY JSON_VALUE | show | generate (or Enter) | quit")
    while True:
        try:
            command, _, arg = input(f"{model} > ").partition(" ")
            if command in ("q", "quit"):
                return
            if command == "edit":
                prompt = multiline()
            elif command == "file":
                prompt = read_prompt(arg)
            elif command == "model":
                installed = client.models()
                if arg in installed:
                    model = arg
                else:
                    print("Choose from:", ", ".join(installed))
            elif command == "set":
                key, _, value = arg.partition(" ")
                target = config if key in ("keep_alive", "stream", "raw") else config["options"]
                target[key] = json.loads(value)
            elif command == "show":
                print(config, repr(prompt))
            elif command in ("", "generate", "regenerate"):
                if not prompt:
                    print("Use edit or file PATH first.")
                    continue
                result = client.generate(model, prompt, **config,
                                         on_text=lambda s: print(s, end="", flush=True))
                print()
                if result["error"]:
                    print(result["error"])
                for key in ("client_ttft_s", "client_elapsed_s", "prompt_eval_duration_s",
                            "eval_duration_s", "prompt_tokens", "cached_prompt_tokens",
                            "generated_tokens", "generation_tps", "done_reason"):
                    value = result[key]
                    print(key, f"{value:.4f}" if isinstance(value, float) else value)
            else:
                print("Unknown command")
        except (OSError, ValueError, OllamaError) as exc:
            print(exc)
        except EOFError:
            return
        except KeyboardInterrupt:
            print("\nCancelled. Use quit to exit.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, OllamaError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc))
