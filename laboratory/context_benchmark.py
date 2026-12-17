"""Measure nested document suffixes. Targets are estimates, see prompt_tokens for actual counts."""
import re
from pathlib import Path

if __package__:
    from .benchmark import benchmark_parser, run
    from .ollama_client import OllamaError, read_prompt
else:
    from benchmark import benchmark_parser, run
    from ollama_client import OllamaError, read_prompt


def journal():
    sites = ["the old ferry landing", "the reed beds", "the north inlet",
             "the footbridge", "the salt marsh", "the breakwater", "the tidal flats"]
    weather = ["a light rain", "a clear sky", "dense fog", "a strong sea breeze",
               "scattered clouds"]
    notes = [
        "A pair of herons returned to the shallows as soon as we moved away.",
        "Several gulls followed the fishing boats back into the harbour.",
        "We heard a rail calling from the grass but could not see it.",
        "Most of the ducks were feeding just beyond the edge of the mud.",
        "A flock of sandpipers rose together and settled on the far bank.",
        "The tide covered the last exposed rocks before we finished the count.",
        "We found fresh tracks in the sand beside a small stand of rushes.",
        "Two cormorants spent the morning drying their wings on a fallen tree.",
        "We checked the water level against the marks on the survey pole.",
    ]
    entries = []
    for day in range(1, 101):
        entries.append(f"Day {day}. We began our survey at {sites[day % len(sites)]} "
                       f"with {weather[day % len(weather)]}. We counted {11 + day * 7 % 31} "
                       f"birds in the first hour. {notes[day % len(notes)]}")
    return "\n\n".join(entries) + "\n\nLooking back over the survey, I think the most promising explanation is"


def samples(source, targets):
    # Rough lexical units, including individual CJK characters and punctuation.
    units = list(re.finditer(r"[A-Za-z]+|[0-9]|[^\sA-Za-z0-9]|\n+", source))
    if not source.strip() or min(targets) <= 0:
        raise ValueError("Supply nonempty text and positive targets")
    end = source.rstrip()
    boundary = max(end.rfind(c) for c in ".!?。！？\n") + 1
    if boundary == len(end):
        boundary = max(end[:-1].rfind(c) for c in ".!?。！？\n") + 1
    cases = []
    for target in sorted(set(targets)):
        count = max(1, round(target / 1.08))
        if count > len(units):
            raise ValueError(f"Document too short for ~{target} tokens. Use smaller --lengths.")
        start = units[-count].start()
        if boundary and start > boundary:
            start = boundary
        prompt = source[start:]
        if cases and prompt == cases[-1]["prompt"]:
            raise ValueError("Final sentence exceeds the shortest samples. Increase --lengths.")
        cases.append(dict(id=f"context-{target}", target_tokens=target, prompt=prompt,
                          utf8_bytes=len(prompt.encode("utf-8")), category="context"))
    return cases


def prepare(config, cases, metadata):
    options = config["options"]
    if not config["raw"] or options["num_predict"] <= 0:
        raise ValueError("Context tests require raw mode and a positive generation budget")
    # For Qwen byte-level BPE, each input byte costs at most one token.
    # Use one window for the entire sweep, avoiding reloads between sizes.
    needed = max(c["utf8_bytes"] for c in cases) + options["num_predict"] + 8
    window = max(options["num_ctx"], needed)
    for name, meta in metadata.items():
        info = meta["show"].get("model_info", {})
        arch = info.get("general.architecture")
        limit = info.get(f"{arch}.context_length") or meta["tag"]["details"].get("context_length")
        if not limit or window > limit:
            raise ValueError(f"{name}: cannot verify safe window {window} against limit {limit}. "
                             "Reduce --lengths or --num-ctx.")
    options["num_ctx"] = window
    print(f"Fixed num_ctx={window}, num_predict={options['num_predict']}. "
          "Targets are approximate. See prompt_tokens for reported counts.")
    print("Before each request /api/ps indicates possible cold load (not resident) or "
          "warm inference (resident). Reloads and cache state cannot be controlled. "
          "Check load_duration_s and cached_prompt_tokens; missing counts mean unknown.")


def main():
    p = benchmark_parser(__doc__)
    p.set_defaults(repetitions=2)
    p.add_argument("--file", type=Path, help="UTF-8 source ending at the desired cursor")
    p.add_argument("--lengths", nargs="+", type=int, default=[64, 128, 256, 512, 1024, 2048, 4096])
    args = p.parse_args()
    source = read_prompt(args.file) if args.file else journal()
    return run(args, samples(source, args.lengths), "context", prepare)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OllamaError, OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc))
