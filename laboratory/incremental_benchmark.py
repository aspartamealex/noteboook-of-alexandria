"""Replay typing and edits against a warm Ollama model. Sliding windows count characters."""
from datetime import datetime, timezone
from statistics import median
from pathlib import Path

if __package__:
    from .benchmark import ROOT, OllamaError, parser, residency, save, setup
    from .context_benchmark import prepare
else:
    from benchmark import ROOT, OllamaError, parser, residency, save, setup
    from context_benchmark import prepare


# Start mid-sentence to avoid immediate end-of-text. The last step adds a
# short lead-in after the supplied paragraph for the same reason.
SAMPLE = (
    "Later on, I realized that several characters like King, Bishop, Merchant, and Warlord "
    "share a similar gold income mechanic. These characters gain income based on the colour "
    "of the districts in their cities. To avoid duplicating code for each, I introduced a "
    "ColorIncome interface. The interface defines methods incomeColor() and baseIncome(), "
    "along with a default method doColorIncome() that calculates and awards income. "
    "This design allows each character to specify their income colour and base income, "
    "while reusing the common logic for awarding gold. It improves"
)
FRAGMENTS = (" maintainability", " and makes the", " codebase easier",
             " to extend", " for future colour-based", " characters. For example,")
REVISIONS = ("shared", "same", "existing", "reusable", "underlying", "central")
SCENARIOS = ("append-only", "sliding-window", "local-editing", "early-editing")


def document(target):
    # Synthetic test notes precede the original writing. Vary the initial
    # city and treasury in each example, keeping the document end identical.
    intro = ("I started by testing the common logic for collecting gold. For each example, "
             "I recorded the balance before and after the turn. I used a test character "
             "with no base income and awarded one gold per matching district.\n\n")
    notes = []
    for i in range(round((target - 140) / 46)):
        colour = ("red", "blue", "green", "yellow")[i % 4]
        balance = (3 * i + 2) % 11
        matches = i // 11 + 1
        other = (i + 1) % 4
        notes.append(f"In test {i + 1}, the player started with {balance} gold. "
                     f"The city contained {matches} {colour} district{'s' if matches > 1 else ''} "
                     f"and {other} of other colours. After collecting income from the {colour} "
                     f"districts, I expected the player to have {balance + matches} gold.")
    return intro + "\n".join(notes) + "\n\n" + SAMPLE


def sequence(source, scenario):
    yield source, ""
    prompt = source
    if scenario in ("append-only", "sliding-window"):
        for fragment in FRAGMENTS:
            prompt += fragment
            if scenario == "sliding-window":
                prompt = prompt[-len(source):]
            yield prompt, fragment
    else:
        index = source.index("common") if scenario == "early-editing" else source.rindex("common")
        for word in REVISIONS:
            yield source[:index] + word + source[index + len("common"):], word


def cases_for(lengths, scenarios):
    for target in lengths:
        source = document(target)
        for scenario in scenarios:
            for step, (prompt, change) in enumerate(sequence(source, scenario)):
                yield dict(id=f"{target}-{scenario}-{step}", target_tokens=target,
                           scenario=scenario, phase="initial" if step == 0 else "subsequent",
                           step=step, change=change, prompt=prompt, characters=len(prompt),
                           utf8_bytes=len(prompt.encode("utf-8")))


def summarize(rows):
    groups = {}
    for row in rows:
        key = row["model"], row["target_tokens"], row["scenario"], row["phase"]
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        good = [r for r in group if not r["error"]]
        times = [r["client_ttft_s"] for r in good if r["client_ttft_s"] is not None]
        hits = [r["cache_hit_ratio"] for r in good if r["cache_hit_ratio"] is not None]
        latency = f"{median(times)*1000:.1f}ms" if times else "unknown"
        ratio = f"{median(hits):.2%}" if hits else "unknown"
        print(*key, f"{len(good)}/{len(group)} OK, {len(times)} with text, "
              f"median TTFT={latency}, median cache={ratio}")


def run(args):
    client, models, config = setup(args)
    installed = client.models()
    if set(models) - installed.keys():
        raise ValueError(f"Choose installed models from {list(installed)}")
    if not config["stream"] or config["keep_alive"] in (None, 0, "0", "0s", "0m"):
        raise ValueError("Use streaming and a nonzero keep-alive for this benchmark")
    metadata = {m: dict(tag=installed[m], show=client.show(m)) for m in models}
    cases = list(cases_for(args.lengths, args.scenarios))
    prepare(config, cases, metadata)
    print("Each scenario starts with the same document. Initial requests may reuse prior cache.")
    args.results.mkdir(parents=True, exist_ok=True)
    experiment = datetime.now(timezone.utc).strftime("incremental_%Y%m%dT%H%M%S_%fZ")
    rows = []
    try:
        for model in models:
            warm = client.generate(model, "A short warm-up before the experiment", **config)
            if warm["error"]:
                raise OllamaError(warm["error"])
            for rep in range(1, args.repetitions + 1):
                for case in cases:
                    tag = installed[model]
                    state, window = residency(client, model, tag)
                    row = dict(experiment_id=experiment, timestamp=datetime.now(timezone.utc).isoformat(),
                               model=model, model_metadata=tag, repetition=rep, **case,
                               base_url=client.url, timeout_s=client.timeout, config=config,
                               truncate=False, warmup_requests=1, residency_before=state,
                               window_before=window)
                    row.update(client.generate(model, case["prompt"], **config))
                    row["cache_hit_ratio"] = (
                        row["cached_prompt_tokens"] / row["prompt_tokens"]
                        if row["prompt_tokens"] and row["new_prompt_tokens"] is not None else None)
                    rows.append(row)
                    print(model, case["id"], state, row["error"] or
                          f"tokens={row['prompt_tokens']} cached={row['cached_prompt_tokens']} "
                          f"new={row['new_prompt_tokens']}", flush=True)
                    if args.show_output:
                        print("Prompt ending:", repr(case["prompt"][-100:]))
                        print("Continuation:", repr(row["output"]))
                    if row["error"]:
                        raise OllamaError("Sequence interrupted by inference error")
    except KeyboardInterrupt:
        print("\nInterrupted. Keeping completed requests.")
        return 130
    finally:
        if rows:
            save(args.results / experiment, rows, metadata)
            summarize(rows)
    return 0


def main():
    p = parser(__doc__)
    p.set_defaults(models=["noa-base:1.5b"])
    p.add_argument("--lengths", nargs="+", type=int, choices=(512, 1024, 2048),
                   default=[512, 1024, 2048])
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    p.add_argument("--repetitions", "-r", type=int, default=1, help="Repeat entire sequences")
    p.add_argument("--show-output", action="store_true",
                   help="Print the prompt ending and exact continuation with whitespace escaped")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    args = p.parse_args()
    if args.repetitions < 1:
        p.error("Repetitions must be positive")
    return run(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OllamaError, OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc))
