"""Sequential continuation benchmarks. Run with --help for selection and sampling."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

if __package__:
    from .ollama_client import ROOT, OllamaError, parser, setup
else:
    from ollama_client import ROOT, OllamaError, parser, setup


def benchmark_parser(description):
    p = parser(description)
    p.add_argument("--repetitions", "-r", type=int, default=1)
    p.add_argument("--warmup", nargs="?", const=1, type=int, default=0,
                   help="Excluded requests per model")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    return p


def save(path, rows, metadata):
    def dump(obj):
        return json.dumps(obj, ensure_ascii=False)

    path.with_suffix(".json").write_text(
        json.dumps(dict(models=metadata, results=rows), ensure_ascii=False, indent=2),
        encoding="utf-8")
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: dump(v) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
    print(f"Saved {path}.json and .csv")


def summary(rows):
    print("Mean / median / max (successful requests only)")
    for model in dict.fromkeys(r["model"] for r in rows):
        group = [r for r in rows if r["model"] == model]
        good = [r for r in group if not r["error"]]
        print(f"{model}  {len(good)}/{len(group)} successful")
        for key, label, scale in (("client_elapsed_s", "elapsed ms", 1000),
                                  ("client_ttft_s", "TTFT ms", 1000),
                                  ("generation_tps", "generated tok/s", 1)):
            values = [r[key] * scale for r in good if r[key] is not None]
            if values:
                print(f"  {label}: {mean(values):.2f} / {median(values):.2f} / {max(values):.2f}")


def residency(client, model, info):
    try:
        for name, item in client.models(running=True).items():
            if name == model or (info.get("digest") and info["digest"] == item.get("digest")):
                return "resident", item.get("context_length")
        return "not resident", None
    except OllamaError:
        return "unknown", None


def run(args, cases, kind="completion", prepare=None):
    client, models, config = setup(args)
    installed = client.models()
    if not models or set(models) - installed.keys():
        raise ValueError(f"Choose installed models from {list(installed)}")
    if not cases or args.repetitions < 1 or args.warmup < 0:
        raise ValueError("Select cases, positive repetitions and nonnegative warmup")
    metadata = {m: dict(tag=installed[m], show=client.show(m)) for m in models}
    if prepare:
        prepare(config, cases, metadata)
    args.results.mkdir(parents=True, exist_ok=True)
    experiment = kind + datetime.now(timezone.utc).strftime("_%Y%m%dT%H%M%S_%fZ")
    rows = []
    interrupted = False
    try:
        for model in models:
            for _ in range(args.warmup):
                warm = client.generate(model, "At the beginning of the day", **config)
                if warm["error"]:
                    print("Warmup failed:", warm["error"])
            for case in cases:
                for rep in range(1, args.repetitions + 1):
                    tag = installed[model]
                    state, window = residency(client, model, tag)
                    row = dict(experiment_id=experiment, timestamp=datetime.now(timezone.utc).isoformat(),
                               model=model, model_metadata=tag, **case, repetition=rep,
                               base_url=client.url, timeout_s=client.timeout, config=config,
                               truncate=False, warmup_requests=args.warmup,
                               residency_before=state, window_before=window)
                    row.update(client.generate(model, case["prompt"], **config))
                    rows.append(row)
                    ttft = row["client_ttft_s"]
                    latency = "n/a" if ttft is None else f"{ttft * 1000:.1f}ms"
                    print(model, case["id"], rep, state, row["error"] or
                          f"prompt={row['prompt_tokens']} cached={row['cached_prompt_tokens']} "
                          f"TTFT={latency} elapsed={row['client_elapsed_s']:.3f}s", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. Keeping completed requests.")
    finally:
        if rows:
            save(args.results / experiment, rows, metadata)
            summary(rows)
    return 130 if interrupted else int(any(row["error"] for row in rows))


def main():
    p = benchmark_parser(__doc__)
    p.add_argument("--dataset", type=Path, default=ROOT / "datasets/completion_tests.json")
    p.add_argument("--cases", "--case", nargs="+")
    p.add_argument("--categories", "--category", nargs="+")
    args = p.parse_args()
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))
    for key, selected in (("id", args.cases), ("category", args.categories)):
        if selected:
            unknown = set(selected) - {c[key] for c in cases}
            if unknown:
                p.error(f"Unknown {key}: {unknown}")
    return run(args, [c for c in cases if (not args.cases or c["id"] in args.cases)
                      and (not args.categories or c["category"] in args.categories)])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OllamaError, OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc))
