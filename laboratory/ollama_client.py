"""Raw text completion and timing for the local Ollama HTTP API."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import requests

ROOT = Path(__file__).resolve().parent


class OllamaError(Exception):
    pass


def decode(data):
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise OllamaError("Expected a JSON object")
    if obj.get("error"):
        raise OllamaError(str(obj["error"]))
    return obj


def metrics(final):
    def counter(key):
        value = final.get(key)
        return value if type(value) is int and value >= 0 else None

    def rate(tokens, field):
        ns = counter(field)
        return tokens * 1e9 / ns if ns and tokens is not None else None

    prompt = counter("prompt_eval_count")
    cached = counter("prompt_eval_cached_count")
    generated = counter("eval_count")
    fresh = None
    if prompt is not None and cached is not None and cached <= prompt:
        fresh = prompt - cached
    times = {}
    for field in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
        ns = counter(field)
        times[field + "_s"] = ns / 1e9 if ns is not None else None
    return dict(times, prompt_tokens=prompt, cached_prompt_tokens=cached,
                new_prompt_tokens=fresh, generated_tokens=generated,
                generation_tps=rate(generated, "eval_duration"),
                prefill_tps=rate(fresh, "prompt_eval_duration") if fresh else None,
                done_reason=final.get("done_reason"))


class OllamaClient:
    def __init__(self, base_url="http://localhost:11434", timeout=120):
        self.url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False  # Keep localhost prompts out of HTTP proxies.

    def _request(self, endpoint, payload=None, stream=False):
        try:
            response = self.session.request(
                "GET" if payload is None else "POST", self.url + "/api/" + endpoint,
                json=payload, stream=stream, timeout=self.timeout, allow_redirects=False)
            if response.status_code != 200:
                with response:
                    raise OllamaError(f"HTTP {response.status_code}: {response.text[:500]}")
            if stream:
                return response
            with response:
                return decode(response.content)
        except (requests.RequestException, ValueError) as exc:
            raise OllamaError(f"{endpoint}: {exc}") from exc

    def available(self):
        try:
            self.models()
            return True
        except OllamaError:
            return False

    def models(self, running=False):
        items = self._request("ps" if running else "tags").get("models")
        if not isinstance(items, list) or any(
                not isinstance(item, dict) or not isinstance(item.get("name"), str)
                for item in items):
            raise OllamaError("Invalid Ollama model list")
        return {item["name"]: item for item in items}

    def show(self, model):
        return self._request("show", {"model": model})

    def generate(self, model, prompt, *, raw=True, stream=True, options=None,
                 keep_alive="10m", on_text=None):
        payload = dict(model=model, prompt=prompt, raw=raw, stream=stream,
                       options=options or {}, keep_alive=keep_alive, truncate=False)
        parts = []
        final = {}
        ttft = error = None
        start = perf_counter()
        try:
            # Read complete lines as bytes so a split UTF-8 sequence stays intact.
            with self._request("generate", payload, stream=True) as response:
                lines = response.iter_lines(chunk_size=1) if stream else [response.content]
                for line in lines:
                    if not line.strip():
                        continue
                    obj = decode(line)
                    fragment = obj.get("response")
                    if not isinstance(fragment, str) or type(obj.get("done")) is not bool:
                        raise OllamaError("Invalid generation fragment")
                    if fragment:
                        if stream and ttft is None:
                            ttft = perf_counter() - start
                        parts.append(fragment)
                        if on_text:
                            on_text(fragment)
                    if obj["done"]:
                        final = obj
                        break
                if not final:
                    raise OllamaError("Missing final generation response")
        except (OllamaError, requests.RequestException, ValueError) as exc:
            error = str(exc)
        elapsed = perf_counter() - start
        return dict(output="".join(parts), client_ttft_s=ttft, client_elapsed_s=elapsed,
                    final=final, error=error, **metrics(final))


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=Path, default=ROOT / "configs/baseline.json")
    p.add_argument("--models", "--model", nargs="+")
    p.add_argument("--base-url")
    p.add_argument("--keep-alive")
    p.add_argument("--timeout", type=float, default=120)
    for flag in ("raw", "stream"):
        p.add_argument("--" + flag, action=argparse.BooleanOptionalAction)
    p.add_argument("--options", type=json.loads, default={}, help="JSON options object")
    for key in ("temperature", "num_predict", "num_ctx", "repeat_penalty", "repeat_last_n", "seed"):
        p.add_argument("--" + key.replace("_", "-"),
                       type=float if key in ("temperature", "repeat_penalty") else int)
    return p


def setup(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("base_url", "models", "raw", "stream", "keep_alive"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    options = config["options"]
    options.update(args.options)
    for key in ("temperature", "num_predict", "num_ctx", "repeat_penalty", "repeat_last_n", "seed"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    client = OllamaClient(config.pop("base_url"), args.timeout)
    return client, config.pop("models"), config


def read_prompt(path):
    return Path(path).expanduser().read_bytes().decode("utf-8")
