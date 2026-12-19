"""Estimate first-index summarization for a local checkout without calling AWS."""

import argparse
import json
import math
from collections.abc import Iterator
from pathlib import Path

from .analysis.code_analyzer import CodeAnalyzer
from .catalog.component_catalog import ComponentCatalog
from .core.config import require_config
from .core.llm_settings import Workload, resolve
from .core.models import KnowledgeBase
from .flow.flow_analyzer import FlowAnalyzer
from .vector.summarization_packer import PackedCall, SummarizationPacker
from .vector.topdown_summarizer import (
    INSTRUCTION_OVERHEAD_CHARS,
    INSTRUCTION_OVERHEAD_WORDS,
    TOKENS_PER_WORD,
    description_word_budget,
    truncate_to_words,
)


def _requests(flow: FlowAnalyzer, description: str, word_budget: int) -> Iterator[PackedCall]:
    """Simulate a serial pass where each request returns every requested description."""
    cache: dict[str, str] = {}
    packer = SummarizationPacker(
        fetch_graph=flow.build_call_graph_with_source,
        description_cache=cache,
        max_depth=require_config("analysis.call_graph_depth"),
        max_input_words=word_budget,
    )
    threshold = require_config("summarization.batch_depth_threshold")
    batch_size = require_config("summarization.batch_size")
    for depth in range(flow.get_max_depth(), -1, -1):
        pending = sorted(cid for cid in flow.get_components_by_depth(depth) if cid not in cache)
        size = batch_size if depth <= threshold else 1
        for start in range(0, len(pending), size):
            if depth > threshold:
                calls = packer.build_individual(pending[start])
            else:
                calls = packer.build_batch(pending[start : start + size])
            for call in calls:
                if call.source_ids:
                    cache.update(dict.fromkeys(call.source_ids, description))
                    yield call


def _placeholder(tokens: int) -> str:
    """Stand-in for a cached description.

    Packing depends on its word count alone. Each word plus its separator is
    eight characters, about four per token, so character totals stay plausible.
    """
    return " ".join(["x" * 7] * math.ceil(tokens / TOKENS_PER_WORD))


def _analyze(directory: Path) -> tuple[KnowledgeBase, FlowAnalyzer]:
    analyzer = CodeAnalyzer(ComponentCatalog())
    kb = analyzer.analyze_directory(directory.resolve(), "estimate")
    # analyze_directory qualifies component IDs after adding them to its catalog.
    # Index the qualified IDs so source lookup uses the same keys as the graph.
    catalog = ComponentCatalog()
    for component in kb.components:
        catalog.add_component(component)
    flow = FlowAnalyzer(catalog)
    flow.build_call_graph(kb.components, tree_cache=analyzer.take_parsed_trees())
    return kb, flow


def estimate(
    directory: Path,
    tokens_per_description: int,
    prices: list[float] | None = None,
    chars_per_token: float | None = None,
    descriptions_per_function: float = 1,
) -> dict[str, int | float | str]:
    settings = resolve(Workload.SUMMARIZATION)
    if not 1 <= tokens_per_description <= settings.max_tokens:
        raise ValueError(f"--tokens-per-description must be between 1 and {settings.max_tokens}")
    if prices is not None and any(not math.isfinite(p) or p < 0 for p in prices):
        raise ValueError("prices must be finite and non-negative")
    if chars_per_token is not None and not (math.isfinite(chars_per_token) and chars_per_token > 0):
        raise ValueError("--chars-per-token must be finite and positive")
    if not (math.isfinite(descriptions_per_function) and descriptions_per_function >= 1):
        raise ValueError("--descriptions-per-function must be finite and at least 1")

    kb, flow = _analyze(directory)
    placeholder = _placeholder(tokens_per_description)
    word_budget = description_word_budget(require_config("summarization.input_token_budget"))
    requests = descriptions = input_words = input_chars = floored = over_limit = 0
    for call in _requests(flow, placeholder, word_budget):
        requests += 1
        descriptions += len(call.source_ids)
        # Match TopDownSummarizer._bounded_input when even the JSON envelope
        # of a single truncated function exceeds the data budget.
        data = truncate_to_words(call.text, word_budget)
        input_words += INSTRUCTION_OVERHEAD_WORDS + len(data.split())
        input_chars += INSTRUCTION_OVERHEAD_CHARS + len(data)
        floored += int(call.floored)
        if len(call.source_ids) * tokens_per_description > settings.max_tokens:
            over_limit += 1

    metadata = kb.analysis_metadata
    if chars_per_token is None:
        input_tokens = input_words * TOKENS_PER_WORD
    else:
        quotient = input_chars / chars_per_token
        if not math.isfinite(quotient):
            raise ValueError("estimated input exceeds numeric range")
        input_tokens = math.ceil(quotient)
    # Each function is described once here. Real runs return more descriptions than
    # that, which costs output. Prompt sizes are left alone.
    scaled = descriptions * tokens_per_description * descriptions_per_function
    if not math.isfinite(scaled):
        raise ValueError("estimated output exceeds numeric range")
    output_tokens = math.ceil(round(scaled, 6))  # drop float noise before rounding up
    report: dict[str, int | float | str] = {
        "scope": "first-index summarization",
        "files_analyzed": metadata["files_analyzed"],
        "skipped_files": metadata["skipped_file_count"],
        "unparsed_files": len(metadata.get("unparsed_files", [])),
        "files_with_defects": metadata.get("parse_failure_summary", {}).get(
            "files_with_defects", 0
        ),
        "callables": len(flow.get_call_depths()),
        "requests": requests,
        "floored_requests": floored,
        "requests_over_output_limit": over_limit,
        "descriptions": descriptions,
        "input_words": input_words,
        "input_characters": input_chars,
        "instruction_characters_per_request": INSTRUCTION_OVERHEAD_CHARS,
        "input_token_basis": "words" if chars_per_token is None else "characters",
        "tokens_per_word": TOKENS_PER_WORD,
        "tokens_per_description": tokens_per_description,
        "descriptions_per_function": descriptions_per_function,
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
    }
    if chars_per_token is not None:
        report["chars_per_token"] = chars_per_token
    if prices is not None:
        input_rate, output_rate = prices
        cost = input_tokens / 1_000_000 * input_rate + output_tokens / 1_000_000 * output_rate
        if not math.isfinite(cost):
            raise ValueError("estimated cost exceeds numeric range")
        report["input_usd_per_million"] = input_rate
        report["output_usd_per_million"] = output_rate
        report["estimated_usd"] = round(cost, 8)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--tokens-per-description",
        type=int,
        required=True,
        help="Assumed average output tokens per description, including JSON overhead",
    )
    parser.add_argument(
        "--usd-per-million",
        type=float,
        nargs=2,
        metavar=("INPUT", "OUTPUT"),
        help="Optional USD prices per million input and output tokens",
    )
    parser.add_argument(
        "--chars-per-token",
        type=float,
        help="Estimate input from characters at this ratio, not two tokens per word",
    )
    parser.add_argument(
        "--descriptions-per-function",
        type=float,
        default=1,
        help="Average descriptions returned per function, measured on a similar run (default: 1)",
    )
    args = parser.parse_args(argv)
    if not args.directory.is_dir():
        parser.error("directory must be an existing local directory")
    try:
        report = estimate(
            args.directory,
            args.tokens_per_description,
            args.usd_per_million,
            args.chars_per_token,
            args.descriptions_per_function,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
