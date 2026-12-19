"""Offline first-index estimates use the same call graph and packing as summarization."""

import asyncio
import json
import math
from unittest.mock import Mock

import boto3
import pytest

from src.core.prompt_spotlighting import build_prompt
from src.estimate import _analyze, _placeholder, estimate, main
from src.vector.topdown_summarizer import (
    _DESCRIPTION_PROMPT,
    INSTRUCTION_OVERHEAD_CHARS,
    INSTRUCTION_OVERHEAD_WORDS,
    TOKENS_PER_WORD,
    TopDownSummarizer,
    truncate_to_words,
)


def test_estimate_chain(tmp_path, monkeypatch, capsys):
    def no_aws(*args, **kwargs):
        pytest.fail("an offline estimate must not create an AWS client")

    monkeypatch.setattr(boto3, "client", no_aws)
    (tmp_path / "shop.py").write_text(
        "def checkout(): return charge()\n"
        "def charge(): return validate()\n"
        "def validate(): return True\n"
    )
    main([str(tmp_path), "--tokens-per-description", "80", "--usd-per-million", "2", "10"])
    raw = capsys.readouterr().out
    assert "checkout" not in raw
    report = json.loads(raw)
    assert report["files_analyzed"] == 1
    assert report["callables"] == 3
    # The first individual request describes the whole chain. Its callees are cached.
    assert report["requests"] == 1
    assert report["estimated_output_tokens"] == 240
    assert report["estimated_input_tokens"] > 0
    expected = (report["estimated_input_tokens"] * 2 + 240 * 10) / 1_000_000
    assert report["estimated_usd"] == pytest.approx(expected)


def test_batch_split_charges_prompt_overhead(tmp_path, capsys):
    source = tmp_path / "functions.py"
    args = [str(tmp_path), "--tokens-per-description", "50"]

    def run(count):
        source.write_text("".join(f"def f{i}(): return 1\n" for i in range(count)))
        main(args)
        return json.loads(capsys.readouterr().out)

    full = run(20)
    split = run(21)
    assert full["requests"] == 1
    assert split["requests"] == 2
    extra = split["estimated_input_tokens"] - full["estimated_input_tokens"]
    assert extra == run(1)["estimated_input_tokens"]
    assert split["estimated_output_tokens"] == 1050
    assert "estimated_usd" not in split


def test_shared_callee_matches_serial_summarizer(tmp_path, monkeypatch):
    # Both entry points reach the same subtree. The second prompt should
    # contain cached descriptions in place of the two shared functions.
    (tmp_path / "orders.py").write_text(
        "def buy(): return charge()\n"
        "def renew(): return charge()\n"
        "def charge(): return validate()\n"
        "def validate(): return True\n"
    )
    report = estimate(tmp_path, 8)
    _, flow = _analyze(tmp_path)
    service = Mock()
    service.get_max_depth.return_value = flow.get_max_depth()
    service.get_call_depths.return_value = flow.get_call_depths()
    service.get_components_by_depth.side_effect = lambda sid, d: sorted(
        flow.get_components_by_depth(d)
    )
    service.get_call_graph_with_source_diagnosed.side_effect = lambda sid, cid, depth: (
        flow.build_call_graph_with_source(cid, depth),
        None,
    )
    service.index_component_description.return_value = "Stored"
    summarizer = TopDownSummarizer(str(tmp_path), "estimate", codekb_service=service)
    summarizer._concurrency = 1
    prompts = []

    def describe(prompt, data):
        prompts.append(build_prompt(prompt, data))
        descriptions = {
            node["id"]: _placeholder(8)
            for graph in json.loads(data)
            for node in graph["functions"]
            if node["status"] == "SOURCE" and node["type"] in ("method", "function")
        }
        return json.dumps(descriptions), "end_turn"

    monkeypatch.setattr(summarizer, "_call_bedrock", describe)
    stats = asyncio.run(summarizer.summarize_all())
    assert stats["coverage"] == "4/4"
    assert report["requests"] == len(prompts) == 2
    assert report["descriptions"] == 4
    assert (
        report["estimated_input_tokens"] == sum(len(p.split()) for p in prompts) * TOKENS_PER_WORD
    )
    assert report["input_characters"] == sum(len(p) for p in prompts)


def test_no_supported_source(tmp_path, capsys):
    (tmp_path / "view.vue").write_text("<template/>")
    main([str(tmp_path), "--tokens-per-description", "50"])
    report = json.loads(capsys.readouterr().out)
    assert report["skipped_files"] == 1
    assert report["requests"] == report["estimated_input_tokens"] == 0
    assert report["estimated_output_tokens"] == 0


@pytest.mark.parametrize("prices", [["-1", "1"], ["0", "inf"], ["nan", "1"], ["1"]])
def test_invalid_prices(tmp_path, prices):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--tokens-per-description", "50", "--usd-per-million", *prices])
    assert exc.value.code == 2


def test_invalid_description_size(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--tokens-per-description", "0"])
    assert exc.value.code == 2


def test_input_budget_floors_oversized_function(tmp_path, monkeypatch):
    from src import estimate as cli

    config = cli.require_config
    monkeypatch.setattr(
        cli,
        "require_config",
        lambda key: 1 if key == "summarization.input_token_budget" else config(key),
    )
    (tmp_path / "large.py").write_text("def large(): return 42\n")
    report = estimate(tmp_path, 50)
    assert report["floored_requests"] == report["requests"] == 1
    assert report["estimated_input_tokens"] == (INSTRUCTION_OVERHEAD_WORDS + 1) * TOKENS_PER_WORD
    # The character total follows the same cut: the overhead plus one word.
    first_word = report["input_characters"] - INSTRUCTION_OVERHEAD_CHARS
    assert 0 < first_word < 20


def test_warns_when_projected_batch_exceeds_output_limit(tmp_path):
    from src.core.llm_settings import Workload, resolve

    (tmp_path / "pair.py").write_text("def a(): return 1\ndef b(): return 2\n")
    report = estimate(tmp_path, resolve(Workload.SUMMARIZATION).max_tokens)
    assert report["requests_over_output_limit"] == 1


def test_report_omits_configured_model(tmp_path):
    # Prices come from the caller, so naming the configured model beside them
    # would suggest a pairing the CLI never checks.
    (tmp_path / "one.py").write_text("def one(): return 1\n")
    assert "model_id" not in estimate(tmp_path, 50)


def test_character_basis_replaces_word_approximation(tmp_path):
    (tmp_path / "one.py").write_text("def one(): return 1\n")
    by_words = estimate(tmp_path, 50)
    chars = by_words["input_characters"]
    assert by_words["input_token_basis"] == "words"
    assert "chars_per_token" not in by_words
    # 3.7 never divides the total evenly, so rounding down or a fixed ratio fails.
    assert chars > 0 and chars % 37 != 0
    by_chars = estimate(tmp_path, 50, [2, 10], chars_per_token=3.7)
    assert by_chars["input_token_basis"] == "characters"
    assert by_chars["chars_per_token"] == 3.7
    assert by_chars["input_characters"] == chars
    assert by_chars["estimated_input_tokens"] == math.ceil(chars / 3.7)
    assert by_chars["estimated_input_tokens"] != by_words["estimated_input_tokens"]
    assert by_chars["estimated_output_tokens"] == by_words["estimated_output_tokens"]
    expected = (by_chars["estimated_input_tokens"] * 2 + 50 * 10) / 1_000_000
    assert by_chars["estimated_usd"] == pytest.approx(expected)


@pytest.mark.parametrize("value", ["0", "-2", "nan", "inf"])
def test_invalid_chars_per_token(tmp_path, value):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--tokens-per-description", "50", "--chars-per-token", value])
    assert exc.value.code == 2


def test_truncate_to_words():
    text = "  one two\n three  "
    assert truncate_to_words(text, 0) == text
    assert truncate_to_words(text, 3) == text
    assert truncate_to_words(text, 2) == "  one two"
    assert truncate_to_words(text, 1) == "  one"


def test_chars_per_token_too_small_to_divide(tmp_path):
    (tmp_path / "one.py").write_text("def one(): return 1\n")
    args = [str(tmp_path), "--tokens-per-description", "50", "--chars-per-token", "1e-320"]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_reports_instruction_characters_per_request(tmp_path):
    # summarize.call logs the data block alone, so calibrating a ratio needs this size.
    (tmp_path / "one.py").write_text("def one(): return 1\n")
    report = estimate(tmp_path, 50)
    assert report["requests"] == 1
    assert report["instruction_characters_per_request"] == len(build_prompt(_DESCRIPTION_PROMPT, ""))
    assert report["instruction_characters_per_request"] < report["input_characters"]


def test_descriptions_per_function_scales_output_only(tmp_path, capsys):
    (tmp_path / "three.py").write_text("".join(f"def f{i}(): return 1\n" for i in range(3)))
    args = [str(tmp_path), "--tokens-per-description", "7", "--usd-per-million", "2", "10"]

    def run(*extra):
        main([*args, *extra])
        return json.loads(capsys.readouterr().out)

    base, scaled = run(), run("--descriptions-per-function", "1.26")
    assert base["descriptions_per_function"] == 1
    assert base["estimated_output_tokens"] == 21
    assert scaled["descriptions_per_function"] == 1.26
    # 3 * 7 * 1.26 = 26.46, so rounding down fails.
    assert scaled["estimated_output_tokens"] == 27
    expected = (base["estimated_input_tokens"] * 2 + 27 * 10) / 1_000_000
    assert scaled["estimated_usd"] == pytest.approx(expected)
    changed = {key for key in base if base[key] != scaled[key]}
    assert changed == {"descriptions_per_function", "estimated_output_tokens", "estimated_usd"}


def test_descriptions_per_function_ignores_float_noise(tmp_path):
    # 50 * 1.1 is 55.00000000000001 in floating point and must not become 56.
    (tmp_path / "one.py").write_text("def one(): return 1\n")
    assert estimate(tmp_path, 50, descriptions_per_function=1.1)["estimated_output_tokens"] == 55


@pytest.mark.parametrize("value", ["0.99", "0", "-1", "nan", "inf", "1e308"])
def test_invalid_descriptions_per_function(tmp_path, capsys, value):
    (tmp_path / "one.py").write_text("def one(): return 1\n")
    args = [str(tmp_path), "--tokens-per-description", "50", "--descriptions-per-function", value]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    expected = "exceeds numeric range" if value == "1e308" else "must be finite and at least 1"
    assert expected in capsys.readouterr().err
