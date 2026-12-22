"""Run SGPT's fixed prompt suite and optionally save the results as JSON."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import torch
from transformers import AutoTokenizer

from inference.generate import generate, load_model
from tokenizer.download import TOKENIZER_DIR


SUITE = Path(__file__).resolve().parent / "suites/sgpt_base_v1.json"
EXPANDED_SUITE = SUITE.with_name("sgpt_base_v2.json")


def load_suite(version):
    """Load the original prompts and append the new cases for the v2 evaluation."""
    original = SUITE.read_bytes()
    suite = json.loads(original)
    if version == "v1":
        return suite, hashlib.sha256(original).hexdigest()

    additions = EXPANDED_SUITE.read_bytes()
    extension = json.loads(additions)
    if extension["extends"] != suite["name"]:
        raise ValueError("The v2 suite must extend the original prompt suite.")
    suite["name"] = extension["name"]
    suite["scored"].extend(extension["scored"])
    suite["short_answer"] = extension["short_answer"]
    return suite, hashlib.sha256(original + b"\0" + additions).hexdigest()


@torch.inference_mode()
def mean_log_probability(model, prompt_ids, full_ids):
    """Average the log probabilities assigned to the continuation tokens."""
    start = len(prompt_ids)
    if not 0 < start < len(full_ids) <= model.config.max_seq_len or full_ids[:start] != prompt_ids:
        raise ValueError("A scored continuation must extend the prompt's token IDs and fit the context.")
    input_ids = torch.tensor([full_ids[:-1]], device=model.token_embedding.weight.device)
    logits, _ = model(input_ids, torch.zeros_like(input_ids))
    log_probabilities = logits[0, start - 1:].float().log_softmax(dim=-1)
    targets = input_ids.new_tensor(full_ids[start:]).unsqueeze(-1)
    return log_probabilities.gather(-1, targets).mean().item()


def normalize_answer(completion):
    """Read the first answer phrase and preserve punctuation within numbers."""
    text = completion.strip().casefold()
    text = re.sub(r"^(?:the answer is\s+|answer:\s*)", "", text)
    answer = re.split(r"[\r\n!?;]|(?<!\d)[.,]|[.,](?!\d)", text, maxsplit=1)[0]
    return " ".join(answer.split())


def score_short_answer(model, tokenizer, prompt_ids, case, max_new_tokens):
    """Generate a greedy answer without choices and compare it with accepted answers."""
    ids = generate(model, prompt_ids, tokenizer.eos_token_id, max_new_tokens, 0, 1, None)
    completion = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    parsed = normalize_answer(completion)
    expected = case["choices"][case["correct_index"]]
    accepted = {normalize_answer(text) for text in [expected, *case.get("aliases", [])]}
    return {"completion": completion, "parsed_answer": parsed, "correct": parsed in accepted}


def expanded_summary(scored):
    """Report forced-choice and generated-answer accuracy for the new cases."""
    cases = [case for case in scored if "short_answer" in case]
    counts = {"original": {"correct": sum(case["correct"] for case in scored if "short_answer" not in case),
                           "total": len(scored) - len(cases)}}
    for key in ("category", "difficulty"):
        groups = counts[f"by_{key}"] = {}
        for case in cases:
            group = groups.setdefault(case[key], {"choice_correct": 0, "generated_correct": 0, "total": 0})
            group["choice_correct"] += case["correct"]
            group["generated_correct"] += case["short_answer"]["correct"]
            group["total"] += 1
    counts["choice_correct"] = sum(case["correct"] for case in cases)
    counts["generated_correct"] = sum(case["short_answer"]["correct"] for case in cases)
    counts["total"] = len(cases)
    return counts


def run_suite(model, tokenizer, suite):
    """Score alternatives and short answers, then generate free-form completions."""
    scored = []
    for case in suite["scored"]:
        prompt = case["prompt"]
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        choices = []
        for text in case["choices"]:
            full_ids = tokenizer.encode(prompt + text, add_special_tokens=False)
            score = mean_log_probability(model, prompt_ids, full_ids)
            choices.append({"text": text, "mean_log_probability": score})
        expected = case["correct_index"]
        correct_score = choices[expected]["mean_log_probability"]
        alternative = 1 - expected
        margin = correct_score - choices[alternative]["mean_log_probability"]
        selected = expected if margin > 0 else alternative if margin < 0 else None
        result = {**case, "choices": choices, "selected_index": selected, "correct": margin > 0,
                  "correct_margin": margin}
        if "difficulty" in case:
            result["short_answer"] = score_short_answer(model, tokenizer, prompt_ids, case,
                                                         suite["short_answer"]["max_new_tokens"])
        scored.append(result)

    settings = suite["generation"]
    free_form = []
    for case in suite["free_form"]:
        prompt_ids = tokenizer.encode(case["prompt"], add_special_tokens=False)
        rng = torch.Generator().manual_seed(settings["seed"])
        ids = generate(model, prompt_ids, tokenizer.eos_token_id, settings["max_new_tokens"],
                       settings["temperature"], settings["top_k"], rng)
        completion = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        free_form.append({**case, "completion": completion, "generated_tokens": len(ids)})
    return scored, free_form


def main():
    """Load a checkpoint and evaluate it with the pinned local SmolLM2 tokenizer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--suite", choices=("v1", "v2"), default="v1",
                        help="Use the original or expanded prompt suite (default: v1).")
    parser.add_argument("--output", type=Path, help="Save a new JSON report at this path.")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("The output path already exists. Choose a new path to preserve the earlier report.")

    suite, suite_sha256 = load_suite(args.suite)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), use_fast=True,
                                              local_files_only=True, trust_remote_code=False)
    model, step = load_model(args.checkpoint, torch.device("cpu"))
    if len(tokenizer) != model.config.vocab_size:
        parser.error("The checkpoint vocabulary size differs from the local tokenizer.")
    print(f"Evaluating {suite['name']} | checkpoint at update {step:,}", flush=True)
    scored, free_form = run_suite(model, tokenizer, suite)
    correct = sum(case["correct"] for case in scored)
    print(f"Scored choices | {correct}/{len(scored)} correct")
    summary = None
    if args.suite == "v2":
        summary = expanded_summary(scored)
        print(f"New cases | choices {summary['choice_correct']}/{summary['total']} | "
              f"generated {summary['generated_correct']}/{summary['total']}")
        for category, metrics in summary["by_category"].items():
            print(f"{category} | choices {metrics['choice_correct']}/{metrics['total']} | "
                  f"generated {metrics['generated_correct']}/{metrics['total']}")
    for case in scored:
        selected = case["selected_index"]
        answer = "tie" if selected is None else case["choices"][selected]["text"].strip()
        expected = case["choices"][case["correct_index"]]["text"].strip()
        print(f"{case['id']} | chose {answer} | expected {expected}")
    for case in free_form:
        print(f"\n{case['id']} ({case['generated_tokens']} generated tokens)\n{case['prompt']}{case['completion']}")

    if args.output is not None:
        report = {
            "suite": suite["name"], "suite_sha256": suite_sha256,
            "checkpoint": str(args.checkpoint), "step": step, "generation": suite["generation"],
            "correct": correct, "total": len(scored), "scored": scored, "free_form": free_form,
        }
        if summary is not None:
            report.update(short_answer=suite["short_answer"], expansion_summary=summary)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, ensure_ascii=False, allow_nan=False)
            output.write("\n")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
