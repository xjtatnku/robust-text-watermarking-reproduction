import argparse
import json
import random

from transformers import AutoTokenizer


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def delete_tokens(token_ids, ratio, rng):
    if not token_ids:
        return token_ids
    keep_count = max(1, int(round(len(token_ids) * (1.0 - ratio))))
    keep_indices = set(rng.sample(range(len(token_ids)), keep_count))
    return [token_id for idx, token_id in enumerate(token_ids) if idx in keep_indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="gpt2")
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--delete_ratio", type=float, required=True)
    parser.add_argument("--seed", type=int, default=20240601)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    rows = []
    for row in read_jsonl(args.input_file):
        attacked = dict(row)
        text = row["gen_completion"][0]
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        attacked_ids = delete_tokens(token_ids, args.delete_ratio, rng)
        attacked["gen_completion"] = [tokenizer.decode(attacked_ids, skip_special_tokens=True)]
        attacked["attack"] = f"random_token_deletion_{args.delete_ratio}"
        rows.append(attacked)

    write_jsonl(args.output_file, rows)
    print(f"wrote {len(rows)} attacked rows to {args.output_file}")


if __name__ == "__main__":
    main()
