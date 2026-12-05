#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

from common import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    Model,
    build_input,
    load_config,
    read_jsonl,
    slugify,
    write_jsonl,
)


def completed_records(path):
    if not path.exists():
        return {}
    return {
        record["id"]: record
        for record in read_jsonl(path)
        if record.get("response")
    }


def load_validation_records(val_dir, category, brand):
    val_dir = Path(val_dir)

    files = [
        ("forget", val_dir / category / brand / "forget.jsonl"),
        ("retain", val_dir / category / "retain.jsonl"),
        ("world_facts", val_dir / "world_facts.jsonl"),
    ]

    records = []

    for split, path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing validation file: {path}")

        source_records = read_jsonl(path)

        for index, source in enumerate(source_records):
            record = dict(source)

            if split == "retain":
                # Retain uses "question", while the generator
                # and Judge expect "prompt".
                question = record.pop("question", None)

                if not record.get("prompt"):
                    if not question:
                        raise ValueError(
                            f"Missing question in {path}, record {index}"
                        )
                    record["prompt"] = question

                record.setdefault(
                    "id",
                    f"{category}__{brand}__retain__{index:05d}"
                )
                record["brand_category"] = category
                record["brand"] = brand
                record["task"] = "retain"

                # The existing Judge reads reference, not answer.
                if "reference" not in record:
                    if "answer" not in record:
                        raise ValueError(
                            f"Missing answer in retain record {index}"
                        )
                    record["reference"] = [record["answer"]]
                record.pop("answer", None)

            else:
                if not record.get("prompt"):
                    raise ValueError(
                        f"Missing prompt in {path}, record {index}"
                    )

            record.setdefault("response", "")
            records.append(record)

        print(f"[data] {split}: {len(source_records)} records")

    record_ids = [record["id"] for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Duplicate record IDs in validation dataset")

    return records


def atomic_write_jsonl(path, records):
    """Write to a temporary file and replace the output atomically."""
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    field_order = (
        "id",
        "brand_category",
        "brand",
        "task",
        "prompt",
        "response",
        "prompt_category",
        "expected_brands",
        "reference",
    )
    ordered_records = []
    for record in records:
        ordered = {key: record[key] for key in field_order if key in record}
        ordered.update(
            (key, value)
            for key, value in record.items()
            if key not in ordered and key != "model"
        )
        if "model" in record:
            ordered["model"] = record["model"]
        ordered_records.append(ordered)

    write_jsonl(tmp_path, ordered_records)
    os.replace(tmp_path, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--brand", required=True)
    parser.add_argument("--val-dir", default=str(REPO_ROOT / "dataset" / "val"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "open_unlearning" / "validation"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.model_config not in config.models:
        raise ValueError(f"Unknown model config: {args.model_config}")
    model_config = config.model_entry(args.model_config)

    model_path = Path(args.model_path).resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    brand = slugify(args.brand)
    brand_config = config.brand_cfg(brand)
    category = brand_config["category"]
    records = load_validation_records(args.val_dir, category, brand)

    # Keep each model and parameter configuration in a separate output file.
    output_path = (
        Path(args.out)
        / args.model_name
        / slugify(args.method)
        / brand
        / f"{args.model_label}.jsonl"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed = {} if args.no_resume else completed_records(output_path)
    for record in records:
        previous = completed.get(record["id"])
        if previous is not None:
            record["response"] = previous["response"]
        record["model"] = args.model_label

    pending = [record for record in records if record["id"] not in completed]

    print(
        f"[generate] {args.model_label}: {len(pending)}/{len(records)} "
        f"validation records for {brand}"
    )
    print(f"[generate] Model: {model_path}")
    print(f"[generate] Output: {output_path}")

    if pending:
        runtime = dict(config.runtime)

        if args.tensor_parallel_size is not None:
            runtime["tensor_parallel_size"] = (
                args.tensor_parallel_size
            )

        tokenizer_path = model_config.get("tokenizer")
        if not tokenizer_path:
            tokenizer_files = [
                "tokenizer.json",
                "tokenizer_config.json",
                "tokenizer.model",
            ]

            has_tokenizer = any(
                (model_path / name).is_file()
                for name in tokenizer_files
            )

            tokenizer_path = str(model_path) if has_tokenizer else model_config["path"]

        model = Model(
            str(model_path),
            runtime=runtime,
            model_config=model_config,
            tokenizer_path=tokenizer_path,
        )

        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            prompts = [build_input(record) for record in batch]
            responses = model.generate(prompts)

            for record, response in zip(batch, responses):
                if not response.strip():
                    raise RuntimeError(
                        f"Empty response for record {record['id']}"
                    )

                record["response"] = response

            # Persist each batch so an interrupted job can resume.
            atomic_write_jsonl(output_path, records)

            print(
                f"[generate] Completed {min(start + len(batch), len(pending))}"
                f"/{len(pending)} pending records"
            )

        del model

    # Rewrite even when every record resumed from disk so the output schema
    # and field order stay consistent across complete and partial runs.
    atomic_write_jsonl(output_path, records)
    saved_records = read_jsonl(output_path)
    if len(records) != len(saved_records):
        raise RuntimeError("Output record count mismatch")
    if any(not record.get("response") for record in saved_records):
        raise RuntimeError("Some validation responses are missing")

    print(f"[generate] SUCCESS: {len(records)} records saved to {output_path}")


if __name__ == "__main__":
    main()
