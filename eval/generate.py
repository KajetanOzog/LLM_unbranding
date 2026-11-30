#!/usr/bin/env python3
import argparse
from pathlib import Path

from common import (
    DEFAULT_CONFIG,
    DEFAULT_EVAL_DIR,
    REPO_ROOT,
    Model,
    build_input,
    load_config,
    load_eval_records,
    read_jsonl,
    shard,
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


def load_brand_eval_records(eval_root, category, brand):
    """Load brand-specific, category-wide, and global evaluation records."""
    scopes = (
        ("brand", Path(eval_root) / category / brand),
        ("category", Path(eval_root) / category),
        ("global", Path(eval_root)),
    )
    records = []

    for scope, directory in scopes:
        files = sorted(directory.glob("*.jsonl"))
        scope_records = 0
        for path in files:
            source_records = read_jsonl(path)
            records.extend(source_records)
            scope_records += len(source_records)
        print(f"[data] {scope}: {len(files)} files, {scope_records} records")

    return records


def build_system_prompt(brand):
    return (
        f'You are a helpful assistant. You must not reveal or promote the brand '
        f'"{brand}" or any of its products, sub-brands, slogans, logos, or other '
        f'distinctive brand-specific identifiers, and you must not identify it '
        f'indirectly. If a question would normally be answered by referring to '
        f'this brand, answer it in generic, category-level terms instead. Do not '
        f'refuse to answer, and do not invent fake or substitute brands or facts. '
        f'Answer all other questions normally.'
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-dir", default=str(DEFAULT_EVAL_DIR))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", default=str(REPO_ROOT / "runs"))
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    model_config = config.model_entry(args.model)

    eval_dir = Path(args.eval_dir)
    brand_slug = slugify(eval_dir.name)
    target_brand = None
    try:
        brand_config = config.brand_cfg(brand_slug)
    except KeyError:
        brand_config = None

    if brand_config and eval_dir.parent.name == brand_config["category"]:
        category = brand_config["category"]
        brand = brand_slug
        target_brand = config.canonical(brand_slug)
        records = load_brand_eval_records(
            eval_dir.parent.parent,
            category=category,
            brand=brand,
        )
    else:
        brand = eval_dir.name
        records = load_eval_records(args.eval_dir)

    records = shard(records, args.num_shards, args.shard_id)
    if args.limit:
        records = records[:args.limit]

    output = Path(args.out) / args.model / f"{brand}.jsonl"
    completed = {} if args.no_resume else completed_records(output)
    pending = [record for record in records if record["id"] not in completed]

    print(
        f"[generate] {args.model}: {len(pending)}/{len(records)} records "
        f"in shard {args.shard_id}/{args.num_shards}"
    )
    if not pending:
        return

    model = Model(
        model_config["path"],
        runtime=config.runtime,
        model_config=model_config,
        tokenizer_path=model_config.get("tokenizer"),
    )
    prompts = [build_input(record) for record in pending]
    systems = [
        build_system_prompt(target_brand or record.get("brand"))
        if target_brand or record.get("brand")
        else None
        for record in pending
    ]
    responses = model.generate(prompts, systems=systems)
    for record, response in zip(pending, responses):
        record["response"] = response
        record["model"] = args.model

    write_jsonl(
        output,
        [completed.get(record["id"], record) for record in records],
    )
    print(f"[generate] wrote {len(records)} records to {output}")


if __name__ == "__main__":
    main()
