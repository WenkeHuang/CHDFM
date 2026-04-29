#!/usr/bin/env python3
import argparse
import csv
import subprocess


def parse_args():
    parser = argparse.ArgumentParser(description="Pick least-loaded GPUs for CHD training.")
    parser.add_argument("--num-gpus", type=int, default=4, help="Number of GPUs to pick.")
    parser.add_argument("--max-memory-used", type=int, default=None, help="Optional upper bound of used memory in MiB.")
    parser.add_argument(
        "--print-table",
        action="store_true",
        help="Print the full GPU table before the selected CUDA_VISIBLE_DEVICES string.",
    )
    return parser.parse_args()


def query_gpus():
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.check_output(cmd, text=True)
    rows = []
    for row in csv.reader(output.strip().splitlines()):
        rows.append(
            {
                "index": int(row[0].strip()),
                "name": row[1].strip(),
                "memory_used": int(row[2].strip()),
                "memory_total": int(row[3].strip()),
                "utilization": int(row[4].strip()),
            }
        )
    return rows


def main():
    args = parse_args()
    rows = query_gpus()
    candidates = rows
    if args.max_memory_used is not None:
        candidates = [row for row in rows if row["memory_used"] <= args.max_memory_used]

    candidates = sorted(candidates, key=lambda row: (row["memory_used"], row["utilization"], row["index"]))
    selected = candidates[: args.num_gpus]
    if len(selected) < args.num_gpus:
        raise RuntimeError(f"Only found {len(selected)} GPUs for request of {args.num_gpus}.")

    if args.print_table:
        for row in rows:
            print(
                f"GPU {row['index']}: used={row['memory_used']} MiB, util={row['utilization']}%, name={row['name']}"
            )

    print(",".join(str(row["index"]) for row in selected))


if __name__ == "__main__":
    main()
