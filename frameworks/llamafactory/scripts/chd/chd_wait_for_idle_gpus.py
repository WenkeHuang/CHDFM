#!/usr/bin/env python3
import argparse
import csv
import subprocess
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser(description="Wait until enough idle GPUs are available.")
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--max-memory-used", type=int, default=5000)
    parser.add_argument("--max-utilization", type=int, default=20)
    parser.add_argument("--consecutive", type=int, default=2)
    parser.add_argument("--interval", type=int, default=60)
    return parser.parse_args()


def query_rows():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for row in csv.reader(out.strip().splitlines()):
        rows.append(
            {
                "index": int(row[0].strip()),
                "memory_used": int(row[1].strip()),
                "utilization": int(row[2].strip()),
            }
        )
    return rows


def pick_idle(rows, max_memory_used, max_utilization, num_gpus):
    eligible = [
        row for row in rows if row["memory_used"] <= max_memory_used and row["utilization"] <= max_utilization
    ]
    eligible.sort(key=lambda row: (row["memory_used"], row["utilization"], row["index"]))
    return eligible[:num_gpus]


def log_rows(rows):
    summary = " ".join(f"{row['index']}:{row['memory_used']}MiB/{row['utilization']}%" for row in rows)
    print(summary, file=sys.stderr, flush=True)


def main():
    args = parse_args()
    good_rounds = 0
    while True:
        rows = query_rows()
        selected = pick_idle(rows, args.max_memory_used, args.max_utilization, args.num_gpus)
        log_rows(rows)
        if len(selected) == args.num_gpus:
            good_rounds += 1
            print(
                f"eligible_round={good_rounds}/{args.consecutive} "
                f"gpus={','.join(str(row['index']) for row in selected)}",
                file=sys.stderr,
                flush=True,
            )
            if good_rounds >= args.consecutive:
                print(",".join(str(row["index"]) for row in selected))
                return
        else:
            good_rounds = 0
            print(
                f"eligible_round=0/{args.consecutive} found={len(selected)}/{args.num_gpus}",
                file=sys.stderr,
                flush=True,
            )

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
