import importlib.util
import json
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "chd_build_sft_dataset.py"
SPEC = importlib.util.spec_from_file_location("chd_build_sft_dataset", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_convert_row_preserves_label_and_builds_sharegpt_fields():
    row = {
        "id": "sample-1",
        "case_id": "case-1",
        "group_id": "case-1",
        "hospital": "GXFY",
        "diagnosis": "Hypoplastic Ventricles",
        "image": "/tmp/demo.png",
        "stage": "train",
    }

    converted = MODULE.convert_row(row)

    assert converted["messages"][0]["role"] == "user"
    assert converted["messages"][1]["content"] == "Hypoplastic Ventricles"
    assert converted["images"] == ["/tmp/demo.png"]
    assert converted["case_id"] == "case-1"


def test_convert_jsonl_writes_sharegpt_rows(tmp_path):
    input_path = tmp_path / "train.jsonl"
    output_path = tmp_path / "train_sft.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "id": "sample-2",
                "case_id": "case-2",
                "group_id": "case-2",
                "hospital": "GXFY",
                "diagnosis": "Normal",
                "image": "/tmp/normal.png",
                "stage": "train",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    num_rows = MODULE.convert_jsonl(input_path, output_path)
    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]

    assert num_rows == 1
    assert rows[0]["messages"][1]["content"] == "Normal"
    assert rows[0]["images"] == ["/tmp/normal.png"]
