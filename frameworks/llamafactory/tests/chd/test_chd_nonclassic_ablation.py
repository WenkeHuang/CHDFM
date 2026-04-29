import importlib.util
import json
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "chd_build_nonclassic_ablation.py"
SPEC = importlib.util.spec_from_file_location("chd_build_nonclassic_ablation", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_should_keep_row_matches_variant_rules():
    hv_nonclassic = {"diagnosis": "Hypoplastic Ventricles", "standard": "Non-Classic"}
    avsd_nonclassic = {"diagnosis": "Atrioventricular Septal Defect", "standard": "Non-Classic"}
    normal_classic = {"diagnosis": "Normal", "standard": "Classic"}

    assert not MODULE.should_keep_row(hv_nonclassic, "classic_only")
    assert MODULE.should_keep_row(hv_nonclassic, "hv_nonclassic_only")
    assert not MODULE.should_keep_row(hv_nonclassic, "avsd_nonclassic_only")
    assert MODULE.should_keep_row(hv_nonclassic, "hv_avsd_nonclassic")

    assert not MODULE.should_keep_row(avsd_nonclassic, "classic_only")
    assert not MODULE.should_keep_row(avsd_nonclassic, "hv_nonclassic_only")
    assert MODULE.should_keep_row(avsd_nonclassic, "avsd_nonclassic_only")
    assert MODULE.should_keep_row(avsd_nonclassic, "hv_avsd_nonclassic")

    for variant in MODULE.VARIANTS:
        assert MODULE.should_keep_row(normal_classic, variant)


def test_distribution_tables_include_case_counts():
    split_rows = {
        "train": [
            {"diagnosis": "Normal", "hospital": "BJFC", "group_id": "c1"},
            {"diagnosis": "Normal", "hospital": "BJFC", "group_id": "c1"},
            {"diagnosis": "Hypoplastic Ventricles", "hospital": "GXFY", "group_id": "c2"},
        ],
        "test": [],
        "ood": [],
    }

    by_class, by_hospital, by_hospital_class = MODULE.build_distribution_tables(split_rows)

    normal_row = next(row for row in by_class if row["split"] == "train" and row["diagnosis"] == "Normal")
    hospital_row = next(row for row in by_hospital if row["split"] == "train" and row["hospital"] == "BJFC")
    hospital_class_row = next(
        row
        for row in by_hospital_class
        if row["split"] == "train" and row["hospital"] == "BJFC" and row["diagnosis"] == "Normal"
    )

    assert normal_row["sample_count"] == 2
    assert normal_row["case_count"] == 1
    assert hospital_row["sample_count"] == 2
    assert hospital_row["case_count"] == 1
    assert hospital_class_row["sample_count"] == 2
    assert hospital_class_row["case_count"] == 1


def test_register_dataset_info_appends_variant_entries(tmp_path):
    dataset_info_path = tmp_path / "dataset_info.json"
    dataset_info_path.write_text(json.dumps({"demo": {"file_name": "demo.jsonl"}}, indent=2), encoding="utf-8")

    output_root = tmp_path / "data"
    (output_root / "classic_only").mkdir(parents=True)

    MODULE.register_dataset_info(dataset_info_path, output_root, ["classic_only"])
    data = json.loads(dataset_info_path.read_text(encoding="utf-8"))

    assert "demo" in data
    assert "chd_nonclassic_ablation_normal1500_classic_only_train" in data
    assert data["chd_nonclassic_ablation_normal1500_classic_only_test"]["file_name"].endswith(
        "classic_only/test.jsonl"
    )
