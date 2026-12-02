"""Offline regression checks: synthetic records only, no production data or network."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from decisionrl.data import convert_to_jsonl as hard
from decisionrl.data import validate_jsonl as validate
from decisionrl.data import convert_decisions as decisions
from decisionrl.data import convert_softlabels_to_jsonl as soft
from decisionrl.data import extract_s1_jev_softlabels as extract
from decisionrl.data import merge_sample
from decisionrl.data.paths import require_empty_output
from decisionrl.data.validate_softlabel_delivery import check_line, no_dup_object

PROJECT = Path(__file__).resolve().parents[1]


def record(index, source="decisionpivot", suffix="general", soft_label=False):
    qid = f"{source}-{index:06d}-{suffix}"
    return {"state": f"synthetic input {index}", "questions": {qid: {
        "type": "choice", "instructions": "Choose one", "criteria": {"a": "A", "b": "B"}}},
        "gold": {qid: {"probabilities": {"a": .7 if soft_label else 1., "b": .3 if soft_label else 0.}}}}


def write_records(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class DataTests(unittest.TestCase):
    def test_classification_conversion_and_source_label_crosscheck(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp) / "raw", Path(tmp) / "out"
            specs = {
                "ag_news": (["label", "text"], [str(i) for i in range(4)], ["train", "test"]),
                "emotion": (["label", "text"], [str(i) for i in range(6)], ["train", "validation", "test"]),
                "sms_spam": (["label", "sms"], ["0", "1"], ["train"]),
                "banking77": (["category", "text"], sorted(hard.BANKING77_DESC), ["train", "test"]),
                "clinc_oos_plus": (["intent", "text"], sorted(hard.CLINC_DESC), ["train", "validation", "test"]),
            }
            for name, (header, labels, splits) in specs.items():
                folder = raw / name
                folder.mkdir(parents=True)
                for split in splits:
                    for no_oos in ([False, True] if name == "clinc_oos_plus" else [False]):
                        suffix = "_no_oos" if no_oos else ""
                        with (folder / f"{split}{suffix}.csv").open("w", newline="") as f:
                            writer = csv.writer(f); writer.writerow(header)
                            writer.writerows((label, f"fixture {label}") for label in labels
                                             if not no_oos or label != "oos")
            with patch.multiple(hard, SRC=str(raw), DST=str(out)), patch.multiple(validate, SRC=str(raw), DST=str(out)):
                with contextlib.redirect_stdout(io.StringIO()):
                    hard.main()
                for name, cfg in validate.DATASETS.items():
                    total, errors = validate.validate_dataset(name, cfg)
                    self.assertGreater(total, 0)
                    self.assertEqual(errors, [], name)
                path = out / "ag_news/train.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                qid = next(iter(rows[0]["gold"]))
                rows[0]["gold"][qid]["probabilities"] = {"World": 0., "Sports": 1., "Business": 0., "Sci/Tech": 0.}
                write_records(path, rows)
                self.assertTrue(validate.validate_dataset("ag_news", validate.DATASETS["ag_news"])[1])

    def test_sampling_is_identical_across_python_hash_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = []
            for run, hash_seed in enumerate(("1", "999")):
                root = Path(tmp) / str(run)
                write_records(root / "processed/decisions/task/train_hard.jsonl", [record(i) for i in range(90)])
                write_records(root / "processed/decisions/task/test_soft.jsonl", [record(i, soft_label=True) for i in range(90, 120)])
                env = {**os.environ, "PYTHONPATH": str(PROJECT / "src"), "PYTHONHASHSEED": hash_seed}
                subprocess.run([sys.executable, "-m", "decisionrl.data", "sample", "--data-root", str(root), "--limit", "17"],
                               env=env, check=True, capture_output=True)
                files = sorted((root / "processed/decisions_sample/task").glob("*.jsonl"))
                outputs.append({p.name: p.read_bytes() for p in files})
                self.assertEqual(sum(len(p.read_text().splitlines()) for p in files), 17)
            self.assertEqual(outputs[0], outputs[1])

    def test_merge_preserves_sources_and_all_splits_with_unique_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "sample", Path(tmp) / "merged"
            multi = record(0)
            qid = next(iter(multi["questions"]))
            multi["questions"][qid + "-second"] = dict(multi["questions"][qid])
            multi["gold"][qid + "-second"] = multi["gold"][qid]
            write_records(source / "decisionpivot-task1/validation_hard.jsonl", [multi])
            write_records(source / "decisionpivot-task2/calib_soft.jsonl", [record(0, soft_label=True)])
            write_records(source / "eikos_decisions/train_hard.jsonl", [record(0, source="eikos_decisions")])
            before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*.jsonl")}
            with patch.multiple(merge_sample, SRC=source, DST=output), contextlib.redirect_stdout(io.StringIO()):
                merge_sample.main()
            self.assertEqual(before, {p.relative_to(source): p.read_bytes() for p in source.rglob("*.jsonl")})
            ids = []
            for p in (output / "decisionpivot").glob("*.jsonl"):
                for line in p.read_text().splitlines():
                    r = json.loads(line); ids.extend(r["questions"])
                    self.assertEqual(set(r["questions"]), set(r["gold"]))
            self.assertEqual(len(ids), 3)
            self.assertEqual(len(set(ids)), 3)
            self.assertTrue((output / "eikos_decisions/train_hard.jsonl").exists())

    def test_output_overwrite_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "existing"; path.mkdir(); (path / "keep").write_text("important")
            with self.assertRaises(FileExistsError):
                require_empty_output(path)
            self.assertEqual((path / "keep").read_text(), "important")

    def test_soft_label_normalization_and_source_splits(self):
        keys, probs, error = extract.normalize_distribution(.25, "noul")
        self.assertEqual(keys, ["false", "true"])
        self.assertEqual(probs, [.75, .25]); self.assertIsNone(error)
        self.assertIsNotNone(extract.normalize_distribution([float("nan"), 1])[2])
        question, probs = soft.build_noul({"instructions": "True?"}, ["yes", "no"], [.7, .3])
        self.assertEqual(probs, {"true": .7, "false": .3})
        self.assertEqual(set(question["criteria"]), {"true", "false"})
        self.assertEqual(soft.split_of("s1_arena", "social.jsonl", None), "test")
        self.assertEqual(soft.split_of("jevalt_data", "en__calib.jsonl", None), "calib")

    def test_validator_rejects_bad_probabilities_and_duplicate_ids(self):
        good = record(0, soft_label=True)
        ids = set(); check_line(json.dumps(good), ids)
        with self.assertRaises(AssertionError):
            check_line(json.dumps(good), ids)
        qid = next(iter(good["gold"]))
        good["gold"][qid]["probabilities"]["a"] = float("nan")
        with self.assertRaises(AssertionError):
            check_line(json.dumps(good), set())
        with self.assertRaises(AssertionError):
            json.loads('{"a":1,"a":2}', object_pairs_hook=no_dup_object)

    def test_synth_conversion_is_rebuilt_from_fresh_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp) / "raw", Path(tmp) / "out"
            item = {"state": "fixture", "state_is_json": False, "domain": "sample",
                    "questions": json.dumps({"q": {"type": "choice", "instructions": "Choose", "criteria": {"a": "A", "b": "B"}}}),
                    "gold": json.dumps({"q": "a"})}
            for split in ("train", "validation"):
                write_records(raw / f"typed-decisions-synth/data/{split}.jsonl", [item])
            with patch.multiple(decisions, SRC=str(raw), DST=str(out)):
                self.assertEqual(decisions.convert_synth(), {"train": 1, "validation": 1})
            ids = [next(iter(json.loads(p.read_text())["questions"])) for p in sorted(out.rglob("*.jsonl"))]
            self.assertEqual(len(set(ids)), 2)

    def test_assembler_excludes_duplicated_train_aggregate(self):
        from decisionrl.data import assemble_softlabels as assembly
        from decisionrl.data.paths import data_path
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"DECISIONRL_DATA_ROOT": tmp}):
            for source, prefix, _ in assembly.EXTRACTED:
                write_records(data_path(source) / "data" / (prefix + "train.jsonl"), [record(0)])
            write_records(data_path("s1_jev") / "data/jev_nononehot__TRAIN_ONLY.jsonl", [record(0)])
            for name in ("opendecisions", "jevalt_data", "jevalt_bench"):
                write_records(data_path("other_soft") / name / "test.jsonl", [record(0)])
            with contextlib.redirect_stdout(io.StringIO()):
                assembly.main()
            self.assertEqual(len(list(data_path("soft_sources").rglob("*.jsonl"))), 7)
            self.assertFalse(list(data_path("soft_sources").rglob("*TRAIN_ONLY*")))


if __name__ == "__main__":
    unittest.main()
