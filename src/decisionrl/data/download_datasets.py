"""Download AG News / DAIR Emotion / Banking77 / SMS Spam / CLINC OOS."""
from .paths import data_path, require_empty_output

import os

from datasets import load_dataset

OUT = str(data_path("classification_raw"))


def save_splits(ds_dict, name):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    for split, ds in ds_dict.items():
        path = os.path.join(d, f"{split}.csv")
        ds.to_csv(path, index=False)
        print(f"  {name}/{split}.csv  rows={len(ds)}  cols={ds.column_names}")
        label_col = next((c for c in ds.column_names if c in ("label", "labels")), None)
        if label_col:
            from collections import Counter
            top = Counter(ds[label_col]).most_common(5)
            print(f"    label counts (top5): {top}")


def main():
    require_empty_output(OUT)

    print("== AG News (fancyzhx/ag_news) ==")
    save_splits(load_dataset("fancyzhx/ag_news"), "ag_news")

    print("== DAIR Emotion (dair-ai/emotion) ==")
    save_splits(load_dataset("dair-ai/emotion"), "emotion")

    print("== SMS Spam (ucirvine/sms_spam, plain_text) ==")
    save_splits(load_dataset("ucirvine/sms_spam", "plain_text"), "sms_spam")

    print("== CLINC OOS plus (clinc/clinc_oos, plus) ==")
    # intent 列转为字符串标签（含 oos），并额外保存去掉 oos 的 150 类版本
    d = os.path.join(OUT, "clinc_oos_plus")
    os.makedirs(d, exist_ok=True)
    for split, ds in load_dataset("clinc/clinc_oos", "plus").items():
        lab = ds.features["intent"]
        ds = ds.map(
            lambda x: {"intent_name": lab.int2str(x["intent"])}, remove_columns=["intent"]
        ).rename_column("intent_name", "intent")
        ds.to_csv(os.path.join(d, f"{split}.csv"), index=False)
        no = ds.filter(lambda x: x["intent"] != "oos")
        no.to_csv(os.path.join(d, f"{split}_no_oos.csv"), index=False)
        print(f"  clinc_oos_plus/{split}.csv  rows={len(ds)}  intents={len(set(ds['intent']))}")
        print(f"  clinc_oos_plus/{split}_no_oos.csv  rows={len(no)}")

    print("== Banking77 (PolyAI GitHub raw CSV) ==")
    bd = os.path.join(OUT, "banking77")
    os.makedirs(bd, exist_ok=True)
    for split in ("train", "test"):
        url = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/{split}.csv"
        import urllib.request
        dst = os.path.join(bd, f"{split}.csv")
        urllib.request.urlretrieve(url, dst)
        import csv as _csv
        with open(dst, newline="") as f:
            rows = list(_csv.reader(f))
        labels = sorted({r[0] for r in rows[1:]})
        print(f"  banking77/{split}.csv  rows={len(rows)-1}  header={rows[0]}  n_labels={len(labels)}")


if __name__ == "__main__":
    main()
