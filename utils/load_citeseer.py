# -*- coding: utf-8 -*-
import numpy as np
import torch
import random
import os
import csv
import pandas as pd
from collections import defaultdict

data = torch.load(f"dataset/citeseer/citeseer_random_sbert.pt", weights_only=False)



def safe_text(x):
    if x is None:
        return ""
    return str(x).replace("\n", " ").replace("\r", " ").strip()


def merge_title_abstract(title, abstract):
    """将 title 和 abstract 合并为一个字符串，空值安全"""
    title = safe_text(title)
    abstract = safe_text(abstract)
    if title and abstract:
        return f"{title}: {abstract}"
    return title or abstract


def build_reference_map(edge_index, num_nodes, direction="src_to_dst"):
    ref_map = defaultdict(list)
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()

    if direction == "src_to_dst":
        for s, d in zip(src, dst):
            ref_map[s].append(d)
    elif direction == "dst_to_src":
        for s, d in zip(src, dst):
            ref_map[d].append(s)
    else:
        raise ValueError("direction must be 'src_to_dst' or 'dst_to_src'")

    for i in range(num_nodes):
        if i not in ref_map:
            ref_map[i] = []
    return ref_map



def get_citeseer_casestudy(data, num_nodes, seed=42, train_ratio=0.8, test_ratio=0.2):
    assert abs(train_ratio + test_ratio - 1.0) < 1e-6, \
        "train_ratio + test_ratio == 1"

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    node_id = np.arange(num_nodes)
    np.random.shuffle(node_id)

    n_train = int(round(num_nodes * train_ratio))
    n_train = min(max(n_train, 0), num_nodes)

    train_id = np.sort(node_id[:n_train])
    test_id  = np.sort(node_id[n_train:])

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask   = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask  = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_id] = True
    test_mask[test_id]   = True

    data.train_mask = train_mask
    data.val_mask   = val_mask
    data.test_mask  = test_mask
    if hasattr(data, "train_masks"):
        data.train_masks = [train_mask]
    if hasattr(data, "val_masks"):
        data.val_masks = [val_mask]
    if hasattr(data, "test_masks"):
        data.test_masks = [test_mask]

    return train_mask, test_mask


# =========================
# 4. 构建 train / test
# =========================
def build_citeseer_text_with_references_by_mask(
    data,
    seed=42, train_ratio=0.8, test_ratio=0.2,
    max_ref_len=500, max_refs=3,
    ref_direction="src_to_dst",
):

    num_nodes = len(data.raw_texts)

    train_mask, test_mask = get_citeseer_casestudy(
        data, num_nodes, seed=seed, train_ratio=train_ratio, test_ratio=test_ratio
    )

    ref_map = build_reference_map(data.edge_index, num_nodes, direction=ref_direction)

    all_data = []
    for i in range(num_nodes):
        raw_text = safe_text(data.raw_texts[i])
        label = data.category_names[i] if hasattr(data, "category_names") else None

        ref_ids = [rid for rid in ref_map.get(i, []) if rid != i]

        ref_texts = []
        for rid in ref_ids[:max_refs]:
            ref_text = safe_text(data.raw_texts[rid])
            if not ref_text:
                continue
            if max_ref_len is not None and len(ref_text) > max_ref_len:
                ref_text = ref_text[:max_ref_len] + "..."
            ref_texts.append(ref_text)

        all_data.append({
            "raw_texts": raw_text,
            "references": ref_texts,
            "label": label,
        })

    train_data = [all_data[i] for i in range(num_nodes) if train_mask[i]]
    test_data  = [all_data[i] for i in range(num_nodes) if test_mask[i]]

    return train_data, test_data


def save_to_csv(data_list, path, ref_sep=" ||| "):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    rows = []
    for item in data_list:
        refs = item.get("references", [])
        if isinstance(refs, (list, tuple)):
            refs_str = ref_sep.join(str(r) for r in refs)
        else:
            refs_str = "" if refs is None else str(refs)

        rows.append({
            "raw_texts": item.get("raw_texts", ""),
            "references": refs_str,
            "label": item.get("label", ""),
        })

    df = pd.DataFrame(rows, columns=["raw_texts", "references", "label"])
    df.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL)


if __name__ == "__main__":
    TRAIN_RATIO = 0.8
    TEST_RATIO  = 0.2
    SEED        = 42
    MAX_REF_LEN = 500
    MAX_REFS    = 3
    REF_DIRECTION = "src_to_dst"

    train_set, test_set = build_citeseer_text_with_references_by_mask(
        data,
        seed=SEED, train_ratio=TRAIN_RATIO, test_ratio=TEST_RATIO,
        max_ref_len=MAX_REF_LEN, max_refs=MAX_REFS,
        ref_direction=REF_DIRECTION,
    )


    save_to_csv(train_set, "dataset/citeseer/train.csv")
    save_to_csv(test_set,  "dataset/citeseer/test.csv")