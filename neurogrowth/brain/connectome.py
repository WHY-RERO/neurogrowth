from __future__ import annotations

from pathlib import Path

import numpy as np

from .circuit import Circuit

ANNOTATIONS = "neuron_annotations.tsv"
CONNECTIONS = "proofread_connections_783.feather"
MIN_SYN = 3


def available(connectome_dir: Path) -> bool:
    d = Path(connectome_dir)
    return (d / ANNOTATIONS).exists() and (d / CONNECTIONS).exists()


def build_flywire_circuit(connectome_dir: Path, n_features: int, side: str = "right",
                          max_kc: int | None = None, seed: int = 7) -> Circuit:
    import pandas as pd

    d = Path(connectome_dir)
    ann = pd.read_csv(d / ANNOTATIONS, sep="\t", low_memory=False,
                      usecols=["root_id", "cell_class", "cell_type", "side"])
    ann = ann[ann["side"] == side]
    cols = ["pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count"]
    con = pd.read_feather(d / CONNECTIONS, columns=cols)
    con = con[con["syn_count"] >= MIN_SYN]

    kcs = ann[ann["cell_class"] == "Kenyon_Cell"]
    pns = ann[ann["cell_class"] == "ALPN"]
    mbons = ann[ann["cell_class"] == "MBON"]
    dans = ann[ann["cell_class"] == "DAN"]
    kc_ids = set(kcs["root_id"])

    pn_type = dict(zip(pns["root_id"], pns["cell_type"].fillna("unknown")))
    pk = con[con["pre_pt_root_id"].isin(pn_type) & con["post_pt_root_id"].isin(kc_ids)].copy()
    pk["pn_type"] = pk["pre_pt_root_id"].map(pn_type)
    pk = pk.groupby(["post_pt_root_id", "pn_type"], as_index=False)["syn_count"].sum()
    top_types = (pk.groupby("pn_type")["syn_count"].sum().sort_values(ascending=False)
                 .head(n_features).index.tolist())
    if len(top_types) < n_features:
        raise ValueError(f"only {len(top_types)} PN types connect to KCs; need {n_features}")
    pk = pk[pk["pn_type"].isin(top_types)]
    kc_list = sorted(pk["post_pt_root_id"].unique())
    if max_kc and len(kc_list) > max_kc:
        rng = np.random.default_rng(seed)
        kc_list = sorted(rng.choice(kc_list, size=max_kc, replace=False))
    kc_index = {k: i for i, k in enumerate(kc_list)}
    type_index = {t: i for i, t in enumerate(top_types)}
    pk = pk[pk["post_pt_root_id"].isin(kc_index)]
    pn_to_kc = np.zeros((len(kc_list), n_features), dtype=np.float32)
    pn_to_kc[pk["post_pt_root_id"].map(kc_index).to_numpy(), pk["pn_type"].map(type_index).to_numpy()] = \
        pk["syn_count"].to_numpy(dtype=np.float32)

    mbon_type = dict(zip(mbons["root_id"], mbons["cell_type"].fillna("MBON?")))
    km = con[con["pre_pt_root_id"].isin(kc_index) & con["post_pt_root_id"].isin(mbon_type)].copy()
    km["mbon_type"] = km["post_pt_root_id"].map(mbon_type)
    km = km.groupby(["mbon_type", "pre_pt_root_id"], as_index=False)["syn_count"].sum()

    dan_cluster = dict(zip(dans["root_id"], dans["cell_type"].fillna("").str[:4]))
    dm = con[con["pre_pt_root_id"].isin(dan_cluster) & con["post_pt_root_id"].isin(mbon_type)].copy()
    dm["cluster"] = dm["pre_pt_root_id"].map(dan_cluster)
    dm["mbon_type"] = dm["post_pt_root_id"].map(mbon_type)
    dm["pam"] = np.where(dm["cluster"].str.startswith("PAM"), dm["syn_count"], 0)
    dm["ppl1"] = np.where(dm["cluster"] == "PPL1", dm["syn_count"], 0)
    dan_in = dm.groupby("mbon_type")[["pam", "ppl1"]].sum()

    kc_class = dict(zip(kcs["root_id"], kcs["cell_type"].fillna("")))
    names, valence, timescale, rows = [], [], [], []
    for mtype, grp in km.groupby("mbon_type"):
        if mtype not in dan_in.index or len(grp) < 20:
            continue
        pam, ppl1 = dan_in.loc[mtype, "pam"], dan_in.loc[mtype, "ppl1"]
        if pam == ppl1:
            continue
        gamma_syn = grp[grp["pre_pt_root_id"].map(kc_class).str.startswith("KCg")]["syn_count"].sum()
        ts = "fast" if gamma_syn > 0.5 * grp["syn_count"].sum() else "slow"
        row = np.zeros(len(kc_list), dtype=bool)
        row[grp["pre_pt_root_id"].map(kc_index).to_numpy()] = True
        names.append(str(mtype))
        valence.append(-1 if pam > ppl1 else 1)
        timescale.append(ts)
        rows.append(row)

    circ = Circuit(
        pn_to_kc=pn_to_kc, kc_to_mbon=np.array(rows), valence=np.array(valence),
        timescale=np.array(timescale), source="flywire_783", mbon_names=names,
        meta={"side": side, "pn_types": top_types, "n_kc_total": len(kc_ids), "min_syn": MIN_SYN,
              "citation": "Dorkenwald et al. 2024 & Schlegel et al. 2024, Nature (FlyWire, v783)"},
    )
    circ.validate()
    return circ
