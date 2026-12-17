from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neurogrowth.brain import connectome
from neurogrowth.brain.mushroom_body import MushroomBody


@pytest.fixture
def fake_flywire(tmp_path):
    rng = np.random.default_rng(0)
    rows, rid = [], 1000
    def add(cls, ctype, n):
        nonlocal rid
        ids = []
        for _ in range(n):
            rid += 1
            rows.append({"root_id": rid, "cell_class": cls, "cell_type": ctype, "side": "right"})
            ids.append(rid)
        return ids
    pn_types = [f"G{i}_adPN" for i in range(12)]
    pns = {t: add("ALPN", t, 2) for t in pn_types}
    kcg = add("Kenyon_Cell", "KCg-m", 60)
    kcab = add("Kenyon_Cell", "KCab", 60)
    mb_app_fast, mb_avo_fast = add("MBON", "MBON11", 1), add("MBON", "MBON04", 1)
    mb_app_slow, mb_avo_slow = add("MBON", "MBON14", 1), add("MBON", "MBON07", 1)
    pam, ppl1 = add("DAN", "PAM08", 3), add("DAN", "PPL101", 2)
    add("ALPN", "G0_adPN", 1)[0]
    rows.append({"root_id": 1, "cell_class": "Kenyon_Cell", "cell_type": "KCab", "side": "left"})
    con = []
    for kc in kcg + kcab:
        for t in rng.choice(pn_types, 6, replace=False):
            con.append((int(rng.choice(pns[t])), kc, "MB_CA_R", int(rng.integers(3, 12))))
    for kc in kcg:
        con += [(kc, mb_app_fast[0], "MB_ML_R", 5), (kc, mb_avo_fast[0], "MB_ML_R", 5)]
    for kc in kcab:
        con += [(kc, mb_app_slow[0], "MB_VL_R", 5), (kc, mb_avo_slow[0], "MB_VL_R", 5)]
    for d in pam:
        con += [(d, mb_avo_fast[0], "MB_ML_R", 10), (d, mb_avo_slow[0], "MB_VL_R", 10)]
    for d in ppl1:
        con += [(d, mb_app_fast[0], "MB_ML_R", 10), (d, mb_app_slow[0], "MB_VL_R", 10)]
    con.append((kcg[0], mb_app_fast[0], "MB_ML_R", 1))
    pd.DataFrame(rows).assign(supervoxel_id=0).to_csv(tmp_path / connectome.ANNOTATIONS, sep="\t", index=False)
    pd.DataFrame(con, columns=["pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count"]) \
        .assign(gaba_avg=0.0, ach_avg=0.9).to_feather(tmp_path / connectome.CONNECTIONS)
    return tmp_path


def test_build_circuit_from_flywire_schema(fake_flywire):
    assert connectome.available(fake_flywire)
    c = connectome.build_flywire_circuit(fake_flywire, n_features=10)
    assert c.source == "flywire_783"
    assert c.n_pn == 10 and c.n_kc == 120 and c.n_mbon == 4
    by_name = dict(zip(c.mbon_names, zip(c.valence, c.timescale)))
    assert by_name["MBON04"] == (-1, "fast")
    assert by_name["MBON11"] == (1, "fast")
    assert by_name["MBON07"] == (-1, "slow")
    assert by_name["MBON14"] == (1, "slow")
    assert (c.pn_to_kc > 0).sum(axis=1).max() <= 6


def test_flywire_circuit_learns(fake_flywire):
    c = connectome.build_flywire_circuit(fake_flywire, n_features=10)
    mb = MushroomBody(c, sparsity=0.1)
    x = np.zeros(10, dtype=np.float32)
    x[[1, 4, 7]] = 1
    v0 = mb.evaluate(x, explore=False).value
    for _ in range(5):
        kc = mb.kc_code(x)
        mb.learn(kc, 24, 1.0)
        mb.learn(kc, 168, 1.0)
    assert mb.evaluate(x, explore=False).value > v0 + 0.3


def test_missing_files_not_available(tmp_path):
    assert not connectome.available(tmp_path)


REAL_DIR = Path("data/connectome")


@pytest.mark.skipif(not connectome.available(REAL_DIR), reason="FlyWire data not downloaded")
def test_real_flywire_circuit():
    from neurogrowth.brain.encoder import FeatureSpace
    c = connectome.build_flywire_circuit(REAL_DIR, n_features=FeatureSpace().size)
    assert c.n_kc > 2000 and c.n_mbon >= 10
    names = dict(zip(c.mbon_names, c.valence))
    assert names.get("MBON09") == -1 and names.get("MBON14") == 1
