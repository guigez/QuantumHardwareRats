"""Exportacao dos angulos e degraus 0 e 0b, sem QPU.

Os testes do Qiskit sao pulados se ele nao estiver instalado
(requirements-hardware.txt).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

import hybrid_hardware as hw
from hybrid_train import evaluate_on_test, run_candidate

CFG = {"input_size": [32, 32], "pretrained": False, "train_layer4": True,
       "head": "vqc", "output": "softmax", "n_qubits": 3, "n_layers": 2,
       "epochs": 1, "patience": 0, "lr_patience": 1, "batch_size": 4, "num_workers": 0,
       "augment": False, "seed": 7, "use_class_weights": True,
       "class_weight_scheme": "balanced"}


def _head(kind, n, L, seed=0):
    rng = np.random.default_rng(seed)
    forma = (L, n, 3) if kind == "strongly" else (L, n)
    return hw.Head(kind, n, L, rng.uniform(0, 2 * np.pi, forma),
                   rng.normal(size=(2, n)), rng.normal(size=2))


@pytest.mark.parametrize("kind", ["strongly", "basic"])
@pytest.mark.parametrize("n,L", [(2, 1), (3, 2), (4, 4)])
def test_traducao_qiskit_bate_com_pennylane(kind, n, L):
    pytest.importorskip("qiskit")
    head = _head(kind, n, L, seed=n * 10 + L)
    theta = np.random.default_rng(1).uniform(-np.pi / 2, np.pi / 2, (16, n))
    z_pl = hw.expvals_pennylane(head, theta)
    z_qk = hw.expvals_estimator(head, theta)
    assert z_qk.shape == (16, n)
    np.testing.assert_allclose(z_qk, z_pl, atol=1e-9)


def test_sorteio_estratificado_e_reprodutivel():
    y = np.array([0] * 30 + [1] * 5)
    a = hw.stratified_indices(y, 20, seed=3)
    assert (y[a] == 0).sum() == 10 and (y[a] == 1).sum() == 5   # classe pequena entra inteira
    assert len(set(a)) == len(a)
    np.testing.assert_array_equal(a, hw.stratified_indices(y, 20, seed=3))


@pytest.fixture
def familia_treinada(synthetic_fold, tmp_path):
    """Uma pasta de familia como a do grid: net_000/, best_selection.json, predictions_test.csv."""
    fold_csv, img_dir, nomes = synthetic_fold
    fam = tmp_path / "h1_vqc"
    net = fam / "net_000"
    dev = torch.device("cpu")
    run_candidate(fold_csv, img_dir, CFG, net, dev, len(nomes), nomes)
    evaluate_on_test(net, fold_csv, img_dir, CFG, dev, len(nomes), nomes, fam)
    (fam / "best_selection.json").write_text(json.dumps(
        {"best_config_id": "net_000", "net_dir": str(net), "cand_dir": str(net),
         "selected_by": "val_f1_macro"}))
    return fold_csv, img_dir, nomes, fam


def test_export_reproduz_o_grid(familia_treinada):
    fold_csv, img_dir, nomes, fam = familia_treinada
    sizes = {"test_sub": 4, "calib": 6, "val_sub": 2}
    out = hw.export_fold(fam, fold_csv, img_dir, torch.device("cpu"), sizes, seed=11)

    for nome in hw.SETS:
        a = hw.load_angles(fam, nome)
        assert a["theta"].shape[1] == 3
        assert np.all(np.abs(a["theta"]) <= np.pi / 2 + 1e-9)
    assert set(hw.load_angles(fam, "calib")["subject"]) <= {2, 3}   # so animais de treino
    assert set(hw.load_angles(fam, "val_sub")["subject"]) == {9}
    assert len(hw.load_angles(fam, "test")["y"]) == 12              # teste inteiro

    info = json.loads((out / "export_info.json").read_text())
    assert info["sets"]["test_sub"]["n"] == 4 and "_env" in info

    r = hw.check_rung0(fam)
    assert r["ok"], r
    r0 = hw.run_rung0(fam, nomes)
    assert r0["test"]["max_abs_prob_diff_vs_export"] < 1e-5
    pred = pd.read_csv(out / "predictions_rung0_test.csv")
    assert {"z_0", "z_1", "z_2", "prob_0", "prob_1"} <= set(pred.columns)


def test_rung0_acusa_divergencia(familia_treinada):
    fold_csv, img_dir, nomes, fam = familia_treinada
    hw.export_fold(fam, fold_csv, img_dir, torch.device("cpu"),
                   {"test_sub": 4, "calib": 6, "val_sub": 2}, seed=11)
    grid = pd.read_csv(fam / "predictions_test.csv")
    grid.loc[0, "y_pred"] = 1 - grid.loc[0, "y_pred"]
    grid.to_csv(fam / "predictions_test.csv", index=False)
    r = hw.check_rung0(fam)
    assert not r["ok"] and r["classes_discordantes"] == 1


def test_rung0b_na_familia(familia_treinada):
    pytest.importorskip("qiskit")
    fold_csv, img_dir, nomes, fam = familia_treinada
    hw.export_fold(fam, fold_csv, img_dir, torch.device("cpu"),
                   {"test_sub": 4, "calib": 6, "val_sub": 2}, seed=11)
    r = hw.check_rung0b(fam)
    assert r["ok"], r
