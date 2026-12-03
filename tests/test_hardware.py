"""Exportacao dos angulos e degraus 0 a 2, sem QPU.

Os testes do Qiskit sao pulados se ele nao estiver instalado
(requirements-hardware.txt).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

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


def test_sorteio_por_animal_divide_a_cota_e_redistribui():
    # Classe 0: animal 1 tem 100 quadros, 2 tem 100, 3 so tem 4.
    # Classe 1: 50 em cada animal.
    y = np.array([0] * 204 + [1] * 150)
    g = np.array([1] * 100 + [2] * 100 + [3] * 4 + [1] * 50 + [2] * 50 + [3] * 50)
    a = hw.stratified_indices(y, 60, seed=5, groups=g)
    assert len(set(a)) == len(a) == 60
    conta = {(int(s), int(c)): int(((g[a] == s) & (y[a] == c)).sum())
             for s in (1, 2, 3) for c in (0, 1)}
    assert conta[(3, 0)] == 4                                 # animal pequeno entra inteiro
    assert conta[(1, 0)] + conta[(2, 0)] == 26                # a sobra vai para os outros
    assert abs(conta[(1, 0)] - conta[(2, 0)]) <= 1
    assert [conta[(s, 1)] for s in (1, 2, 3)] == [10, 10, 10]
    np.testing.assert_array_equal(a, hw.stratified_indices(y, 60, seed=5, groups=g))


def test_reponderacao_recupera_a_proporcao_real():
    # Teste inteiro: 90% classe 0. Subconjunto balanceado: 10 + 10.
    y_ref = np.array([0] * 90 + [1] * 10); s_ref = np.ones(100, int)
    y = np.array([0] * 10 + [1] * 10); s = np.ones(20, int)
    w = hw.reweighting(y, s, y_ref, s_ref)
    np.testing.assert_allclose(w[:10].sum() / w.sum(), 0.9)
    # Acerta toda a classe 0 e erra toda a classe 1: acuracia real = 0,9.
    y_pred = np.zeros(20, int)
    m = hw.reweighted_metrics(y, y_pred, w, 2)
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["recall_macro"] == pytest.approx(0.5)            # revocacao nao muda


SIZES = {"test_sub": 4, "calib": 8, "val_sub": 2}


@pytest.fixture
def familia_treinada(synthetic_fold, tmp_path):
    """Uma execucao como a do grid: main_results/binary/{splits,fold_00/h1_vqc}."""
    fold_csv, img_dir, nomes = synthetic_fold
    results = tmp_path / "main_results"
    (results / "binary" / "splits").mkdir(parents=True)
    shutil.copy(fold_csv, results / "binary" / "splits" / "fold_00.csv")
    fam = results / "binary" / "fold_00" / "h1_vqc"
    net = fam / "net_000"
    dev = torch.device("cpu")
    run_candidate(fold_csv, img_dir, CFG, net, dev, len(nomes), nomes)
    evaluate_on_test(net, fold_csv, img_dir, CFG, dev, len(nomes), nomes, fam)
    (fam / "best_selection.json").write_text(json.dumps(
        {"best_config_id": "net_000", "net_dir": str(net), "cand_dir": str(net),
         "selected_by": "val_f1_macro"}))
    return fold_csv, img_dir, nomes, fam, results, tmp_path / "saida"


def _retrato(pasta: Path) -> dict:
    """Arquivo -> (tamanho, mtime) de tudo sob a pasta."""
    return {str(f.relative_to(pasta)): (f.stat().st_size, f.stat().st_mtime_ns)
            for f in pasta.rglob("*") if f.is_file()}


def test_export_reproduz_o_grid(familia_treinada):
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    antes = _retrato(results)
    hw.export_fold(fam, out, fold_csv, img_dir, torch.device("cpu"), SIZES, seed=11)

    for nome in hw.SETS:
        a = hw.load_angles(out, nome)
        assert a["theta"].shape[1] == 3
        assert np.all(np.abs(a["theta"]) <= np.pi / 2 + 1e-9)
    calib = hw.load_angles(out, "calib")
    for s in (2, 3):                     # so animais de treino, 2 por animal e classe
        for c in (0, 1):
            assert ((calib["subject"] == s) & (calib["y"] == c)).sum() == 2
    assert set(hw.load_angles(out, "val_sub")["subject"]) == {9}
    assert len(hw.load_angles(out, "test")["y"]) == 12              # teste inteiro

    info = json.loads((out / "export_info.json").read_text())
    assert info["sets"]["test_sub"]["n"] == 4 and "_env" in info
    assert info["sets"]["calib"]["estratos"] == "animal x classe"
    assert info["sets"]["calib"]["por_animal_classe"]["2_0"] == 2

    r = hw.check_rung0(fam, out)
    assert r["ok"], r
    r0 = hw.run_rung0(out, nomes)
    assert r0["test"]["max_abs_prob_diff_vs_export"] < 1e-5
    assert 0.0 <= r0["test_sub"]["f1_macro_reponderado"] <= 1.0
    pred = pd.read_csv(out / "predictions_rung0_test.csv")
    assert {"z_0", "z_1", "z_2", "prob_0", "prob_1"} <= set(pred.columns)
    assert "peso" in pd.read_csv(out / "predictions_rung0_test_sub.csv").columns
    assert (out / "metrics_rung0_test_sub_reweighted.csv").exists()
    assert _retrato(results) == antes          # a pasta do treino so e lida


def test_saida_nao_pode_ser_a_pasta_do_treino(familia_treinada):
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    with pytest.raises(ValueError):
        hw.export_fold(fam, fam, fold_csv, img_dir, torch.device("cpu"), SIZES, seed=11)


def test_rung0_acusa_divergencia(familia_treinada):
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    hw.export_fold(fam, out, fold_csv, img_dir, torch.device("cpu"), SIZES, seed=11)
    grid = pd.read_csv(fam / "predictions_test.csv")
    grid.loc[0, "y_pred"] = 1 - grid.loc[0, "y_pred"]
    grid.to_csv(fam / "predictions_test.csv", index=False)
    r = hw.check_rung0(fam, out)
    assert not r["ok"] and r["classes_discordantes"] == 1
    assert r["f1_macro_grid"] != r["f1_macro_export"]


@pytest.mark.parametrize("p_alto,passa", [(0.504, True), (0.8, False)])
def test_rung0_so_aceita_troca_na_fronteira(familia_treinada, p_alto, passa):
    """GPU x CPU: troca de classe so e tolerada em quadro quase empatado no grid."""
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    hw.export_fold(fam, out, fold_csv, img_dir, torch.device("cpu"), SIZES, seed=11)
    grid = pd.read_csv(fam / "predictions_test.csv")
    c = 1 - int(grid.loc[0, "y_pred"])
    grid.loc[0, "y_pred"] = c
    grid.loc[0, f"prob_{c}"], grid.loc[0, f"prob_{1 - c}"] = p_alto, 1 - p_alto
    grid.to_csv(fam / "predictions_test.csv", index=False)
    # f1_tol e prob_tol folgados: aqui so a margem decide
    r = hw.check_rung0(fam, out, margin_tol=0.1, f1_tol=1.0, prob_tol=1.0)
    assert r["classes_discordantes"] == 1 and r["ok"] is passa


def test_rung0b_na_familia(familia_treinada):
    pytest.importorskip("qiskit")
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    hw.export_fold(fam, out, fold_csv, img_dir, torch.device("cpu"), SIZES, seed=11)
    r = hw.check_rung0b(out)
    assert r["ok"], r


def test_cli_grava_so_em_main_results_hardware(familia_treinada):
    """O orquestrador inteiro: saida padrao ao lado, pasta do treino intacta."""
    pytest.importorskip("qiskit")
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    antes = _retrato(results)
    raiz = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(raiz / "run_hardware.py"), "all",
                        "--results_dir", str(results), "--images_dir", str(img_dir),
                        "--device", "cpu"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    saida = results.parent / "main_results_hardware" / "binary" / "fold_00" / "h1_vqc"
    for f in ("head.npz", "angles_test.npz", "rung0_check.json", "rung0b_check.json",
              "predictions_rung0_test_sub.csv", "export_info.json", "rung1_summary.json"):
        assert (saida / f).exists(), f
    assert _retrato(results) == antes


# ==========================================================================
# Degrau 1
# ==========================================================================
@pytest.mark.parametrize("kind", ["strongly", "basic"])
def test_probs_reproduzem_os_expvals(kind):
    head = _head(kind, 3, 2, seed=4)
    theta = np.random.default_rng(2).uniform(-np.pi / 2, np.pi / 2, (10, 3))
    p = hw.probs_pennylane(head, theta)
    assert p.shape == (10, 8)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-12)
    np.testing.assert_allclose(p @ hw.z_signs(3), hw.expvals_pennylane(head, theta), atol=1e-9)


def test_amostragem_sem_vies_e_com_o_erro_certo():
    head = _head("strongly", 3, 2, seed=5)
    theta = np.random.default_rng(3).uniform(-np.pi / 2, np.pi / 2, (4, 3))
    p = hw.probs_pennylane(head, theta)
    z0 = p @ hw.z_signs(3)
    rng = np.random.default_rng(0)
    amostras = np.stack([hw.sample_expvals(p, 256, rng) for _ in range(4000)])
    np.testing.assert_allclose(amostras.mean(0), z0, atol=0.01)
    np.testing.assert_allclose(amostras.std(0), np.sqrt((1 - z0 ** 2) / 256), rtol=0.1, atol=1e-3)


def test_rung1_na_familia(familia_treinada):
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    hw.export_fold(fam, out, fold_csv, img_dir, torch.device("cpu"), SIZES, seed=11)
    r = hw.run_rung1(out, nomes, shots_list=[64, 10 ** 7], reps=3, seed=1, floor_shots=64)
    z = np.load(out / "rung1_z_test.npz")["z"]
    assert z.shape == (2, 3, 12, 3)
    assert r["piso_ruido"]["shots"] == 64 and r["piso_ruido"]["f1_std"] >= 0
    muito = r["por_conjunto"]["test"][str(10 ** 7)]
    assert muito["mean_abs_dz"] < 1e-3
    assert muito["f1_mean"] == pytest.approx(r["rung0"]["test"]["f1_macro"])
    assert "f1_reponderado_mean" in r["por_conjunto"]["test_sub"]["64"]
    runs = pd.read_csv(out / "rung1_runs.csv")
    assert len(runs) == 2 * 2 * 3                       # conjuntos x shots x repeticoes
    # Reprodutivel: a mesma semente da os mesmos <Z>.
    hw.run_rung1(out, nomes, shots_list=[64, 10 ** 7], reps=3, seed=1, floor_shots=64)
    np.testing.assert_array_equal(np.load(out / "rung1_z_test.npz")["z"], z)


# ==========================================================================
# Degrau 2 (backend falso: sem conta, sem rede)
# ==========================================================================
def test_sampler_sem_ruido_bate_com_o_exato(tmp_path):
    """Layout fisico e ordem dos bits: sem ruido, as contagens dao o <Z> exato."""
    pytest.importorskip("qiskit_aer")
    head = _head("strongly", 3, 2, seed=8)
    theta = np.random.default_rng(4).uniform(-np.pi / 2, np.pi / 2, (6, 3))
    _, target, _ = hw.backend_snapshot(tmp_path / "be", "fake_manila")
    t, info = hw.transpiled_circuit(tmp_path, head, target, "fake_manila")
    assert len(info["layout_fisico"]) == 3 and info["portas_2q"] > 0
    z = hw.expvals_sampler(head, theta, hw.with_measurements(t), None, 40000, seed=1, batch=4)
    np.testing.assert_allclose(z, hw.expvals_pennylane(head, theta), atol=0.03)


def test_rung2_na_familia(familia_treinada):
    pytest.importorskip("qiskit_aer")
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    hw.export_fold(fam, out, fold_csv, img_dir, torch.device("cpu"), SIZES, seed=11)
    be_dir = out.parent / "_backend" / "fake_manila"
    r = hw.run_rung2(out, nomes, be_dir, "fake_manila", shots=1024, seed=3, batch=5, threads=1)
    assert r["backend"]["backend"] == "fake_manila" and r["backend"]["calibracao"]
    for f in ("transpiled_fake_manila.qpy", "transpile_fake_manila.json",
              "predictions_rung2_fake_manila_test_sub.csv",
              "metrics_rung2_fake_manila_test_sub_reweighted.csv",
              "rung2_fake_manila_z_test.npz", "rung2_fake_manila_summary.json"):
        assert (out / f).exists(), f
    for f in ("noise_model.pkl", "target.pkl", "backend_info.json"):
        assert (be_dir / f).exists(), f
    e = r["por_conjunto"]["test"]["execucoes"][0]
    assert 0.0 < e["encolhimento"] < 1.2
    # Segunda execucao: reusa o QPY e o retrato do backend, e da os mesmos <Z>.
    qpy_antes = (out / "transpiled_fake_manila.qpy").stat().st_mtime_ns
    z1 = np.load(out / "rung2_fake_manila_z_test.npz")["z"]
    hw.run_rung2(out, nomes, be_dir, "fake_manila", shots=1024, seed=3, batch=5, threads=1)
    assert (out / "transpiled_fake_manila.qpy").stat().st_mtime_ns == qpy_antes
    np.testing.assert_array_equal(np.load(out / "rung2_fake_manila_z_test.npz")["z"], z1)


def test_qpy_de_outra_arquitetura_e_recusado(tmp_path):
    pytest.importorskip("qiskit_aer")
    _, target, _ = hw.backend_snapshot(tmp_path / "be", "fake_manila")
    hw.transpiled_circuit(tmp_path, _head("strongly", 3, 2), target, "fake_manila")
    with pytest.raises(ValueError):
        hw.transpiled_circuit(tmp_path, _head("basic", 3, 2), target, "fake_manila")


# ==========================================================================
# Degrau 3 (modo local do Runtime com backend falso: sem conta, sem custo)
# ==========================================================================
def _familia_com_rung2(familia_treinada):
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    hw.export_fold(fam, out, fold_csv, img_dir, torch.device("cpu"), SIZES, seed=11)
    hw.ensure_calib_qpu(out, 4, seed=5)
    hw.run_rung2(out, nomes, out.parent / "_backend" / "fake_manila", "fake_manila",
                 shots=256, seed=3, batch=6, threads=1, sets=["test_sub", "calib_qpu"])
    return nomes, out


def test_calib_qpu_e_estratificado_e_fixo(familia_treinada):
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    hw.export_fold(fam, out, fold_csv, img_dir, torch.device("cpu"), SIZES, seed=11)
    a = hw.ensure_calib_qpu(out, 4, seed=5)
    calib = hw.load_angles(out, "calib")
    assert len(a["y"]) == 4
    np.testing.assert_array_equal(a["theta"], calib["theta"][a["idx_in_calib"]])
    for s in (2, 3):                                  # 1 por animal e classe
        for c in (0, 1):
            assert ((a["subject"] == s) & (a["y"] == c)).sum() == 1
    np.testing.assert_array_equal(hw.ensure_calib_qpu(out, 4, seed=5)["idx_in_calib"],
                                  a["idx_in_calib"])
    with pytest.raises(ValueError):                   # outro tamanho nao sobrescreve
        hw.ensure_calib_qpu(out, 6, seed=5)


def test_rung2_com_outros_shots_nao_sobrescreve(familia_treinada):
    pytest.importorskip("qiskit_aer")
    nomes, out = _familia_com_rung2(familia_treinada)
    assert (out / "rung2_fake_manila_s256_z_calib_qpu.npz").exists()
    assert not (out / "rung2_fake_manila_z_test_sub.npz").exists()
    # Rodar um conjunto sozinho da os mesmos <Z> que junto com os outros.
    z = np.load(out / "rung2_fake_manila_s256_z_calib_qpu.npz")["z"]
    hw.run_rung2(out, nomes, out.parent / "_backend" / "fake_manila", "fake_manila",
                 shots=256, seed=3, batch=6, threads=1, sets=["calib_qpu"])
    np.testing.assert_array_equal(np.load(out / "rung2_fake_manila_s256_z_calib_qpu.npz")["z"], z)
    resumo = json.loads((out / "rung2_fake_manila_s256_summary.json").read_text())
    assert set(resumo["por_conjunto"]) == {"test_sub", "calib_qpu"}


def test_rung3_local_grava_e_nao_reenvia(familia_treinada):
    pytest.importorskip("qiskit_ibm_runtime")
    nomes, out = _familia_com_rung2(familia_treinada)
    be = hw.get_backend("fake_manila")
    r = hw.run_rung3(out, nomes, be, None, "fake_manila", (0, 1), shots=512)
    assert set(r["execucoes"]) == {"r0", "r1"}
    for nivel in (0, 1):
        chave = f"rung3_fake_manila_s512_r{nivel}"
        e = r["execucoes"][f"r{nivel}"]
        assert e["n_circuitos"] == 4 + 4 and set(e["por_conjunto"]) == {"test_sub", "calib_qpu"}
        for conj in ("test_sub", "calib_qpu"):
            assert (out / f"{chave}_{conj}_z.npz").exists()
            assert (out / f"predictions_{chave}_{conj}.csv").exists()
        assert (out / f"metrics_{chave}_test_sub_reweighted.csv").exists()
        assert not (out / f"metrics_{chave}_calib_qpu_reweighted.csv").exists()
    jobs = json.loads((out / "rung3_fake_manila_jobs.json").read_text())
    assert all(j["concluido"] for j in jobs.values()) and len(jobs) == 2
    assert all(j["max_execution_time"] is None for j in jobs.values())   # so na QPU
    # Com o resultado gravado, nada e enviado: nem o backend e usado.
    mensagens = []
    hw.run_rung3(out, nomes, object(), None, "fake_manila", (0, 1), shots=512,
                 log=mensagens.append)
    assert all("ja tem resultado" in m for m in mensagens) and len(mensagens) == 2
    assert json.loads((out / "rung3_fake_manila_jobs.json").read_text()) == jobs
    assert [p["estado"] for p in hw.rung3_plan(out, "fake_manila", shots=512)] == ["pronto"] * 2
    # Outro numero de shots e outro job.
    assert [p["estado"] for p in hw.rung3_plan(out, "fake_manila", shots=1024)] == ["novo"] * 2


def test_piloto_pega_as_duas_classes(familia_treinada):
    pytest.importorskip("qiskit_ibm_runtime")
    nomes, out = _familia_com_rung2(familia_treinada)
    r = hw.run_rung3(out, nomes, hw.get_backend("fake_manila"), None, "fake_manila", (0,),
                     shots=256, sets=["test_sub"], n_max=2, nome="rung3_piloto")
    pred = pd.read_csv(out / "predictions_rung3_piloto_fake_manila_s256_r0_test_sub.csv")
    assert len(pred) == 2 and set(pred.y_true) == {0, 1}
    assert r["n_por_conjunto"] == {"test_sub": 2}


class _JobGravado:
    def __init__(self, zs):
        self._zs = zs

    def result(self):
        saida = []
        for z in self._zs:
            dados = type("D", (), {"evs": z, "stds": np.zeros_like(z)})()
            saida.append(type("R", (), {"data": dados})())
        return saida

    def usage(self):
        return 2.5

    def metrics(self):
        return {"usage": {"quantum_seconds": 2.5}}


class _ServicoFalso:
    def __init__(self, zs):
        self.zs, self.pedidos = zs, []

    def job(self, job_id):
        self.pedidos.append(job_id)
        return _JobGravado(self.zs)


def test_rung3_retoma_pelo_job_id(familia_treinada):
    """Se o programa caiu depois de enviar, busca o job em vez de pagar de novo."""
    pytest.importorskip("qiskit_ibm_runtime")
    nomes, out = _familia_com_rung2(familia_treinada)
    head = hw.Head.load(out / "head.npz")
    zs = [hw.expvals_pennylane(head, hw.load_angles(out, c)["theta"])
          for c in ("test_sub", "calib_qpu")]
    (out / "rung3_ibm_teste_jobs.json").write_text(json.dumps(
        {"rung3_ibm_teste_s512_r0": {"job_id": "abc123", "resilience_level": 0}}))
    shutil.copy(out / "transpiled_fake_manila.qpy", out / "transpiled_ibm_teste.qpy")
    shutil.copy(out / "transpile_fake_manila.json", out / "transpile_ibm_teste.json")
    svc = _ServicoFalso(zs)
    r = hw.run_rung3(out, nomes, object(), svc, "ibm_teste", (0,))
    assert svc.pedidos == ["abc123"]
    e = r["execucoes"]["r0"]
    assert e["job_id"] == "abc123" and e["qpu_segundos"] == 2.5
    assert e["qpu_segundos_por_shot"] == pytest.approx(2.5 / (8 * 512))
    assert all(c["trocas_vs_rung0"] == 0 for c in e["por_conjunto"].values())


def test_rung3_sem_o_qpy_do_degrau2_falha(familia_treinada):
    pytest.importorskip("qiskit_ibm_runtime")
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    hw.export_fold(fam, out, fold_csv, img_dir, torch.device("cpu"), SIZES, seed=11)
    with pytest.raises(FileNotFoundError):
        hw.run_rung3(out, nomes, object(), None, "ibm_teste", sets=["test_sub"])


def test_cli_rung3_sem_confirmacao_nao_envia(familia_treinada):
    fold_csv, img_dir, nomes, fam, results, out = familia_treinada
    raiz = Path(__file__).resolve().parents[1]
    saida = results.parent / "hw"
    base = [sys.executable, str(raiz / "run_hardware.py")]
    comum = ["--results_dir", str(results), "--out_dir", str(saida)]
    r = subprocess.run(base + ["export", *comum, "--images_dir", str(img_dir), "--device", "cpu"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    r = subprocess.run(base + ["rung3", *comum, "--backend", "ibm_teste", "--resilience", "0"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Nada enviado" in r.stdout and "rung3_ibm_teste_s512_r0" in r.stdout
    assert "_r1" not in r.stdout
    assert not list(saida.rglob("rung3_*"))
    assert list(saida.rglob("angles_calib_qpu.npz"))       # derivado, sem custo
    # Com backend falso pequeno nao precisa de confirmacao: e o ensaio local.
    r = subprocess.run(base + ["rung2", *comum, "--backend", "fake_manila", "--threads", "1",
                               "--shots", "512", "--sets", "test_sub", "calib_qpu"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    r = subprocess.run(base + ["rung3", *comum, "--backend", "fake_manila"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "degrau 3 r0: job" in r.stdout and "degrau 3 r1: job" in r.stdout
    assert "calib_qpu" in r.stdout


def test_rung3_local_recusa_backend_grande(tmp_path):
    """O modo local do Runtime simula o chip inteiro: falha antes de enviar."""
    pytest.importorskip("qiskit_ibm_runtime")
    be = hw.get_backend("fake_torino")
    with pytest.raises(ValueError, match="modo local"):
        hw.run_rung3(tmp_path, ["a", "b"], be, None, "fake_torino")
    assert not list(tmp_path.iterdir())
