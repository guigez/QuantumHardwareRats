"""
H1 FORA DO SIMULADOR IDEAL: EXPORTACAO DOS ANGULOS E DEGRAUS 0 A 3
===================================================================

Desenho completo em docs/desenho_hardware.md. Aqui ficam as pecas que nao
precisam de QPU:

  export     Carrega o H1 vencedor de uma dobra (model.pt do grid), passa as
             imagens pelo backbone, pela compressao e pelo (pi/2)*tanh UMA vez
             e grava os angulos theta de cada quadro. Dali em diante nenhum
             degrau toca imagem nem ResNet: o circuito so ve theta.
  degrau 0   Confere que a exportacao reproduz o predictions_test.csv do
             grid. E o que torna a exportacao valida em outra maquina: os
             pesos sao os mesmos, so o ponto flutuante muda.
  degrau 0b  Reescreve o circuito em Qiskit e confere que os <Z_i> batem com
             os do PennyLane. Toda diferenca nos degraus seguintes passa a ser
             fisica, nao de traducao.
  degrau 1   Shots finitos: as mesmas probabilidades exatas, amostradas com
             256, 1024 e 4096 medidas, 5 vezes. Da o piso de ruido.
  degrau 2   O circuito transpilado uma vez para o backend (congelado em QPY)
             roda no Aer com o modelo de ruido dele (congelado em disco).
  degrau 3   O mesmo QPY na QPU (EstimatorV2 do Runtime), resiliencia 0 e 1,
             um job por dobra e nivel com o test_sub e o calib_qpu (que o 4b
             usa), sem sessao; job_id gravado antes de esperar.

A pasta do treino (`family_dir`, ex.: main_results/binary/fold_00/h1_vqc) so
e lida. Tudo e gravado em `out_dir`, que o run_hardware.py monta espelhando a
estrutura do treino (ex.: main_results_hardware/binary/fold_00/h1_vqc):

  head.npz              pesos do circuito e da saida, e a arquitetura
  angles_<conjunto>.npz theta, rotulo, sujeito, arquivo e as probabilidades
                        calculadas na exportacao (pelo caminho do torch)
  export_info.json      maquina, versoes, commits, sorteio dos subconjuntos
  rung0_check.json      comparacao com o predictions_test.csv do grid
  rung0b_check.json     comparacao PennyLane x Qiskit
  predictions_rung0_*   predicoes do degrau 0 no formato do classico
  rung1_*               degrau 1 (ver run_rung1)
  transpiled_<backend>.qpy, rung2_<backend>_*   degrau 2 (ver run_rung2)
  rung3_<backend>_*, rung3_piloto_<backend>_*   degrau 3 (ver run_rung3)
"""

from __future__ import annotations

import classical_bridge  # noqa: F401  (poe o classico no sys.path)

import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from dataset import ThermalFrameDataset, build_transforms
from metrics import predictions_dataframe, save_all

from hybrid_models import QuantumCore, create_hybrid_model
from hybrid_shap import load_winner
from hybrid_train import DEFAULT_INPUT_SIZE, run_environment

SETS = ("test", "test_sub", "calib", "val_sub")
# De qual split do fold sai cada conjunto. "test" e o teste inteiro.
SET_SPLIT = {"test": "test", "test_sub": "test", "calib": "train", "val_sub": "val"}


# ==========================================================================
# Cabeca (circuito + saida) separada do resto do modelo
# ==========================================================================
@dataclass
class Head:
    """Tudo o que os degraus precisam do modelo: o circuito e a saida n -> k."""
    kind: str                 # "strongly" ou "basic"
    n_qubits: int
    n_layers: int
    weights: np.ndarray       # (L, n, 3) no strongly, (L, n) no basic
    out_weight: np.ndarray    # (k, n)
    out_bias: np.ndarray      # (k,)

    def save(self, path: Path) -> None:
        np.savez(path, kind=self.kind, n_qubits=self.n_qubits, n_layers=self.n_layers,
                 weights=self.weights, out_weight=self.out_weight, out_bias=self.out_bias)

    @classmethod
    def load(cls, path: Path) -> "Head":
        d = np.load(path)
        return cls(str(d["kind"]), int(d["n_qubits"]), int(d["n_layers"]),
                   d["weights"], d["out_weight"], d["out_bias"])

    def probabilities(self, z: np.ndarray) -> np.ndarray:
        """Softmax da saida linear sobre os <Z_i> (N, n)."""
        logits = z @ self.out_weight.T + self.out_bias
        logits = logits - logits.max(1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(1, keepdims=True)


def head_from_model(model) -> Head:
    core = model.core
    if not isinstance(core, QuantumCore):
        raise ValueError("o modelo nao tem nucleo quantico (esperado o H1)")
    if core.kind not in ("strongly", "basic"):
        raise ValueError(f"ansatz '{core.kind}' fora do escopo (so H1: strongly ou basic)")
    if model.output_kind != "softmax":
        raise ValueError("so a saida softmax esta no escopo (o H3 e pulado no binario)")
    w = core.layer.weights.detach().cpu().double().numpy()
    return Head(core.kind, core.n_qubits, core.n_layers, w,
                model.out.weight.detach().cpu().double().numpy(),
                model.out.bias.detach().cpu().double().numpy())


# ==========================================================================
# Exportacao
# ==========================================================================
# Conjuntos sorteados tambem por animal: o calib alimenta o fine-tuning, que
# nao deve se adaptar ao animal de treino com mais quadros.
STRATIFY_BY_SUBJECT = ("calib",)


def _split_quota(available: dict, quota: int, rng) -> dict:
    """Divide `quota` o mais igual possivel entre os grupos, sem passar do que
    cada um tem; a sobra de um grupo pequeno vai para os outros. Quando a
    divisao nao e exata, quem leva a unidade a mais e sorteado."""
    alloc = {g: 0 for g in available}
    resto = quota
    while resto > 0:
        ativos = [g for g in sorted(available) if available[g] > alloc[g]]
        if not ativos:
            break
        ativos = [ativos[i] for i in rng.permutation(len(ativos))]
        parte = max(resto // len(ativos), 1)
        for g in ativos:
            add = min(parte, available[g] - alloc[g], resto)
            alloc[g] += add
            resto -= add
            if resto == 0:
                break
    return alloc


def stratified_indices(labels: np.ndarray, total: int, seed: int,
                       groups: np.ndarray | None = None) -> np.ndarray:
    """`total` indices divididos igualmente entre as classes, sem reposicao.

    Classe com menos quadros que a cota entra inteira. Com `groups` (o animal
    de cada quadro), a cota de cada classe e dividida igualmente entre os
    animais, e a sobra de um animal com poucos quadros vai para os outros.
    Os nomes de arquivo nao trazem ordem temporal, entao o sorteio dentro de
    cada estrato e uniforme.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    cota = total // len(classes)
    escolhidos = []
    for c in classes:
        idx = np.flatnonzero(labels == c)
        if groups is None:
            escolhidos.append(rng.choice(idx, size=min(cota, len(idx)), replace=False))
            continue
        por_grupo = {int(g): idx[groups[idx] == g] for g in np.unique(groups[idx])}
        alloc = _split_quota({g: len(v) for g, v in por_grupo.items()}, cota, rng)
        for g in sorted(por_grupo):
            if alloc[g]:
                escolhidos.append(rng.choice(por_grupo[g], size=alloc[g], replace=False))
    return np.sort(np.concatenate(escolhidos))


@torch.no_grad()
def angles_and_probs(model, loader, device):
    """theta (N, n) e probabilidades pelo caminho do torch, o mesmo do grid."""
    model.eval()
    T, P, Y, S, F = [], [], [], [], []
    for x, y, s, f in loader:
        z = model.encoder.features(x.to(device))
        theta = model.bottleneck(z)
        P.append(model.probabilities(model.out(model.core(theta))).double().cpu().numpy())
        T.append(theta.double().cpu().numpy())
        Y.append(y.numpy()); S.append(s.numpy()); F.extend(list(f))
    return (np.concatenate(T), np.concatenate(P), np.concatenate(Y),
            np.concatenate(S), np.array(F))


def export_fold(family_dir, out_dir, fold_csv, images_dir, device, sizes: dict, seed: int,
                batch_size: int = 32, num_workers: int = 0) -> Path:
    """Le o vencedor em `family_dir`; grava head.npz, angles_<conjunto>.npz e
    export_info.json em `out_dir`."""
    family_dir = Path(family_dir)
    out = Path(out_dir)
    if out.resolve() == family_dir.resolve():
        raise ValueError("out_dir nao pode ser a pasta do treino")
    out.mkdir(parents=True, exist_ok=True)

    net_dir, config = load_winner(family_dir)
    estado = torch.load(net_dir / "model.pt", map_location=device)
    n_classes = int(estado["model_state_dict"]["out.weight"].shape[0])
    model = create_hybrid_model({**config, "pretrained": False}, n_classes).to(device)
    model.load_state_dict(estado["model_state_dict"])
    model.eval()
    head = head_from_model(model)
    head.save(out / "head.npz")

    size = tuple(config.get("input_size", DEFAULT_INPUT_SIZE))
    _, tf_eval = build_transforms(size, imagenet_norm=True, augment=False, hflip=False)

    sorteio = {}
    for nome in SETS:
        ds = ThermalFrameDataset(fold_csv, images_dir, SET_SPLIT[nome], tf_eval)
        if nome == "test":
            idx = np.arange(len(ds))
        else:
            # Uma semente por conjunto: mudar um tamanho nao muda os outros sorteios.
            grupos = ds.subjects if nome in STRATIFY_BY_SUBJECT else None
            idx = stratified_indices(ds.labels, int(sizes[nome]), seed + SETS.index(nome),
                                     groups=grupos)
        loader = DataLoader(Subset(ds, idx.tolist()), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
        theta, probs, y, s, f = angles_and_probs(model, loader, device)
        np.savez(out / f"angles_{nome}.npz", theta=theta, probs_export=probs,
                 y=y, subject=s, filename=f)
        sorteio[nome] = {"split": SET_SPLIT[nome], "n": int(len(idx)),
                         "estratos": ("animal x classe" if nome in STRATIFY_BY_SUBJECT
                                      else "classe"),
                         "por_classe": {int(c): int((y == c).sum()) for c in np.unique(y)},
                         "por_animal_classe": {
                             f"{int(a)}_{int(c)}": int(((s == a) & (y == c)).sum())
                             for a in np.unique(s) for c in np.unique(y)}}
        print(f"    {nome:<9} {len(idx):>5} quadros  {sorteio[nome]['por_classe']}"
              f"  animais {sorted(int(a) for a in np.unique(s))}")

    info = {"family_dir": str(family_dir), "net_dir": str(net_dir),
            "fold_csv": str(fold_csv), "images_dir": str(images_dir),
            "device": str(device), "machine": platform.node(), "platform": platform.platform(),
            "cuda_device": (torch.cuda.get_device_name(device)
                            if torch.device(device).type == "cuda" else None),
            "subset_seed": seed, "subset_sizes": sizes, "sets": sorteio,
            "head": {"kind": head.kind, "n_qubits": head.n_qubits, "n_layers": head.n_layers},
            "_env": run_environment()}
    (out / "export_info.json").write_text(json.dumps(info, indent=2, default=str))
    return out


# Conjuntos que os degraus aceitam. calib_qpu e derivado do calib (ensure_calib_qpu);
# a posicao aqui fixa a semente de cada conjunto nos degraus 1 e 2.
SETS_ALL = ("test", "test_sub", "calib", "val_sub", "calib_qpu")


def ensure_calib_qpu(out_dir, n: int = 256, seed: int = 2036) -> dict:
    """angles_calib_qpu.npz: `n` quadros do calib, estratificado por animal e classe.

    Derivado dos angulos ja exportados (nao toca imagem nem ResNet), entao nao
    muda nenhum degrau anterior. Gravado uma vez; depois so e lido. E o calib
    que vai a QPU, no mesmo job do test_sub, para o 4b.
    """
    out = Path(out_dir)
    p = out / "angles_calib_qpu.npz"
    if p.exists():
        a = load_angles(out, "calib_qpu")
        if int(a["n_pedido"]) != n or int(a["seed"]) != seed:
            raise ValueError(f"{p} foi sorteado com n={int(a['n_pedido'])}, semente "
                             f"{int(a['seed'])}; a configuracao pede n={n}, semente {seed}")
        return a
    c = load_angles(out, "calib")
    idx = stratified_indices(c["y"], n, seed, groups=c["subject"])
    np.savez(p, **{k: v[idx] for k, v in c.items()}, idx_in_calib=idx,
             n_pedido=n, seed=seed)
    return load_angles(out, "calib_qpu")


def load_angles(out_dir, nome: str) -> dict:
    d = np.load(Path(out_dir) / f"angles_{nome}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


# ==========================================================================
# Degrau 0
# ==========================================================================
def _f1_macro(y_true, y_pred, k: int) -> float:
    f1 = []
    for c in range(k):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1))


def check_rung0(family_dir, out_dir, margin_tol: float = 0.1, f1_tol: float = 0.005,
                prob_tol: float = 0.1) -> dict:
    """Exportacao x predictions_test.csv do grid, quadro a quadro.

    O grid foi avaliado na GPU (convolucoes em TF32) e a exportacao pode rodar
    na CPU (float32), entao a igualdade exata nao e esperada. Passa se:
      - todo quadro do grid foi pareado com a exportacao;
      - todo quadro que mudou de classe estava perto da fronteira no grid
        (diferenca entre as duas maiores probabilidades < margin_tol);
      - o F1 macro da exportacao fica a ate f1_tol do F1 do grid;
      - a maior diferenca de probabilidade fica abaixo de prob_tol (pega erro
        grosseiro que nao chega a trocar classe).
    """
    family_dir, out_dir = Path(family_dir), Path(out_dir)
    a = load_angles(out_dir, "test")
    grid = pd.read_csv(family_dir / "predictions_test.csv")
    k = a["probs_export"].shape[1]
    exp = pd.DataFrame({"filename": a["filename"], "y_pred_export": a["probs_export"].argmax(1),
                        **{f"pe_{j}": a["probs_export"][:, j] for j in range(k)}})
    m = grid.merge(exp, on="filename", how="outer", indicator=True)
    faltando = int((m._merge != "both").sum())
    m = m[m._merge == "both"]
    dif = np.abs(m[[f"prob_{j}" for j in range(k)]].to_numpy()
                 - m[[f"pe_{j}" for j in range(k)]].to_numpy()).max(1)
    discord = m[m.y_pred != m.y_pred_export]
    p_grid = np.sort(discord[[f"prob_{j}" for j in range(k)]].to_numpy(), 1)
    margens = (p_grid[:, -1] - p_grid[:, -2]) if len(discord) else np.zeros(0)
    y = m.y_true.to_numpy().astype(int)
    f1_grid = _f1_macro(y, m.y_pred.to_numpy().astype(int), k)
    f1_export = _f1_macro(y, m.y_pred_export.to_numpy().astype(int), k)
    res = {
        "n_grid": int(len(grid)), "n_export": int(len(exp)), "nao_pareados": faltando,
        "classes_discordantes": int(len(discord)),
        "max_margem_discordante": float(margens.max()) if len(margens) else 0.0,
        "max_abs_prob_diff": float(dif.max()) if len(dif) else float("nan"),
        "f1_macro_grid": f1_grid, "f1_macro_export": f1_export,
        "delta_f1_macro": f1_export - f1_grid,
        "margin_tol": margin_tol, "f1_tol": f1_tol, "prob_tol": prob_tol,
        "discordancias": [{"filename": r.filename, "y_pred_grid": int(r.y_pred),
                           "y_pred_export": int(r.y_pred_export),
                           "margem_grid": float(g)}
                          for r, g in zip(discord.itertuples(), margens)][:50],
    }
    res["ok"] = bool(faltando == 0 and len(m) > 0
                     and res["max_margem_discordante"] < margin_tol
                     and abs(res["delta_f1_macro"]) <= f1_tol
                     and res["max_abs_prob_diff"] < prob_tol)
    (out_dir / "rung0_check.json").write_text(json.dumps(res, indent=2))
    return res


# ==========================================================================
# <Z_i> no PennyLane (degrau 0) e no Qiskit (degrau 0b)
# ==========================================================================
def expvals_pennylane(head: Head, theta: np.ndarray) -> np.ndarray:
    """<Z_i> exatos em default.qubit, com o mesmo QuantumCore do treino, em float64."""
    core = QuantumCore(head.n_qubits, head.n_layers, head.kind)
    # O QuantumCore ignora .to()/.double() de proposito (roda sempre na CPU);
    # a conversao vai direto na TorchLayer.
    layer = core.layer.double()
    with torch.no_grad():
        layer.weights.copy_(torch.as_tensor(head.weights, dtype=torch.float64))
        z = layer(torch.as_tensor(theta, dtype=torch.float64))
    return z.double().numpy()


def qiskit_circuit(head: Head):
    """O mesmo circuito do QuantumCore em Qiskit, com theta e os pesos como parametros.

    AngleEmbedding(RY): RY(theta_i) no qubit i.
    StronglyEntanglingLayers: em cada camada l, Rot(phi, th, om) = RZ(om) RY(th) RZ(phi)
      em cada qubit, depois CNOT(i, (i + r) mod n) com r = (l mod (n-1)) + 1.
    BasicEntanglerLayers(RY): RY(w) em cada qubit e anel de CNOTs (um so com n = 2).
    Medida: <Z_i> em cada qubit, observaveis separados.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.quantum_info import SparsePauliOp

    n, L = head.n_qubits, head.n_layers
    x = ParameterVector("x", n)
    w = ParameterVector("w", int(np.prod(head.weights.shape)))
    W = np.array(list(w), dtype=object).reshape(head.weights.shape)
    qc = QuantumCircuit(n)
    for i in range(n):
        qc.ry(x[i], i)
    for l in range(L):
        if head.kind == "strongly":
            for i in range(n):
                phi, th, om = W[l, i]
                qc.rz(phi, i); qc.ry(th, i); qc.rz(om, i)
            if n > 1:
                r = (l % (n - 1)) + 1
                for i in range(n):
                    qc.cx(i, (i + r) % n)
        elif head.kind == "basic":
            for i in range(n):
                qc.ry(W[l, i], i)
            if n == 2:
                qc.cx(0, 1)
            elif n > 2:
                for i in range(n):
                    qc.cx(i, (i + 1) % n)
        else:
            raise ValueError(f"ansatz '{head.kind}' sem traducao")
    obs = [SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], num_qubits=n) for i in range(n)]
    return qc, x, w, obs


def parameter_values(qc, x, w, head: Head, theta: np.ndarray) -> np.ndarray:
    """Matriz (N, P) na ordem de qc.parameters, que o Qiskit ordena por nome.

    `qc` pode ser o circuito transpilado ou um lido de QPY: a correspondencia
    e pelo nome do parametro (x[i], w[j]), nao pelo objeto.
    """
    coluna = {p.name: ("x", i) for i, p in enumerate(x)}
    coluna.update({p.name: ("w", i) for i, p in enumerate(w)})
    pesos = head.weights.reshape(-1)
    cols = []
    for p in qc.parameters:
        fonte, i = coluna[p.name]
        cols.append(theta[:, i] if fonte == "x" else np.full(len(theta), pesos[i]))
    return np.stack(cols, axis=1)


def expvals_estimator(head: Head, theta: np.ndarray, estimator=None, circuit=None,
                      precision: float | None = None) -> np.ndarray:
    """<Z_i> por um Estimator V2 do Qiskit: (N, n).

    Sem `estimator`, usa o StatevectorEstimator (exato, degrau 0b). O mesmo
    caminho vale depois para o Aer com ruido e para a QPU: so troca o
    estimador e, se for o caso, o circuito ja transpilado (`circuit`).
    """
    from qiskit.primitives import StatevectorEstimator

    qc, x, w, obs = qiskit_circuit(head)
    alvo = qc if circuit is None else circuit
    if circuit is not None and circuit.layout is not None:
        obs = [o.apply_layout(circuit.layout) for o in obs]
    vals = parameter_values(alvo, x, w, head, theta)
    est = estimator or StatevectorEstimator()
    # Parametros (N, 1, P) contra observaveis (n,): o resultado sai (N, n).
    # Lista, nao np.array: o numpy tentaria iterar o SparsePauliOp.
    pub = (alvo, list(obs), vals[:, None, :])
    job = est.run([pub]) if precision is None else est.run([pub], precision=precision)
    return np.asarray(job.result()[0].data.evs, dtype=float)


def run_rung0(out_dir, class_names: list[str]) -> dict:
    """Degrau 0 a partir dos angulos: <Z> exatos e predicoes no teste e no test_sub.

    Difere da exportacao so por rodar em float64 sobre theta gravado; o
    `max_abs_prob_diff_vs_export` mede essa diferenca.
    """
    out = Path(out_dir)
    head = Head.load(out / "head.npz")
    teste = load_angles(out, "test")
    res = {}
    for conjunto in ("test", "test_sub"):
        a = teste if conjunto == "test" else load_angles(out, conjunto)
        z = expvals_pennylane(head, a["theta"])
        p = head.probabilities(z)
        ref = (teste["y"], teste["subject"]) if conjunto == "test_sub" else None
        m = save_predictions(out, f"rung0_{conjunto}", a, z, p, class_names, reference=ref)
        res[conjunto] = {"f1_macro": m.get("f1_macro"),
                         "max_abs_prob_diff_vs_export":
                             float(np.abs(p - a["probs_export"]).max())}
        if ref is not None:
            res[conjunto]["f1_macro_reponderado"] = m["reponderado"]["f1_macro"]
    return res


def check_rung0b(out_dir, conjunto: str = "test_sub", tol: float = 1e-6) -> dict:
    """PennyLane x Qiskit (vetor de estado exato) nos mesmos theta."""
    out = Path(out_dir)
    head = Head.load(out / "head.npz")
    a = load_angles(out, conjunto)
    z_pl = expvals_pennylane(head, a["theta"])
    z_qk = expvals_estimator(head, a["theta"])
    p_pl, p_qk = head.probabilities(z_pl), head.probabilities(z_qk)
    res = {"conjunto": conjunto, "n": int(len(z_pl)), "tol": tol,
           "max_abs_z_diff": float(np.abs(z_pl - z_qk).max()),
           "max_abs_prob_diff": float(np.abs(p_pl - p_qk).max()),
           "classes_discordantes": int((p_pl.argmax(1) != p_qk.argmax(1)).sum())}
    res["ok"] = bool(res["max_abs_z_diff"] < tol and res["classes_discordantes"] == 0)
    (out / "rung0b_check.json").write_text(json.dumps(res, indent=2))
    return res


def reweighting(y: np.ndarray, subject: np.ndarray, y_ref: np.ndarray,
                subject_ref: np.ndarray) -> np.ndarray:
    """Peso de cada quadro do subconjunto: P_ref(classe | animal) / P_sub(classe | animal).

    O test_sub e sorteado balanceado (metade de cada classe); o animal de
    teste nao e. Com esses pesos, as metricas do subconjunto estimam as do
    teste inteiro, sem rodar circuito nenhum a mais.
    """
    w = np.zeros(len(y), dtype=float)
    for a in np.unique(subject):
        no_sub, no_ref = subject == a, subject_ref == a
        if not no_ref.any():
            raise ValueError(f"animal {a} ausente na referencia")
        for c in np.unique(y[no_sub]):
            sel = no_sub & (y == c)
            p_ref = float((y_ref[no_ref] == c).mean())
            p_sub = float(sel.sum() / no_sub.sum())
            w[sel] = p_ref / p_sub
    return w


def reweighted_metrics(y: np.ndarray, y_pred: np.ndarray, w: np.ndarray,
                       n_classes: int) -> dict:
    """Acuracia, precisao, revocacao e F1 macro com peso por quadro.

    A revocacao de cada classe (e a acuracia balanceada) nao muda com a
    reponderacao; a precisao e o F1 mudam, porque dependem da prevalencia.
    """
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    rotulos = list(range(n_classes))
    p, r, f, _ = precision_recall_fscore_support(y, y_pred, labels=rotulos, sample_weight=w,
                                                 average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, y_pred, sample_weight=w)),
            "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f)}


def save_predictions(out_dir: Path, prefix: str, a: dict, z: np.ndarray,
                     probs: np.ndarray, class_names: list[str],
                     reference: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """Predicoes e metricas no formato do classico, com os <Z_i> em colunas z_i.

    Com `reference` = (rotulos, animais) do teste inteiro, grava tambem
    metrics_<prefix>_reweighted.csv: as metricas reponderadas para a
    proporcao real das classes, e a coluna `peso` nas predicoes.
    """
    y_pred = probs.argmax(1)
    df = predictions_dataframe(a["filename"], a["subject"], a["y"], y_pred, probs)
    for i in range(z.shape[1]):
        df[f"z_{i}"] = z[:, i]
    if reference is None:
        return save_all(df, class_names, out_dir, prefix=prefix)
    w = reweighting(a["y"], a["subject"], *reference)
    df["peso"] = w
    m = save_all(df, class_names, out_dir, prefix=prefix)
    rep = reweighted_metrics(a["y"], y_pred, w, len(class_names))
    pd.DataFrame([rep]).to_csv(Path(out_dir) / f"metrics_{prefix}_reweighted.csv", index=False)
    return {**m, "reponderado": rep}


# ==========================================================================
# Degrau 1: shots finitos (amostragem de um hardware perfeito)
# ==========================================================================
def _seed(*partes) -> int:
    """Semente derivada, reprodutivel, de (semente base, conjunto, shots, repeticao, ...)."""
    return int(np.random.SeedSequence([int(p) for p in partes]).generate_state(1)[0])


def probs_pennylane(head: Head, theta: np.ndarray) -> np.ndarray:
    """Probabilidades exatas das 2^n bases em default.qubit: (N, 2^n).

    Mesmo circuito do QuantumCore, mas medindo a distribuicao inteira em vez
    dos <Z_i>. O fio 0 e o bit mais significativo do indice da base.
    """
    import pennylane as qml

    n = head.n_qubits
    fios = list(range(n))
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuito(x):
        qml.AngleEmbedding(x, wires=fios, rotation="Y")
        if head.kind == "strongly":
            qml.StronglyEntanglingLayers(head.weights, wires=fios)
        elif head.kind == "basic":
            qml.BasicEntanglerLayers(head.weights, wires=fios, rotation=qml.RY)
        else:
            raise ValueError(f"ansatz '{head.kind}' sem suporte")
        return qml.probs(wires=fios)

    theta = np.asarray(theta, dtype=float)
    p = np.asarray(circuito(theta), dtype=float).reshape(len(theta), 2 ** n)
    p = np.clip(p, 0.0, None)
    return p / p.sum(1, keepdims=True)


def z_signs(n: int) -> np.ndarray:
    """(2^n, n): autovalor de Z_i em cada base (+1 se o bit i e 0), fio 0 = bit mais alto."""
    b = np.arange(2 ** n)[:, None]
    bits = (b >> (n - 1 - np.arange(n))[None, :]) & 1
    return 1.0 - 2.0 * bits


def sample_expvals(p: np.ndarray, shots: int, rng) -> np.ndarray:
    """<Z_i> estimados com `shots` medidas na base computacional, como numa QPU sem ruido.

    Os n qubits saem da mesma medida (as estimativas sao correlacionadas,
    como no hardware), e nao de amostragens independentes por qubit.
    """
    n = int(np.log2(p.shape[1]))
    contagens = rng.multinomial(shots, p)
    return contagens @ z_signs(n) / shots


def _linha_metricas(a: dict, pred: np.ndarray, pred0: np.ndarray, z: np.ndarray,
                    z0: np.ndarray, k: int, w_rep: np.ndarray | None) -> dict:
    m = reweighted_metrics(a["y"], pred, np.ones(len(pred)), k)
    linha = {**m, "trocas_vs_rung0": int((pred != pred0).sum()),
             "mean_abs_dz": float(np.abs(z - z0).mean())}
    if w_rep is not None:
        linha["f1_macro_reponderado"] = reweighted_metrics(a["y"], pred, w_rep, k)["f1_macro"]
    return linha


def run_rung1(out_dir, class_names: list[str], shots_list=(256, 1024, 4096), reps: int = 5,
              seed: int = 3030, sets=("test", "test_sub"), floor_shots: int = 1024) -> dict:
    """Degrau 1: os mesmos theta, com <Z_i> estimados por `shots` medidas.

    As probabilidades exatas saem uma vez por conjunto; cada repeticao so
    sorteia as contagens (multinomial), que e o que o default.qubit com shots
    faz. Grava:
      rung1_z_<conjunto>.npz  <Z> de todas as execucoes: (shots, rep, N, n)
      rung1_runs.csv          metricas de cada execucao
      rung1_summary.json      media e desvio por conjunto e shots, e o piso de
                              ruido (desvio do F1 no test_sub com floor_shots)
    """
    out = Path(out_dir)
    head = Head.load(out / "head.npz")
    k = len(class_names)
    teste = load_angles(out, "test")
    sinais = z_signs(head.n_qubits)
    linhas, rung0 = [], {}
    for si, conj in enumerate(sets):
        a = teste if conj == "test" else load_angles(out, conj)
        p = probs_pennylane(head, a["theta"])
        z0 = p @ sinais
        pred0 = head.probabilities(z0).argmax(1)
        w_rep = (reweighting(a["y"], a["subject"], teste["y"], teste["subject"])
                 if conj == "test_sub" else None)
        rung0[conj] = _linha_metricas(a, pred0, pred0, z0, z0, k, w_rep)
        Z = np.zeros((len(shots_list), reps, len(p), head.n_qubits), dtype=np.float32)
        for ki, shots in enumerate(shots_list):
            for r in range(reps):
                rng = np.random.default_rng(_seed(seed, si, shots, r))
                z = sample_expvals(p, int(shots), rng)
                Z[ki, r] = z
                pred = head.probabilities(z).argmax(1)
                linhas.append({"conjunto": conj, "shots": int(shots), "rep": r,
                               **_linha_metricas(a, pred, pred0, z, z0, k, w_rep)})
        np.savez_compressed(out / f"rung1_z_{conj}.npz", z=Z, shots=np.asarray(shots_list),
                            reps=reps, seed=seed, filename=a["filename"])
    df = pd.DataFrame(linhas)
    df.to_csv(out / "rung1_runs.csv", index=False)

    resumo = {"shots": [int(s) for s in shots_list], "reps": reps, "seed": seed,
              "rung0": rung0, "por_conjunto": {}}
    for (conj, shots), g in df.groupby(["conjunto", "shots"]):
        d = {"f1_mean": float(g.f1_macro.mean()), "f1_std": float(g.f1_macro.std(ddof=1)),
             "f1_min": float(g.f1_macro.min()), "f1_max": float(g.f1_macro.max()),
             "trocas_vs_rung0_mean": float(g.trocas_vs_rung0.mean()),
             "mean_abs_dz": float(g.mean_abs_dz.mean())}
        if "f1_macro_reponderado" in g and g.f1_macro_reponderado.notna().all():
            d["f1_reponderado_mean"] = float(g.f1_macro_reponderado.mean())
        resumo["por_conjunto"].setdefault(conj, {})[str(int(shots))] = d
    piso = resumo["por_conjunto"].get("test_sub", {}).get(str(floor_shots))
    resumo["piso_ruido"] = None if piso is None else {
        "conjunto": "test_sub", "shots": floor_shots, "f1_std": piso["f1_std"],
        "f1_amplitude": piso["f1_max"] - piso["f1_min"]}
    (out / "rung1_summary.json").write_text(json.dumps(resumo, indent=2))
    return resumo


# ==========================================================================
# Degrau 2: Aer com o modelo de ruido do backend
# ==========================================================================
def get_backend(name: str):
    """Backend pelo nome. `fake_<nome>` vem do fake_provider (sem conta, sem rede);
    os outros, da conta salva do Runtime (so le propriedades, nao gasta QPU)."""
    if name.startswith("fake_"):
        from qiskit_ibm_runtime import fake_provider
        base = "Fake" + "".join(p.capitalize() for p in name[len("fake_"):].split("_"))
        for cls in (base + "V2", base):
            if hasattr(fake_provider, cls):
                return getattr(fake_provider, cls)()
        raise ValueError(f"backend falso '{name}' nao existe no qiskit_ibm_runtime.fake_provider")
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService().backend(name)


def backend_snapshot(backend_dir, name: str):
    """Modelo de ruido e target do backend, congelados em disco na primeira vez.

    A calibracao da IBM muda todo dia. Com o retrato em disco, todas as
    dobras (e qualquer repeticao do degrau 2) usam o mesmo ruido, e o degrau
    roda depois sem conta nem rede. Para pegar uma calibracao nova, apague a
    pasta. Os .pkl so devem ser lidos por este codigo, que os gravou.
    """
    import pickle
    from datetime import datetime

    d = Path(backend_dir)
    if (d / "noise_model.pkl").exists():
        with open(d / "noise_model.pkl", "rb") as f:
            nm = pickle.load(f)
        with open(d / "target.pkl", "rb") as f:
            target = pickle.load(f)
        return nm, target, json.loads((d / "backend_info.json").read_text())

    import qiskit
    import qiskit_aer
    from qiskit_aer.noise import NoiseModel

    be = get_backend(name)
    nm = NoiseModel.from_backend(be)
    info = {"backend": be.name, "pedido": name, "num_qubits": int(be.num_qubits),
            "capturado_em": datetime.now().isoformat(timespec="seconds"),
            "calibracao": None,
            "versoes": {"qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__}}
    try:
        import qiskit_ibm_runtime
        info["versoes"]["qiskit_ibm_runtime"] = qiskit_ibm_runtime.__version__
    except ImportError:
        pass
    d.mkdir(parents=True, exist_ok=True)
    try:
        props = be.properties()
        if props is not None:
            info["calibracao"] = str(props.last_update_date)
            (d / "backend_properties.json").write_text(
                json.dumps(props.to_dict(), indent=1, default=str))
    except Exception as e:  # noqa: BLE001  (backend sem properties)
        info["calibracao_erro"] = repr(e)
    with open(d / "noise_model.pkl", "wb") as f:
        pickle.dump(nm, f)
    with open(d / "target.pkl", "wb") as f:
        pickle.dump(be.target, f)
    (d / "backend_info.json").write_text(json.dumps(info, indent=2))
    return nm, be.target, info


def transpiled_circuit(out_dir, head: Head, target, tag: str,
                       optimization_level: int = 3, seed_transpiler: int = 2026):
    """Circuito transpilado UMA vez para o backend e congelado em QPY.

    Os degraus 2, 3 e 4 usam este mesmo arquivo: mesmo layout fisico, mesmas
    portas. Nunca e sobrescrito; para refazer, apague-o a mao (e refaca os
    degraus que o usaram).
    """
    from qiskit import qpy, transpile

    out = Path(out_dir)
    caminho = out / f"transpiled_{tag}.qpy"
    info_path = out / f"transpile_{tag}.json"
    arq = {"kind": head.kind, "n_qubits": head.n_qubits, "n_layers": head.n_layers}
    if caminho.exists():
        with open(caminho, "rb") as f:
            t = qpy.load(f)[0]
        info = json.loads(info_path.read_text())
        if info.get("arquitetura") != arq:
            raise ValueError(f"{caminho} foi transpilado para outra arquitetura: {info.get('arquitetura')}")
        return t, info
    qc, _, _, _ = qiskit_circuit(head)
    t = transpile(qc, target=target, optimization_level=optimization_level,
                  seed_transpiler=seed_transpiler)
    dois = lambda ins: ins.operation.num_qubits == 2  # noqa: E731
    info = {"tag": tag, "arquitetura": arq, "optimization_level": optimization_level,
            "seed_transpiler": seed_transpiler,
            "layout_fisico": [int(q) for q in t.layout.final_index_layout()],
            "profundidade": int(t.depth()), "profundidade_2q": int(t.depth(dois)),
            "portas_2q": int(sum(1 for ins in t.data if dois(ins))),
            "portas": {k: int(v) for k, v in t.count_ops().items()}}
    with open(caminho, "wb") as f:
        qpy.dump(t, f)
    info_path.write_text(json.dumps(info, indent=2))
    return t, info


def with_measurements(t):
    """Copia do circuito transpilado medindo o qubit fisico de cada qubit logico i no bit i."""
    from qiskit import ClassicalRegister

    fisicos = t.layout.final_index_layout()
    m = t.copy()
    cr = ClassicalRegister(len(fisicos), "z")
    m.add_register(cr)
    for i, q in enumerate(fisicos):
        m.measure(q, cr[i])
    return m


def expvals_sampler(head: Head, theta: np.ndarray, circuit_meas, noise_model, shots: int,
                    seed: int, batch: int = 256, threads: int = 4) -> np.ndarray:
    """<Z_i> estimados por contagens no Aer (com o modelo de ruido, se houver): (N, n).

    E o mesmo que a QPU faz com resilience_level 0: mede na base Z e tira a
    media dos +-1. Cada lote tem a sua semente (derivada de `seed`), entao o
    resultado so depende de `seed` e de `batch`.
    """
    from qiskit_aer.primitives import SamplerV2

    _, x, w, _ = qiskit_circuit(head)
    vals = parameter_values(circuit_meas, x, w, head, theta)
    opcoes = {"max_parallel_threads": int(threads)}
    if noise_model is not None:
        opcoes["noise_model"] = noise_model
    z = np.zeros((len(theta), head.n_qubits))
    for b, ini in enumerate(range(0, len(theta), batch)):
        fim = min(ini + batch, len(theta))
        sampler = SamplerV2(seed=_seed(seed, b), options={"backend_options": opcoes})
        dados = sampler.run([(circuit_meas, vals[ini:fim], shots)]).result()[0].data.z
        bits = dados.to_bool_array(order="little")          # (lote, shots, n): bit i = qubit i
        z[ini:fim] = 1.0 - 2.0 * bits.mean(1)
    return z


def run_rung2(out_dir, class_names: list[str], backend_dir, backend_name: str,
              shots: int = 1024, reps: int = 1, seed: int = 4040,
              optimization_level: int = 3, seed_transpiler: int = 2026,
              sets=("test", "test_sub"), batch: int = 256, threads: int = 4,
              log=print) -> dict:
    """Degrau 2: o circuito transpilado para o backend, no Aer com o ruido dele.

    Grava, com <tag> = nome do backend e <ftag> = <tag> com 1024 shots ou
    <tag>_s<shots> com outro numero (para nao sobrescrever a execucao de 1024):
      transpiled_<tag>.qpy, transpile_<tag>.json  circuito congelado (degraus 2 a 4)
      rung2_<ftag>_z_<conjunto>.npz               <Z> de cada repeticao: (rep, N, n)
      predictions_rung2_<ftag>_<conjunto>.csv     repeticao 0, formato do classico
      rung2_<ftag>_summary.json                   metricas, encolhimento dos <Z>,
                                                  backend e transpilacao (acumula
                                                  conjuntos de execucoes anteriores)
    """
    out = Path(out_dir)
    head = Head.load(out / "head.npz")
    k = len(class_names)
    nm, target, binfo = backend_snapshot(backend_dir, backend_name)
    tag = binfo["backend"]
    t, tinfo = transpiled_circuit(out, head, target, tag, optimization_level, seed_transpiler)
    m = with_measurements(t)
    ftag = tag if int(shots) == 1024 else f"{tag}_s{int(shots)}"
    teste = load_angles(out, "test")
    resumo_path = out / f"rung2_{ftag}_summary.json"
    anterior = json.loads(resumo_path.read_text()) if resumo_path.exists() else {}
    resumo = {"backend": binfo, "transpilacao": tinfo, "shots": shots, "reps": reps,
              "seed": seed, "batch": batch,
              "por_conjunto": anterior.get("por_conjunto", {})}
    for conj in sets:
        # Semente pela posicao em SETS_ALL, nao na lista pedida: rodar so um
        # conjunto da os mesmos <Z> que roda-lo junto com os outros.
        si = SETS_ALL.index(conj)
        a = teste if conj == "test" else load_angles(out, conj)
        z0 = expvals_pennylane(head, a["theta"])
        pred0 = head.probabilities(z0).argmax(1)
        ref = (teste["y"], teste["subject"]) if conj == "test_sub" else None
        w_rep = reweighting(a["y"], a["subject"], *ref) if ref else None
        Z = np.zeros((reps, len(z0), head.n_qubits), dtype=np.float32)
        execs = []
        for r in range(reps):
            log(f"    degrau 2 {conj}: repeticao {r + 1}/{reps}, {len(z0)} circuitos")
            z = expvals_sampler(head, a["theta"], m, nm, shots, _seed(seed, si, r),
                                batch=batch, threads=threads)
            Z[r] = z
            p = head.probabilities(z)
            if r == 0:
                save_predictions(out, f"rung2_{ftag}_{conj}", a, z, p, class_names, reference=ref)
            linha = _linha_metricas(a, p.argmax(1), pred0, z, z0, k, w_rep)
            # Encolhimento: inclinacao de z contra o z exato (1 = sem perda de contraste).
            linha["encolhimento"] = float((z * z0).sum() / (z0 * z0).sum())
            execs.append(linha)
        np.savez_compressed(out / f"rung2_{ftag}_z_{conj}.npz", z=Z, shots=shots, seed=seed,
                            filename=a["filename"])
        resumo["por_conjunto"][conj] = {
            "rung0": _linha_metricas(a, pred0, pred0, z0, z0, k, w_rep), "execucoes": execs}
    resumo_path.write_text(json.dumps(resumo, indent=2))
    return resumo


# ==========================================================================
# Degrau 3: QPU real (EstimatorV2 do Runtime), em jobs avulsos
# ==========================================================================
# Acima disso o modo local do Runtime (que simula o chip inteiro) nao cabe na memoria.
LOCAL_MAX_QUBITS = 27


def runtime_backend(name: str):
    """(backend, service). `fake_<nome>` roda no modo local do Runtime (Aer, sem
    custo, service None); os outros usam a conta salva e gastam tempo de QPU."""
    if name.startswith("fake_"):
        return get_backend(name), None
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    return service.backend(name), service


def _jobs_path(out: Path, tag: str) -> Path:
    return out / f"rung3_{tag}_jobs.json"


def _load_jobs(out: Path, tag: str) -> dict:
    p = _jobs_path(out, tag)
    return json.loads(p.read_text()) if p.exists() else {}


def _save_jobs(out: Path, tag: str, jobs: dict) -> None:
    p = _jobs_path(out, tag)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs, indent=2))
    tmp.replace(p)


def job_key(nome: str, tag: str, shots: int, r: int) -> str:
    return f"{nome}_{tag}_s{int(shots)}_r{int(r)}"


def _rung3_sets(out: Path, sets, n_max: int | None) -> dict:
    """Angulos de cada conjunto do job. No piloto (`n_max`), um sorteio fixo do
    test_sub com as duas classes (o test_sub e gravado agrupado por classe)."""
    dados = {}
    for conj in sets:
        a = load_angles(out, conj)
        if n_max is not None and n_max < len(a["y"]):
            idx = stratified_indices(a["y"], n_max, seed=0)
            a = {k: (v[idx] if v.ndim and len(v) == len(a["y"]) else v) for k, v in a.items()}
        dados[conj] = a
    return dados


def rung3_plan(out_dir, tag: str, resilience_levels=(0, 1), sets=("test_sub", "calib_qpu"),
               shots: int = 512, n_max: int | None = None, nome: str = "rung3") -> list[dict]:
    """O que o degrau 3 faria nesta dobra: um job por nivel de resiliencia, com
    todos os `sets`, marcando os que ja tem resultado ou ja foram enviados."""
    out = Path(out_dir)
    n = sum(len(a["y"]) for a in _rung3_sets(out, sets, n_max).values())
    jobs = _load_jobs(out, tag)
    plano = []
    for r in resilience_levels:
        chave = job_key(nome, tag, shots, r)
        if all((out / f"{chave}_{c}_z.npz").exists() for c in sets):
            estado = "pronto"
        elif chave in jobs and not jobs[chave].get("erro"):
            estado = "enviado"
        else:
            estado = "novo"
        plano.append({"chave": chave, "resilience_level": int(r), "n_circuitos": n,
                      "conjuntos": list(sets), "estado": estado})
    return plano


def run_rung3(out_dir, class_names: list[str], backend, service, tag: str,
              resilience_levels=(0, 1), shots: int = 512,
              sets=("test_sub", "calib_qpu"), n_max: int | None = None,
              nome: str = "rung3", seconds_per_shot: float = 0.000283,
              max_time_factor: float = 2.0, log=print) -> dict:
    """Degrau 3 (e 4a): o circuito transpilado do degrau 2 (mesmo QPY) na QPU.

    Um job por nivel de resiliencia, com todos os `sets` (um PUB cada) e um
    conjunto de parametros por quadro. O test_sub e o calib_qpu no mesmo job
    veem a mesma calibracao, o que o 4b precisa, sem sessao (Open Plan).

    Os jobs custam tempo de QPU, entao:
      - o job_id e gravado em rung3_<tag>_jobs.json ANTES de esperar o resultado;
      - se o programa cair, a proxima execucao busca o resultado pelo job_id;
      - com o resultado gravado, o job nao e nem consultado;
      - na QPU, max_execution_time = max_time_factor x a estimativa
        (n circuitos x shots x seconds_per_shot): um job nao gasta alem disso.

    `nome` = "rung3_piloto" e `n_max` fazem o piloto: so mede o custo.
    """
    from datetime import datetime, timezone

    from qiskit_ibm_runtime import EstimatorV2

    out = Path(out_dir)
    if service is None and getattr(backend, "num_qubits", 0) > LOCAL_MAX_QUBITS:
        # O modo local do Runtime simula TODOS os qubits do backend (nao corta
        # os ociosos, como o Aer do degrau 2): 133 qubits nao cabem na memoria.
        raise ValueError(
            f"ensaio local do degrau 3 impossivel em {tag} ({backend.num_qubits} qubits): o modo "
            f"local do Runtime simula o chip inteiro. Use um backend falso de ate "
            f"{LOCAL_MAX_QUBITS} qubits, ou pule o ensaio: o degrau 2 ja e a simulacao com ruido "
            "desse backend, e os testes cobrem o caminho do degrau 3.")
    head = Head.load(out / "head.npz")
    caminho = out / f"transpiled_{tag}.qpy"
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} nao existe: rode o degrau 2 com --backend {tag} antes "
                                "(o degrau 3 usa o mesmo circuito transpilado)")
    t, tinfo = transpiled_circuit(out, head, None, tag)
    teste = load_angles(out, "test")
    _, x, w, obs = qiskit_circuit(head)
    obs = list(o.apply_layout(t.layout) for o in obs)
    k = len(class_names)

    dados = _rung3_sets(out, sets, n_max)
    prep = {}
    for conj, a in dados.items():
        z0 = expvals_pennylane(head, a["theta"])
        reponderar = conj == "test_sub" and n_max is None
        prep[conj] = {
            "a": a, "vals": parameter_values(t, x, w, head, a["theta"]), "z0": z0,
            "pred0": head.probabilities(z0).argmax(1),
            "ref": (teste["y"], teste["subject"]) if reponderar else None,
            "w_rep": (reweighting(a["y"], a["subject"], teste["y"], teste["subject"])
                      if reponderar else None)}
    n_total = sum(len(v["vals"]) for v in prep.values())
    estimativa = n_total * int(shots) * seconds_per_shot

    resumo_path = out / f"{nome}_{tag}_s{int(shots)}_summary.json"
    resumo = json.loads(resumo_path.read_text()) if resumo_path.exists() else {}
    resumo.update({"backend": tag, "transpilacao": tinfo, "conjuntos": list(sets),
                   "n_por_conjunto": {c: int(len(v["vals"])) for c, v in prep.items()},
                   "shots": int(shots),
                   "rung0": {c: _linha_metricas(v["a"], v["pred0"], v["pred0"], v["z0"], v["z0"],
                                                k, v["w_rep"]) for c, v in prep.items()}})
    resumo.setdefault("execucoes", {})
    for r in resilience_levels:
        chave = job_key(nome, tag, shots, r)
        jobs = _load_jobs(out, tag)
        if all((out / f"{chave}_{c}_z.npz").exists() for c in sets):
            log(f"    {chave}: ja tem resultado, nada enviado")
            continue
        if chave in jobs and service is not None and not jobs[chave].get("erro"):
            log(f"    {chave}: buscando o job {jobs[chave]['job_id']} ja enviado")
            job = service.job(jobs[chave]["job_id"])
        else:
            opcoes = {"default_shots": int(shots), "resilience_level": int(r)}
            if service is not None:
                opcoes["max_execution_time"] = int(max(60, np.ceil(estimativa * max_time_factor)))
            est = EstimatorV2(mode=backend, options=opcoes)
            pubs = [(t, obs, prep[c]["vals"][:, None, :]) for c in sets]
            job = est.run(pubs)
            jobs[chave] = {"job_id": job.job_id(), "resilience_level": int(r), "shots": int(shots),
                           "conjuntos": list(sets), "n_circuitos": int(n_total),
                           "estimativa_qpu_s": round(estimativa, 1),
                           "max_execution_time": opcoes.get("max_execution_time"),
                           "enviado_em": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            _save_jobs(out, tag, jobs)
            log(f"    {chave}: job {job.job_id()} enviado ({n_total} circuitos, "
                f"~{estimativa:.0f} s de QPU estimados); esperando a fila")
        try:
            resultados = job.result()
        except Exception as e:
            # Job com erro (ex.: qubit do layout fora do ar, tempo maximo
            # estourado): fica marcado, e a proxima execucao envia de novo.
            jobs[chave]["erro"] = repr(e)[:500]
            _save_jobs(out, tag, jobs)
            raise
        uso = None
        try:
            uso = float(job.usage())
        except Exception:  # noqa: BLE001
            pass
        try:
            metricas = job.metrics()
        except Exception as e:  # noqa: BLE001
            metricas = {"erro": repr(e)}
        try:
            props = backend.properties()
            if props is not None:
                (out / f"{chave}_backend_properties.json").write_text(
                    json.dumps(props.to_dict(), indent=1, default=str))
        except Exception:  # noqa: BLE001
            pass
        execucao = {"job_id": jobs[chave]["job_id"], "resilience_level": int(r),
                    "n_circuitos": int(n_total), "qpu_segundos": uso,
                    "qpu_segundos_por_circuito": None if uso is None else uso / n_total,
                    "qpu_segundos_por_shot": None if uso is None else uso / (n_total * int(shots)),
                    "metricas_job": metricas, "por_conjunto": {}}
        for i, conj in enumerate(sets):
            v = prep[conj]
            dado = resultados[i].data
            z = np.asarray(dado.evs, dtype=float)
            np.savez_compressed(out / f"{chave}_{conj}_z.npz", z=z,
                                stds=np.asarray(dado.stds, dtype=float),
                                filename=v["a"]["filename"], job_id=jobs[chave]["job_id"])
            p = head.probabilities(z)
            save_predictions(out, f"{chave}_{conj}", v["a"], z, p, class_names, reference=v["ref"])
            linha = _linha_metricas(v["a"], p.argmax(1), v["pred0"], z, v["z0"], k, v["w_rep"])
            linha["encolhimento"] = float((z * v["z0"]).sum() / (v["z0"] * v["z0"]).sum())
            execucao["por_conjunto"][conj] = linha
        resumo["execucoes"][f"r{r}"] = execucao
        jobs[chave].update({"concluido": True, "qpu_segundos": uso})
        _save_jobs(out, tag, jobs)
        resumo_path.write_text(json.dumps(resumo, indent=2, default=str))
    resumo_path.write_text(json.dumps(resumo, indent=2, default=str))
    return resumo
