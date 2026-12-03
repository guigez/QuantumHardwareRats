"""
H1 FORA DO SIMULADOR IDEAL: EXPORTACAO DOS ANGULOS E DEGRAUS 0 E 0b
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

    `qc` pode ser o circuito transpilado: os parametros sao os mesmos objetos.
    """
    coluna = {p: ("x", i) for i, p in enumerate(x)}
    coluna.update({p: ("w", i) for i, p in enumerate(w)})
    pesos = head.weights.reshape(-1)
    cols = []
    for p in qc.parameters:
        fonte, i = coluna[p]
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
