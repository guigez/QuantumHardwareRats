"""
ORQUESTRADOR DO EXPERIMENTO EM HARDWARE (por enquanto: exportacao, degraus 0 e 0b)
=================================================================================

Le os resultados de uma execucao do run_quantum.py ja concluida e nao treina
nada. Desenho em docs/desenho_hardware.md.

Etapas (em ordem; `all` roda as tres):

  export   angulos theta do H1 vencedor de cada dobra + conferencia contra o
           predictions_test.csv do grid (degrau 0). Unica etapa que carrega a
           ResNet50; roda em GPU ou CPU, inclusive em outra maquina.
  rung0    <Z> exatos em default.qubit a partir dos angulos; predicoes e
           metricas no teste inteiro e no test_sub.
  rung0b   o mesmo circuito em Qiskit (vetor de estado) contra o PennyLane.

Uso:

    python run_hardware.py all --results_dir ../main_results --task binary \\
        --images_dir ../../_dataset/images --device cuda

A pasta do treino (--results_dir) so e lida. Tudo e gravado em --out_dir
(padrao: a irma <results_dir>_hardware, ex.: ../main_results_hardware), com a
mesma estrutura: <out_dir>/<task>/fold_XX/<familia>/. Sai com codigo 1 se
alguma conferencia falhar.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import classical_bridge  # noqa: E402,F401

import argparse  # noqa: E402
import json  # noqa: E402

from common import resolve_device, silence_known_warnings  # noqa: E402
from manifest import class_names_for  # noqa: E402

import hybrid_hardware as hw  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "hardware_binary.json"


def fold_dirs(task_dir: Path, family: str, only: list[int] | None):
    """(indice, fold_csv, family_dir) das dobras em que a familia tem vencedor."""
    saida = []
    for d in sorted(task_dir.glob("fold_*")):
        i = int(d.name.split("_")[1])
        if only is not None and i not in only:
            continue
        fam = d / family
        csv = task_dir / "splits" / f"{d.name}.csv"
        if not (fam / "best_selection.json").exists():
            print(f"[aviso] {fam} sem best_selection.json; dobra pulada")
            continue
        if not csv.exists():
            print(f"[aviso] {csv} nao existe; dobra pulada")
            continue
        saida.append((i, csv, fam))
    return saida


def main() -> int:
    silence_known_warnings()
    ap = argparse.ArgumentParser(description="H1 em hardware: exportacao e degraus 0 e 0b.")
    ap.add_argument("step", choices=["export", "rung0", "rung0b", "all"])
    ap.add_argument("--results_dir", required=True,
                    help="pasta da execucao do run_quantum.py (a que contem <task>/); so lida")
    ap.add_argument("--out_dir", default=None,
                    help="onde gravar (padrao: <results_dir>_hardware, ao lado dela)")
    ap.add_argument("--task", default=None, help="padrao: o da configuracao")
    ap.add_argument("--family", default=None, help="padrao: o da configuracao")
    ap.add_argument("--images_dir", default=None, help="obrigatorio no export")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--only-folds", type=int, nargs="*", default=None)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="refaz o export mesmo se ja existir")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    task = args.task or cfg["task"]
    family = args.family or cfg["family"]
    class_names = class_names_for(task)
    results = Path(args.results_dir).resolve()
    out_root = (Path(args.out_dir) if args.out_dir
                else results.parent / f"{results.name}_hardware").resolve()
    if out_root == results or results in out_root.parents:
        print(f"[ERRO] --out_dir ({out_root}) nao pode ficar dentro de --results_dir",
              file=sys.stderr)
        return 1
    print(f"lendo de   {results}\ngravando em {out_root}")
    task_dir = results / task
    folds = fold_dirs(task_dir, family, args.only_folds)
    if not folds:
        print(f"[ERRO] nenhuma dobra de {family} com vencedor em {task_dir}", file=sys.stderr)
        return 1

    etapas = ["export", "rung0", "rung0b"] if args.step == "all" else [args.step]
    if "export" in etapas and not args.images_dir:
        print("[ERRO] --images_dir e obrigatorio no export", file=sys.stderr)
        return 1
    device = resolve_device(args.device) if "export" in etapas else None

    falhas = []
    for i, fold_csv, fam in folds:
        out = out_root / task / fam.parent.name / family
        print(f"\n=== {task} fold_{i:02d}  {fam}  ->  {out}")
        if "export" in etapas:
            ja = (out / "angles_test.npz").exists()
            if ja and not args.force:
                print("  export: ja existe (use --force para refazer)")
            else:
                print(f"  export em {device}")
                hw.export_fold(fam, out, fold_csv, args.images_dir, device,
                               cfg["subset_sizes"], int(cfg["subset_seed"]),
                               batch_size=int(cfg.get("export_batch_size", 32)),
                               num_workers=args.num_workers)
            r = hw.check_rung0(fam, out, float(cfg["rung0_margin_tol"]),
                               float(cfg["rung0_f1_tol"]), float(cfg["rung0_prob_tol"]))
            print(f"  degrau 0 (export x grid): {'OK' if r['ok'] else 'FALHOU'}  "
                  f"{r['n_export']} quadros, {r['classes_discordantes']} classes diferentes "
                  f"(margem max {r['max_margem_discordante']:.3f}), "
                  f"F1 grid {r['f1_macro_grid']:.4f} x export {r['f1_macro_export']:.4f}, "
                  f"max |dp| = {r['max_abs_prob_diff']:.2e}, nao pareados = {r['nao_pareados']}")
            if not r["ok"]:
                falhas.append(f"fold_{i:02d} degrau 0")
        if "rung0" in etapas:
            r = hw.run_rung0(out, class_names)
            for conj, v in r.items():
                rep = (f", reponderado = {v['f1_macro_reponderado']:.4f}"
                       if "f1_macro_reponderado" in v else "")
                print(f"  degrau 0 {conj:<8}: f1_macro = {v['f1_macro']:.4f}{rep}  "
                      f"(max |dp| vs export = {v['max_abs_prob_diff_vs_export']:.2e})")
        if "rung0b" in etapas:
            r = hw.check_rung0b(out, "test_sub", float(cfg["rung0b_z_tol"]))
            print(f"  degrau 0b (PennyLane x Qiskit): {'OK' if r['ok'] else 'FALHOU'}  "
                  f"max |dZ| = {r['max_abs_z_diff']:.2e}, "
                  f"{r['classes_discordantes']} classes diferentes em {r['n']}")
            if not r["ok"]:
                falhas.append(f"fold_{i:02d} degrau 0b")

    if falhas:
        print("\n[FALHAS] " + ", ".join(falhas), file=sys.stderr)
        return 1
    print("\nTodas as conferencias passaram.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
