"""
ORQUESTRADOR DO EXPERIMENTO EM HARDWARE (por enquanto: exportacao, degraus 0 a 3)
=================================================================================

Le os resultados de uma execucao do run_quantum.py ja concluida e nao treina
nada. Desenho em docs/desenho_hardware.md.

Etapas (em ordem; `all` roda todas, e o degrau 2 so se houver backend):

  export   angulos theta do H1 vencedor de cada dobra + conferencia contra o
           predictions_test.csv do grid (degrau 0). Unica etapa que carrega a
           ResNet50; roda em GPU ou CPU, inclusive em outra maquina.
  rung0    <Z> exatos em default.qubit a partir dos angulos; predicoes e
           metricas no teste inteiro e no test_sub.
  rung0b   o mesmo circuito em Qiskit (vetor de estado) contra o PennyLane.
  rung1    shots finitos sem ruido (256, 1024, 4096; 5 repeticoes): piso de ruido.
  rung2    Aer com o modelo de ruido do backend (--backend; fake_<nome> roda sem
           conta). O ruido e o target sao congelados em <out_dir>/<task>/_backend/
           na primeira vez, e o circuito transpilado em cada dobra (QPY).
  rung3    QPU real, com o mesmo QPY do degrau 2 (rode-o antes com o mesmo
           --backend). Um job por dobra e nivel de resiliencia, com o test_sub e
           o calib_qpu. Fora do `all`: gasta tempo de QPU. Sem --confirm-qpu so
           mostra o plano; --pilot roda so ~100 circuitos do test_sub de uma dobra
           para medir o custo. Com fake_<nome> pequeno roda local, sem custo.

Opcoes que valem para os degraus 2 e 3: --shots e --sets trocam os da
configuracao; --resilience escolhe os niveis do degrau 3.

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
import os  # noqa: E402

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
    ap = argparse.ArgumentParser(description="H1 em hardware: exportacao e degraus 0 a 3.")
    ap.add_argument("step", choices=["export", "rung0", "rung0b", "rung1", "rung2", "rung3", "all"])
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
    ap.add_argument("--backend", default=None,
                    help="degrau 2: ex. ibm_torino (conta salva) ou fake_torino (padrao: o da configuracao)")
    ap.add_argument("--threads", type=int,
                    default=int(os.environ.get("OMP_NUM_THREADS") or 4),
                    help="threads do Aer no degrau 2 (padrao: OMP_NUM_THREADS ou 4)")
    ap.add_argument("--pilot", action="store_true",
                    help="degrau 3: so o piloto (rung3.pilot_n circuitos da primeira dobra)")
    ap.add_argument("--confirm-qpu", action="store_true",
                    help="degrau 3: envia de fato os jobs a QPU (sem isto, so mostra o plano)")
    ap.add_argument("--shots", type=int, default=None,
                    help="degraus 2 e 3: troca os shots da configuracao")
    ap.add_argument("--sets", nargs="+", default=None,
                    help="degraus 2 e 3: troca os conjuntos (ex.: test_sub calib_qpu)")
    ap.add_argument("--resilience", type=int, nargs="+", default=None,
                    help="degrau 3: niveis de resiliencia (padrao: os da configuracao)")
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

    etapas = (["export", "rung0", "rung0b", "rung1", "rung2"] if args.step == "all"
              else [args.step])
    r1, r2 = cfg.get("rung1", {}), cfg.get("rung2", {})
    backend = args.backend or r2.get("backend")
    if "rung3" in etapas and not backend:
        print("[ERRO] o degrau 3 precisa de --backend", file=sys.stderr)
        return 1
    r3 = cfg.get("rung3", {})
    qpu_real = bool(backend) and not backend.startswith("fake_")
    shots2 = args.shots or int(r2.get("shots", 1024))
    sets2 = args.sets or r2.get("sets", ["test", "test_sub"])
    shots3 = args.shots or int(r3.get("shots", 512))
    sets3 = args.sets or r3.get("sets", ["test_sub", "calib_qpu"])
    calib_n = int(r3.get("calib_qpu_n", 256))
    calib_seed = int(cfg["subset_seed"]) + 10
    por_shot = float(r3.get("seconds_per_shot", 0.000283))
    if ("rung2" in etapas and "calib_qpu" in sets2) or ("rung3" in etapas and "calib_qpu" in sets3):
        for _, _, fam in folds:
            hw.ensure_calib_qpu(out_root / task / fam.parent.name / family, calib_n, calib_seed)
    if "rung3" in etapas:
        if args.pilot:
            folds = folds[:1]
            sets3 = ["test_sub"]
        n_max = int(r3.get("pilot_n", 100)) if args.pilot else None
        niveis = (args.resilience if args.resilience is not None
                  else [0] if args.pilot
                  else [int(v) for v in r3.get("resilience_levels", [0, 1])])
        nome3 = "rung3_piloto" if args.pilot else "rung3"
        novos = 0
        print(f"degrau 3 {'(piloto) ' if args.pilot else ''}em {backend}, {shots3} shots, "
              f"resiliencia {niveis}, conjuntos {sets3}:")
        for i, _, fam in folds:
            o = out_root / task / fam.parent.name / family
            for item in hw.rung3_plan(o, backend, niveis, sets3, shots3, n_max, nome3):
                est = item["n_circuitos"] * shots3 * por_shot
                print(f"  fold_{i:02d} {item['chave']}: {item['n_circuitos']} circuitos "
                      f"(~{est:.0f} s de QPU na resiliencia 0), {item['estado']}")
                novos += item["n_circuitos"] if item["estado"] == "novo" else 0
        print(f"  circuitos a enviar: {novos}, ~{novos * shots3 * por_shot / 60:.1f} min de QPU "
              f"na resiliencia 0 (a 1 custa mais; o piloto mediu "
              f"{por_shot * 1e3:.3f} ms por shot)")
        if qpu_real and not args.confirm_qpu:
            print("Nada enviado. Para gastar tempo de QPU, repita com --confirm-qpu.")
            return 0
        rt_backend, rt_service = hw.runtime_backend(backend)
        if rt_service is None and rt_backend.num_qubits > hw.LOCAL_MAX_QUBITS:
            print(f"[ERRO] {backend} tem {rt_backend.num_qubits} qubits: o modo local do Runtime "
                  f"simula o chip inteiro e nao cabe na memoria (limite {hw.LOCAL_MAX_QUBITS}). "
                  "O degrau 2 ja e a simulacao com ruido desse backend; siga para o piloto na QPU.",
                  file=sys.stderr)
            return 1
    if "rung2" in etapas and not backend:
        if args.step == "rung2":
            print("[ERRO] o degrau 2 precisa de --backend (ou rung2.backend na configuracao)",
                  file=sys.stderr)
            return 1
        print("[aviso] sem backend: degrau 2 pulado (use --backend)")
        etapas.remove("rung2")
    if "export" in etapas and not args.images_dir:
        print("[ERRO] --images_dir e obrigatorio no export", file=sys.stderr)
        return 1
    device = resolve_device(args.device) if "export" in etapas else None

    falhas = []
    custo = []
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
        if "rung1" in etapas:
            r = hw.run_rung1(out, class_names, shots_list=r1.get("shots", [256, 1024, 4096]),
                             reps=int(r1.get("reps", 5)), seed=int(r1.get("seed", 3030)),
                             sets=r1.get("sets", ["test", "test_sub"]),
                             floor_shots=int(r1.get("floor_shots", 1024)))
            for conj, por_shots in r["por_conjunto"].items():
                f0 = r["rung0"][conj]["f1_macro"]
                partes = ", ".join(f"{s}: {d['f1_mean']:.4f} +- {d['f1_std']:.4f}"
                                   for s, d in por_shots.items())
                print(f"  degrau 1 {conj:<8}: f1_macro exato {f0:.4f} | {partes}")
            if r["piso_ruido"]:
                print(f"  piso de ruido (test_sub, {r['piso_ruido']['shots']} shots): "
                      f"desvio {r['piso_ruido']['f1_std']:.4f}, "
                      f"amplitude {r['piso_ruido']['f1_amplitude']:.4f}")
        if "rung2" in etapas:
            r = hw.run_rung2(out, class_names, out_root / task / "_backend" / backend, backend,
                             shots=shots2, reps=int(r2.get("reps", 1)),
                             seed=int(r2.get("seed", 4040)),
                             optimization_level=int(r2.get("optimization_level", 3)),
                             seed_transpiler=int(r2.get("seed_transpiler", 2026)),
                             sets=sets2,
                             batch=int(r2.get("batch", 256)), threads=args.threads)
            b, t = r["backend"], r["transpilacao"]
            print(f"  degrau 2 backend {b['backend']} (calibracao {b['calibracao']}), "
                  f"layout {t['layout_fisico']}, profundidade {t['profundidade']}, "
                  f"{t['portas_2q']} portas de 2 qubits")
            for conj in sets2:
                v = r["por_conjunto"][conj]
                for e in v["execucoes"]:
                    rep_ = (f", reponderado = {e['f1_macro_reponderado']:.4f}"
                            if "f1_macro_reponderado" in e else "")
                    print(f"  degrau 2 {conj:<8} {shots2} shots: f1_macro = {e['f1_macro']:.4f}{rep_} "
                          f"(exato {v['rung0']['f1_macro']:.4f}), "
                          f"{e['trocas_vs_rung0']} trocas, encolhimento {e['encolhimento']:.3f}")
        if "rung3" in etapas:
            r = hw.run_rung3(out, class_names, rt_backend, rt_service, backend, niveis,
                             shots=shots3, sets=sets3, n_max=n_max, nome=nome3,
                             seconds_per_shot=por_shot,
                             max_time_factor=float(r3.get("max_time_factor", 2.0)))
            for nivel in [f"r{v}" for v in niveis]:
                e = r["execucoes"].get(nivel)
                if e is None:
                    continue
                seg = ("?" if e["qpu_segundos"] is None else f"{e['qpu_segundos']:.1f}")
                print(f"  degrau 3 {nivel}: job {e['job_id']}, {e['n_circuitos']} circuitos, "
                      f"{seg} s de QPU")
                for conj, c in e["por_conjunto"].items():
                    rep_ = (f", reponderado = {c['f1_macro_reponderado']:.4f}"
                            if "f1_macro_reponderado" in c else "")
                    print(f"    {conj:<9}: f1_macro = {c['f1_macro']:.4f}{rep_} "
                          f"(exato {r['rung0'][conj]['f1_macro']:.4f}), "
                          f"{c['trocas_vs_rung0']} trocas, encolhimento {c['encolhimento']:.3f}")
                if e["qpu_segundos_por_shot"]:
                    custo.append(e["qpu_segundos_por_shot"])

    if custo:
        ms = 1e3 * sum(custo) / len(custo)
        job = (int(cfg["subset_sizes"]["test_sub"]) + calib_n) * int(r3.get("shots", 512))
        print(f"\ncusto medido: {ms:.3f} ms de QPU por shot; um job completo por dobra "
              f"(test_sub + calib_qpu, {r3.get('shots', 512)} shots) custaria "
              f"~{ms * job / 1e3:.0f} s")
    if falhas:
        print("\n[FALHAS] " + ", ".join(falhas), file=sys.stderr)
        return 1
    print("\nTodas as conferencias passaram.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
