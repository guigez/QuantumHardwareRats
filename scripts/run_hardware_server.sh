#!/usr/bin/env bash
# Exportacao dos angulos e degraus 0 a 3 no servidor, com nohup.
#
# Roda na CPU e com prioridade baixa (nice 19), para nao atrapalhar um treino
# que esteja usando a GPU. Le os resultados do run_quantum.py ja concluidos
# (RESULTS, so leitura) e grava tudo em OUT, com a mesma estrutura:
# OUT/<tarefa>/fold_XX/<familia>/. Log, pid e temporarios tambem ficam em OUT,
# entao nada e escrito na pasta do treino.
#
# Uso, a partir da raiz deste repositorio:
#
#     PYTHON=~/hwenv/bin/python nohup bash scripts/run_hardware_server.sh > /dev/null 2>&1 &
#     tail -f ../main_results_hardware/run_hardware.log
#
# Use um ambiente Python SEPARADO do treino (PYTHON=...): instalar o Qiskit no
# ambiente do treino pode trocar versoes de numpy/scipy no meio de uma
# execucao em andamento. Instale-o com TMPDIR fora do /tmp (o pip descompacta
# o torch la):
#
#     mkdir -p ~/pip_tmp
#     TMPDIR=~/pip_tmp python3 -m venv ~/hwenv
#     TMPDIR=~/pip_tmp ~/hwenv/bin/pip install torch torchvision \
#         --index-url https://download.pytorch.org/whl/cpu
#     TMPDIR=~/pip_tmp ~/hwenv/bin/pip install -r requirements.txt -r requirements-hardware.txt
#
# Se o commit do classico no servidor for outro que o do treino, NAO faca
# checkout nele (o treino em andamento importa de la): clone uma segunda copia
# no commit certo e aponte CLASSICAL_CODE para ela.
#
# Variaveis (todas opcionais):
#   PYTHON         interpretador                     (padrao: python)
#   RESULTS        pasta da execucao do run_quantum  (padrao: Bernini/Quantum/main_results)
#   OUT            onde gravar                       (padrao: Bernini/Quantum/main_results_hardware)
#   DATASET        pasta dos dados                   (padrao: Bernini/_dataset)
#   CLASSICAL_CODE repositorio classico              (padrao: Bernini/Classical/classicalCodeRats)
#   STEP           export | rung0 | rung0b | rung1 | rung2 | all  (padrao: all)
#                  rung3 gasta QPU: precisa de EXTRA_ARGS="--confirm-qpu" (e "--pilot" no piloto)
#   BACKEND        degrau 2: fake_<nome> (sem conta) ou ibm_<nome> (conta salva)
#                  (padrao: nenhum; sem ele o 'all' pula o degrau 2)
#   DEVICE         cpu | cuda | auto                 (padrao: cpu)
#   THREADS        threads da CPU (torch e Aer)      (padrao: 4)
#   EXTRA_ARGS     argumentos a mais (ex.: "--only-folds 0" ou "--force")

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QUANTUM="$(dirname "$REPO")"
BERNINI="$(dirname "$QUANTUM")"

PYTHON="${PYTHON:-python}"
RESULTS="${RESULTS:-$QUANTUM/main_results}"
OUT="${OUT:-$QUANTUM/main_results_hardware}"
DATASET="${DATASET:-$BERNINI/_dataset}"
if [ -z "${CLASSICAL_CODE:-}" ]; then
    CLASSICAL_CODE="$BERNINI/Classical/classicalCodeRats"
    [ -d "$CLASSICAL_CODE" ] || CLASSICAL_CODE="$BERNINI/Classical/ClassicalCodeRats"
fi
export CLASSICAL_CODE
STEP="${STEP:-all}"
DEVICE="${DEVICE:-cpu}"
THREADS="${THREADS:-4}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
BACKEND="${BACKEND:-}"
BACKEND_ARGS=()
[ -n "$BACKEND" ] && BACKEND_ARGS=(--backend "$BACKEND")

# Limita as threads: o padrao do torch na CPU e usar todos os nucleos.
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"

# Temporarios fora do /tmp, como no run_server.sh: no servidor o /tmp fica na
# particao raiz, pequena e dividida com o sistema (ja encheu no meio do H1).
mkdir -p "$OUT"
export TMPDIR="${TMPDIR_RUN:-$OUT/tmp}"
mkdir -p "$TMPDIR"

LOG="$OUT/run_hardware.log"
exec >>"$LOG" 2>&1
echo $$ > "$OUT/run_hardware.pid"

echo "======================================================================"
echo "inicio    $(date '+%F %T')   commit $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "classico  $CLASSICAL_CODE  (commit $(git -C "$CLASSICAL_CODE" rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "dados     $DATASET/images"
echo "leitura   $RESULTS  (so leitura)"
echo "saida     $OUT"
echo "python    $(command -v "$PYTHON")"
echo "etapa     $STEP   device: $DEVICE   threads: $THREADS   backend: ${BACKEND:-nenhum}   extra: ${EXTRA_ARGS:-nenhum}"
echo "======================================================================"

if [ ! -d "$RESULTS/binary" ]; then echo "ERRO: $RESULTS/binary nao existe"; exit 1; fi
if [ ! -d "$DATASET/images" ]; then echo "ERRO: $DATASET/images nao existe"; exit 1; fi
if [ ! -d "$CLASSICAL_CODE/src" ]; then echo "ERRO: $CLASSICAL_CODE/src nao existe"; exit 1; fi
if ! "$PYTHON" -c "import torch, torchvision, sklearn, pennylane, shap, matplotlib, qiskit, qiskit_aer, qiskit_ibm_runtime"; then
    echo "ERRO: dependencias ausentes em $(command -v "$PYTHON"); rode"
    echo "      pip install -r requirements.txt -r requirements-hardware.txt"
    exit 1
fi

cd "$REPO" || exit 1
# shellcheck disable=SC2086
nice -n 19 "$PYTHON" run_hardware.py "$STEP" --results_dir "$RESULTS" \
    --out_dir "$OUT" --images_dir "$DATASET/images" --device "$DEVICE"     --threads "$THREADS" "${BACKEND_ARGS[@]}" $EXTRA_ARGS
status=$?

echo
echo "======================================================================"
echo "fim     $(date '+%F %T')   codigo de saida $status"
if [ $status -eq 0 ]; then
    echo "todas as conferencias passaram"
else
    echo "houve falha: veja acima e os *_check.json em $OUT/binary/fold_*/h1_vqc/"
fi
echo "======================================================================"
rm -f "$OUT/run_hardware.pid"
exit $status
