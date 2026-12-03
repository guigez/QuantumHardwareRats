# Desenho: o H1 em hardware quântico real

Exportação e degraus 0 a 3 implementados (seção Código); degrau 4 a fazer,
dependendo do plano de acesso à IBM. O treino do grid continua como está (simulador ideal). Este experimento começa depois dele, sobre o H1 vencedor
de cada dobra do cenário binário.

## Perguntas

1. **O H1 sobrevive ao hardware?** Quanto o F1 macro do teste cai quando o
   mesmo modelo, com os mesmos pesos, roda numa QPU real.
2. **De onde vem a perda?** Quanto é amostragem (shots finitos) e quanto é
   ruído do hardware (portas, decoerência, leitura).
3. **O fine-tuning no hardware recupera a perda?** Ajustar o circuito na
   própria QPU, por poucos passos, devolve o desempenho do simulador?

Uma pergunta lateral sai de graça: o C1 é clássico e não muda no hardware.
Se o H1 ganhar do C1 no simulador, a perda no hardware diz se essa vantagem
sobrevive.

## Escopo

| item | escolha | motivo |
|---|---|---|
| cenário | `binary` | referência clássica forte e estável (F1 0,88 ± 0,05 na cabeça linear); 2 classes toleram melhor o encolhimento dos ⟨Z⟩ |
| modelo | H1 (`h1_vqc`), vencedor de cada dobra, treino com `--seed 42` | é o `model.pt` que sobra no grid |
| modelo extra (opcional, fora por enquanto) | o melhor H1 com `n_qubits = 4` no `grid_summary.csv`, se o vencedor for maior | circuito raso, quase sem SWAP; mostra o efeito do tamanho |
| dobras | as 4 (teste nos animais 1, 9, 10 e 11) nos degraus 0 a 3; o degrau 4 primeiro em uma | o degrau 4 é o mais caro |
| H2, H3 | fora | o H2 é mais profundo; o H3 é pulado no binário |

O `hybrid_grid.py` apaga o `model.pt` dos candidatos que perderam. Se o
modelo extra entrar, ele precisa ser retreinado, de preferência no servidor do
grid; treinado em outra máquina, é outro modelo e tem de ser declarado assim.

## Ideia central: o hardware só vê ângulos

Em todos os degraus, o backbone, a compressão e a saída ficam fixos e rodam na
CPU ou GPU. Para cada imagem, uma vez:

```
x  →  encoder.features  →  compress  →  θ = (π/2)·tanh(·)  ∈ [-π/2, π/2]^n
```

com o modelo em `eval()` e sem augment. Os ângulos θ de cada imagem são
gravados num arquivo. Dali em diante, cada degrau só troca **quem calcula
⟨Z_i⟩(θ; w)**, e a saída `out` (n → 2) é aplicada por fora. Isso garante que:

- todos os degraus usam exatamente as mesmas entradas;
- a QPU recebe n números por imagem, não uma imagem;
- o custo de cada degrau é só o número de circuitos.

```mermaid
flowchart LR
    A[imagem] --> B[ResNet50 + compress + tanh<br/>GPU, uma vez]
    B --> C[(ângulos θ)]
    C --> D0[degrau 0<br/>default.qubit exato]
    C --> D1[degrau 1<br/>default.qubit + shots]
    C --> D2[degrau 2<br/>Aer + ruído do backend]
    C --> D3[degrau 3<br/>QPU real]
    C --> D4[degrau 4<br/>fine-tuning na QPU]
    D0 & D1 & D2 & D3 & D4 --> E[⟨Z⟩ → out n→2 → F1 macro]
```

## Conjuntos de imagens

O teste completo tem de 2,7 mil a 4,5 mil quadros por animal. Os degraus 0 a
2 são baratos e rodam no teste inteiro. Para os degraus 3 e 4 sorteia-se, por
dobra, um **subconjunto fixo**, estratificado por classe:

| conjunto | de onde | tamanho por dobra | usado em |
|---|---|---|---|
| `test_sub` | animal de teste | 400 (200 por classe) | degraus 0 a 4, sempre os mesmos quadros |
| `calib` | animais de treino | 512 (256 por classe), dividido igualmente entre os animais | degrau 4 (ajuste) |
| `val_sub` | animal de validação | 200 (100 por classe) | degrau 4 (escolha do passo de parada) |

- Os degraus 0 a 2 são reportados no teste inteiro **e** no `test_sub`. Todas
  as comparações entre degraus são pareadas sobre o `test_sub`.
- Os nomes de arquivo não trazem ordem temporal, então o sorteio é uniforme
  dentro de cada estrato, com uma semente por conjunto (`subset_seed` na
  configuração). Quadros vizinhos são quase iguais, e o intervalo de confiança
  por bootstrap sobre quadros é otimista: a unidade independente continua
  sendo o animal, como no resto do projeto.
- O `calib` é estratificado por **animal e classe**: a cota de cada classe é
  dividida igualmente entre os animais de treino, e a sobra de um animal com
  poucos quadros vai para os outros. Sem isso, o fine-tuning se adaptaria ao
  animal com mais quadros, e a pergunta é generalizar para um animal novo. A
  contagem por animal e classe fica no `export_info.json`.
- O `test_sub` e o `val_sub` ficam balanceados por classe: o F1 macro pesa as
  duas classes igualmente e precisa de uma estimativa estável de cada uma. O
  animal de teste não é balanceado, então as métricas do `test_sub` são
  gravadas também **reponderadas** para a proporção real das classes no
  animal (peso por quadro = proporção real / proporção sorteada, coluna
  `peso` nas predições, `metrics_*_test_sub_reweighted.csv`). A versão
  balanceada serve à comparação entre degraus; a reponderada estima o F1 do
  teste inteiro e conversa com o artigo 1, sem circuito a mais. A revocação
  por classe não muda com a reponderação; a precisão e o F1 mudam.
- O `test_sub` só é avaliado no degrau 4 no fim, uma vez, como no grid.

## Os degraus

### Degrau 0: simulador ideal (hoje)

`default.qubit`, sem shots. É a referência.

**Verificação obrigatória:** no teste inteiro, as predições têm de bater com o
`predictions_test.csv` do treino. Se não baterem, a exportação dos ângulos tem
erro.

O grid foi avaliado na GPU, com convoluções em TF32, e a exportação roda na
CPU em float32. Por isso a igualdade exata não é esperada. Na primeira
exportação do binário, entre 2 e 8 quadros por dobra (0,1 a 0,3%) mudaram de
classe e a maior diferença de probabilidade ficou entre 0,015 e 0,036. Todos
esses quadros já estavam quase empatados no grid (margem ≤ 0,015). Repetir a
exportação na CPU com o ambiente do próprio treino deu as mesmas 5 trocas no
fold_00, então a causa é GPU × CPU e não a versão das bibliotecas.

O critério passa se:

- todo quadro do grid é pareado com a exportação;
- todo quadro que mudou de classe tinha margem < 0,1 no grid (diferença entre
  as duas maiores probabilidades);
- |F1 macro da exportação − F1 macro do grid| ≤ 0,005;
- a maior diferença de probabilidade é < 0,1.

Um erro de exportação (pesos, pré-processamento, dobra trocada) muda centenas
de quadros, inclusive longe da fronteira, e não passa. A exportação é feita uma
vez, na CPU, e não é refeita depois do degrau 2, porque mudar os ângulos
invalida os degraus seguintes. A referência de todas as comparações é o degrau
0 calculado a partir desses ângulos. O artigo declara a exportação na CPU e
reporta os dois F1.

### Degrau 0b: tradução para Qiskit

O hardware IBM recebe um circuito Qiskit. O mesmo circuito é escrito à mão
(AngleEmbedding RY; StronglyEntanglingLayers com `Rot(φ,θ,ω) = RZ(ω)·RY(θ)·RZ(φ)`
e CNOTs de alcance `r = (l mod (n−1)) + 1` na camada l; BasicEntanglerLayers
com RY e anel de CNOTs).

**Verificação obrigatória:** no Aer em vetor de estado, os ⟨Z_i⟩ têm de bater
com o degrau 0 até ~1e-6 em todas as imagens do `test_sub`. Isso garante que
toda a diferença dos degraus seguintes é física, não erro de tradução.

### Degrau 1: shots finitos

`default.qubit` com `shots ∈ {256, 1024, 4096}`, 5 repetições com sementes
diferentes. Mede o ruído que existe mesmo num hardware perfeito. O espalhamento
entre as 5 repetições com 1024 shots é o **piso de ruído** usado nos critérios
abaixo.

Implementação: as probabilidades exatas das 2ⁿ bases saem do `default.qubit`
uma vez por conjunto (`qml.probs`). Cada repetição sorteia as contagens de uma
multinomial com `shots` medidas, que é o que o `default.qubit` com shots faz.
Os n qubits saem da mesma medida, então as estimativas dos ⟨Z_i⟩ são
correlacionadas, como no hardware. Cada execução tem a sua semente, derivada
de `rung1.seed`, do conjunto, dos shots e da repetição. O piso de ruído é o
desvio padrão do F1 macro entre as 5 repetições no `test_sub` com 1024 shots.

### Degrau 2: simulador com ruído do backend

Aer com `NoiseModel.from_backend(<backend escolhido>)`, 1024 shots, o circuito
**transpilado uma vez** para o backend (mesmo layout, mesma otimização) e
reaproveitado nos degraus 2, 3 e 4. É o ensaio geral: se o modelo desmorona
aqui, a QPU não vai salvar. Também é onde o degrau 4 é testado antes de gastar
tempo de QPU.

Registre: backend, data da calibração usada pelo modelo de ruído, layout
físico, profundidade e número de portas de 2 qubits depois da transpilação.

Implementação:

- **Ruído congelado.** Na primeira execução, o modelo de ruído
  (`NoiseModel.from_backend`) e o `target` do backend são gravados em
  `main_results_hardware/binary/_backend/<backend>/`, com a data da calibração
  e as propriedades. Todas as dobras usam esse mesmo retrato, e o degrau 2
  pode ser refeito depois sem conta nem rede. Para pegar uma calibração nova,
  apague a pasta.
- **Circuito congelado.** Em cada dobra, o circuito é transpilado uma vez
  (`optimization_level` 3, `seed_transpiler` fixo) e gravado em
  `transpiled_<backend>.qpy`, com layout, profundidade e portas de 2 qubits em
  `transpile_<backend>.json`. O código nunca sobrescreve esse arquivo. Os
  degraus 3 e 4 vão ler o mesmo QPY.
- **Medida como na QPU.** O Aer recebe o circuito transpilado com uma medida
  no qubit físico de cada qubit lógico, e o ⟨Z_i⟩ é a média dos ±1 nas
  contagens. É o que a QPU faz com `resilience_level = 0`, sem mitigação.
- **Encolhimento.** Além do F1, cada execução registra a inclinação de ⟨Z⟩
  ruidoso contra ⟨Z⟩ exato (1 = sem perda de contraste). É o que o 4b corrige.
- **Backends.** `--backend fake_<nome>` (ex.: `fake_torino`) usa os dados de
  calibração que vêm com o `qiskit-ibm-runtime`, sem conta. `--backend
  ibm_<nome>` lê o backend real pela conta salva com
  `QiskitRuntimeService.save_account`. Só lê propriedades e não gasta tempo de
  QPU. O backend do artigo deve ser o mesmo do degrau 3.

### Degrau 3: QPU real, sem ajuste

`EstimatorV2` do `qiskit-ibm-runtime` (devolve ⟨Z_i⟩ direto), 1024 shots, o
`test_sub` inteiro num job só (um circuito parametrizado, um conjunto de
parâmetros por imagem). Duas configurações:

- `resilience_level = 0`: hardware cru;
- `resilience_level = 1`: com mitigação de erro de leitura (barata).

Registre o `job_id`, o horário e as propriedades do backend no momento do job.

Implementação, pensada para o Open Plan (sem sessão, ~10 min de QPU por mês):

- **Mesmo circuito do degrau 2.** O degrau 3 lê o `transpiled_<backend>.qpy`
  do degrau 2. Por isso o degrau 2 precisa rodar antes com o mesmo
  `--backend` real, de preferência perto do dia do degrau 3: o layout é
  escolhido com a calibração do retrato. Se a IBM tirar do ar um qubit do
  layout, o job falha; aí apague o retrato e os QPY desse backend e refaça o
  degrau 2.
- **Um job por nível de resiliência**, com os 400 quadros do `test_sub` como
  400 conjuntos de parâmetros do mesmo circuito, em modo job (sem sessão).
- **Nunca paga duas vezes.** O `job_id` é gravado em
  `rung3_<backend>_jobs.json` antes de esperar a fila. Se o programa cair, a
  próxima execução busca o resultado pelo `job_id`. Com o resultado gravado,
  o job nem é consultado. Um job que terminou com erro fica marcado e é
  reenviado.
- **Só gasta com confirmação.** Sem `--confirm-qpu`, o comando só mostra o
  plano (quais jobs, quantos circuitos, o que já está pronto) e não conecta na
  IBM.
- **Piloto.** `--pilot` roda 100 quadros do `test_sub` da primeira dobra, com
  resiliência 0, e extrapola o tempo de QPU cobrado para o degrau 3 completo
  (2 níveis × 400 quadros × 4 dobras = 3.200 circuitos).
- **Ensaio sem custo, só em chip pequeno.** Com `--backend fake_<nome>`, o
  mesmo código roda no modo local do Runtime (Aer), sem conta e sem
  confirmação. Mas o modo local simula o chip inteiro, sem cortar os qubits
  ociosos (o Aer do degrau 2 corta), então só funciona em backends falsos de
  até 27 qubits; o `fake_torino` (133) é recusado antes de enviar. Para os
  chips grandes, o degrau 2 já é a simulação com ruído, e os testes cobrem o
  caminho do degrau 3 com o `fake_manila`.
- Por execução ficam o F1, as trocas contra o degrau 0, o encolhimento dos
  ⟨Z⟩, os segundos de QPU, as métricas do job e as propriedades do backend.

### Degrau 4: fine-tuning no hardware

Tudo dentro de uma *session* do Runtime, para que o ajuste e a avaliação vejam
a mesma calibração. Ordem:

**4a. Hardware antes do ajuste.** Mede ⟨Z⟩ do `calib`, do `val_sub` e do
`test_sub` com os pesos do simulador. É o degrau 3 repetido dentro da sessão,
e serve de controle contra deriva da calibração.

**4b. Só recalibrar a saída.** Com os ⟨Z⟩ medidos do `calib`, reajusta a
camada `out` (n → 2) por regressão logística com pesos balanceados,
regularização escolhida no `val_sub`. Os pesos do circuito ficam iguais e não
há circuito novo: a avaliação no teste reusa os ⟨Z⟩ do 4a. Esse braço mede
quanto da perda é só o encolhimento dos ⟨Z⟩ (leitura e despolarização), que
uma reescala linear já corrige.

**4c. Ajustar o circuito.** Parte dos pesos do simulador e da saída do 4b.
Otimiza só os pesos do circuito; backbone e compressão ficam congelados, então
não é preciso gradiente nas entradas.

| item | escolha |
|---|---|
| otimizador | SPSA: 2 avaliações da perda do batch por passo, qualquer que seja o número de parâmetros |
| batch | 32 quadros do `calib`, sorteados a cada passo |
| passos | até 60 |
| avaliação | `val_sub` a cada 10 passos; fica o passo com maior F1 macro |
| saída | no fim, reajustada como no 4b, com os ⟨Z⟩ do `calib` sob os pesos finais |
| hiperparâmetros do SPSA | escolhidos antes, no degrau 2, nunca na QPU |

Se o circuito vencedor tiver poucos parâmetros (4×1 basic tem 4), o
parameter-shift sai quase pelo mesmo preço do SPSA (8 circuitos por quadro) e
dá gradiente sem viés. Escolha entre os dois no degrau 2.

**4d. Controle no simulador com ruído.** O mesmo procedimento do 4c, no
degrau 2, com 5 sementes do SPSA. Compara o ganho do ajuste no simulador com
o da QPU (se o modelo de ruído representa bem o hardware, os dois se parecem)
e dá a variabilidade do SPSA, que na QPU só roda uma vez.

## Braços comparados

Todos no mesmo `test_sub` de cada dobra:

| braço | pesos | onde roda |
|---|---|---|
| `sim_ideal` | simulador | degrau 0 |
| `sim_shots` | simulador | degrau 1 (1024, média de 5) |
| `sim_ruido` | simulador | degrau 2 |
| `qpu` | simulador | degrau 3 (resilience 0 e 1) |
| `qpu_recal` | simulador + saída reajustada | 4b |
| `qpu_ft` | ajustados na QPU | 4c |
| `sim_ruido_ft` | ajustados no simulador com ruído | 4d |
| `c1` | C1 vencedor | clássico, inalterado |

## Critérios, fixados antes de rodar

Por animal, sobre o `test_sub`:

- **Degraus 0 e 0b:** batem exatamente. Senão, para e corrige.
- **"O H1 sobrevive ao hardware":** `qpu` (resilience 1) fica a até
  0,02 de F1 macro do `sim_ideal`, ou dentro do piso de ruído do degrau 1 (o
  que for maior), em pelo menos 3 dos 4 animais.
- **"O fine-tuning recupera":** `qpu_ft` > `qpu` em todos os animais em que o
  degrau 4 rodou, por mais que o piso de ruído; e `qpu_ft` ≥ `qpu_recal`, para
  atribuir o ganho ao ajuste do circuito e não só à recalibração da saída.
- **"A vantagem sobre o C1 sobrevive":** só se aplica se o H1 venceu o C1 no
  simulador pelo critério do README. Vale se `qpu_ft` (ou `qpu`) continua acima
  do `c1` nos mesmos animais.

## Orçamento

Em circuitos de 1024 shots:

| etapa | circuitos por dobra | 1 dobra | 4 dobras |
|---|---|---|---|
| degrau 3 (2 configurações × 400) | 800 | 800 | 3.200 |
| 4a (`calib` + `val_sub` + `test_sub`) | 1.112 | 1.112 | 4.448 |
| 4c: SPSA, 60 passos × 2 × 32 | 3.840 | 3.840 | 15.360 |
| 4c: validação, 6 × 200 | 1.200 | 1.200 | 4.800 |
| 4c: reajuste da saída e teste final (512 + 400) | 912 | 912 | 3.648 |
| **total por dobra** | **7.864** | | |
| versão mínima: degrau 3 nas 4 dobras + degrau 4 em 1 | | | **~10.300** |
| versão completa: tudo nas 4 dobras | | | **~31.500** |

O tempo de QPU por circuito depende do backend, dos shots e do intervalo entre
shots. Antes de tudo, rode um **piloto** de ~100 circuitos do `test_sub` e leia
o tempo cobrado no `job.usage()`. Multiplicado pela tabela, ele dá o
orçamento real e diz se a versão completa cabe.

Os degraus 0 a 2 e o 4d rodam localmente e não custam tempo de QPU.

## Ordem de execução

1. Terminar o grid binário (todas as dobras do H1 e do C1).
2. Exportar os ângulos (teste inteiro, `test_sub`, `calib`, `val_sub`) de cada
   dobra.
3. Degraus 0 e 0b, com as duas verificações.
4. Degraus 1 e 2. Escolher aqui o backend, o otimizador e os hiperparâmetros
   do degrau 4 (rodando o 4d).
5. Piloto na QPU e orçamento real.
6. Degrau 3 nas 4 dobras.
7. Degrau 4 na dobra com maior perda no degrau 3; nas outras se o orçamento
   permitir.

## Código

| arquivo | papel | situação |
|---|---|---|
| `src/hybrid_hardware.py` | exportação dos ângulos, degraus 0 a 3, circuito em Qiskit | pronto |
| `run_hardware.py` | orquestrador: `export`, `rung0`, `rung0b`, `rung1`, `rung2`, `rung3`, `all` | pronto |
| `scripts/run_hardware_server.sh` | o mesmo no servidor, com nohup, CPU e nice 19 | pronto |
| `configs/hardware_binary.json` | tamanhos e semente dos subconjuntos, tolerâncias | pronto |
| `tests/test_hardware.py` | tradução Qiskit × PennyLane, exportação contra o grid, degraus 1 a 3 com backend falso, retomada pelo `job_id`, sem QPU | pronto |
| degrau 4 | recalibração da saída, SPSA retomável | a fazer |

A tradução para Qiskit é escrita à mão (sem o plugin `pennylane-qiskit`) e
conferida pelo degrau 0b. No 0b, o ⟨Z⟩ sai do `StatevectorEstimator`; no
degrau 2, das contagens do `SamplerV2` do Aer; no degrau 3, do `EstimatorV2`
da IBM. Os degraus 2 a 4 usam o mesmo circuito transpilado.

### Exportação e degraus 0 e 0b

A pasta do treino (`main_results`) só é lida. Tudo é gravado numa pasta irmã,
`main_results_hardware`, com a mesma estrutura (`--out_dir` escolhe outra).

Depois do grid binário, na máquina que tiver as imagens e os resultados
(GPU ou CPU):

```bash
pip install -r requirements.txt -r requirements-hardware.txt
python run_hardware.py all --results_dir ../main_results \
    --images_dir ../../_dataset/images --device cuda
```

No servidor, com nohup, na CPU e com prioridade baixa (não atrapalha um
treino na GPU), num ambiente Python separado do treino:

```bash
mkdir -p ~/pip_tmp
TMPDIR=~/pip_tmp python3 -m venv ~/hwenv
TMPDIR=~/pip_tmp ~/hwenv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
TMPDIR=~/pip_tmp ~/hwenv/bin/pip install -r requirements.txt -r requirements-hardware.txt
TMPDIR=~/pip_tmp ~/hwenv/bin/python -m pytest tests -q
PYTHON=~/hwenv/bin/python nohup bash scripts/run_hardware_server.sh > /dev/null 2>&1 &
tail -f ../main_results_hardware/run_hardware.log
```

O log, o pid e os temporários também ficam em `main_results_hardware`.

O `TMPDIR` fora do `/tmp` é porque, no servidor, o `/tmp` fica na partição raiz,
pequena e dividida com o sistema; o pip descompacta o torch lá. Se o commit do
clássico no servidor não for o do treino, não faça checkout nele (o treino em
andamento importa de lá): clone uma segunda cópia no commit certo e aponte
`CLASSICAL_CODE` para ela.

Por dobra, em `main_results_hardware/binary/fold_XX/h1_vqc/`:

| arquivo | conteúdo |
|---|---|
| `head.npz` | pesos do circuito e da saída, e a arquitetura |
| `angles_<conjunto>.npz` | θ, rótulo, sujeito, arquivo e as probabilidades da exportação |
| `export_info.json` | máquina, dispositivo, versões, commits, sorteio |
| `rung0_check.json` | exportação × `predictions_test.csv` do grid: trocas de classe com a margem no grid, F1 dos dois lados |
| `predictions_rung0_*.csv`, `metrics_rung0_*.csv` | degrau 0 no teste e no `test_sub` |
| `rung0b_check.json` | PennyLane × Qiskit |
| `rung1_z_<conjunto>.npz`, `rung1_runs.csv`, `rung1_summary.json` | degrau 1: ⟨Z⟩ de cada execução, métricas, piso de ruído |
| `transpiled_<backend>.qpy`, `transpile_<backend>.json` | circuito congelado dos degraus 2 a 4 |
| `rung2_<backend>_z_<conjunto>.npz`, `predictions_rung2_<backend>_*.csv`, `rung2_<backend>_summary.json` | degrau 2 |
| `rung3_<backend>_jobs.json` | `job_id` de cada job enviado, horário, segundos de QPU |
| `rung3_<backend>_r<nível>_test_sub_z.npz`, `predictions_rung3_<backend>_r<nível>_test_sub.csv`, `rung3_<backend>_summary.json` | degrau 3 (o piloto usa o prefixo `rung3_piloto`) |

E, uma vez por cenário, `main_results_hardware/binary/_backend/<backend>/`:
modelo de ruído, `target`, propriedades e data da calibração.

Degraus 1 e 2, depois do 0 e do 0b, sem refazer a exportação:

```bash
nice -n 19 ~/hwenv/bin/python run_hardware.py rung1 --results_dir ../main_results
nice -n 19 ~/hwenv/bin/python run_hardware.py rung2 --results_dir ../main_results --backend fake_torino --threads 4
```

Degrau 3, com a conta da IBM salva no servidor e `<backend>` o nome da QPU
(ex.: `ibm_torino`):

```bash
# degrau 2 no backend real (lê o retrato, transpila e congela o QPY; sem QPU)
nice -n 19 ~/hwenv/bin/python run_hardware.py rung2 --results_dir ../main_results --backend <backend> --threads 4
# plano do piloto, sem enviar nada
~/hwenv/bin/python run_hardware.py rung3 --results_dir ../main_results --backend <backend> --pilot
# piloto de fato (gasta QPU)
~/hwenv/bin/python run_hardware.py rung3 --results_dir ../main_results --backend <backend> --pilot --confirm-qpu
# degrau 3 completo (gasta QPU)
~/hwenv/bin/python run_hardware.py rung3 --results_dir ../main_results --backend <backend> --confirm-qpu
```

O `all` roda os degraus 0 a 2, e o 2 só se houver `--backend` (ou `BACKEND=...`
no script do servidor). O degrau 3 nunca entra no `all`.

O comando sai com código 1 se o degrau 0 ou o 0b falhar. A exportação não é
refeita se já existir (`--force` refaz).

Saídas do degrau 4, no mesmo lugar: ⟨Z⟩ e predições por braço, o log do SPSA
e os `job_id`. A tabela final
de braços por animal vai em `main_results_hardware/binary/_tabelas/hardware_by_subject.csv`.

## Riscos

- **Deriva da calibração.** A QPU muda de um dia para o outro. Por isso o
  degrau 4 roda numa sessão só e repete o degrau 3 dentro dela (4a).
- **Fila.** Cada passo do SPSA espera o anterior. Sessões reduzem a espera
  entre jobs, mas 60 passos ainda são 60 idas e voltas.
- **Mapeamento.** O ansatz `strongly` tem CNOTs de longo alcance, que viram
  SWAPs na topologia heavy-hex. Com 8 qubits e 4 camadas o circuito pode ficar
  fundo demais; o modelo extra com 4 qubits cobre esse caso.
- **Modelo de ruído otimista.** `NoiseModel.from_backend` não inclui crosstalk
  nem todos os erros correlacionados. A diferença entre `sim_ruido` e `qpu`
  mede isso.
