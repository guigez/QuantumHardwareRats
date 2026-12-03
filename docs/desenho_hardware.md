# Desenho: o H1 em hardware quântico real

Exportação e degraus 0 a 3 implementados (seção Código); 4b e 4d a fazer. O
treino do grid continua como está (simulador ideal). Este experimento começa
depois dele, sobre o H1 vencedor de cada dobra do cenário binário.

**Revisão de 03/12/2026.** Com o Open Plan da IBM (~10 min de QPU por ciclo)
e os resultados dos degraus 0 a 2 e do piloto, o desenho mudou:

- a QPU roda com 512 shots;
- cada job leva o `test_sub` e um `calib` de 256 quadros juntos;
- o fine-tuning na QPU (4c) saiu;
- os resultados ficam divididos entre a dissertação (ciclos 1 e 2) e o artigo
  (ciclos 1 a 3).

As seções Degrau 3 em diante descrevem o desenho atual.

## Perguntas

1. **O H1 sobrevive ao hardware?** Quanto o F1 macro do teste cai quando o
   mesmo modelo, com os mesmos pesos, roda numa QPU real.
2. **De onde vem a perda?** Quanto é amostragem (shots finitos) e quanto é
   ruído do hardware (portas, decoerência, leitura).
3. **Corrigir depois da medida recupera a perda?** A mitigação de leitura da
   IBM (resiliência 1) e um reajuste clássico da camada de saída (4b)
   devolvem o desempenho do simulador? Ajustar o próprio circuito (SPSA) é
   avaliado só no simulador com ruído (4d).

Uma pergunta lateral sai de graça: o C1 é clássico e não muda no hardware.
Se o H1 ganhar do C1 no simulador, a perda no hardware diz se essa vantagem
sobrevive.

## Escopo

| item | escolha | motivo |
|---|---|---|
| cenário | `binary` | referência clássica forte e estável (F1 0,88 ± 0,05 na cabeça linear); 2 classes toleram melhor o encolhimento dos ⟨Z⟩ |
| modelo | H1 (`h1_vqc`), vencedor de cada dobra, treino com `--seed 42` | é o `model.pt` que sobra no grid |
| modelo extra (opcional, fora por enquanto) | o melhor H1 com `n_qubits = 4` no `grid_summary.csv`, se o vencedor for maior | circuito raso, quase sem SWAP; mostra o efeito do tamanho |
| dobras | as 4 (teste nos animais 1, 9, 10 e 11) em todos os degraus | cabem no orçamento com 512 shots |
| backend | `ibm_kingston` (Heron, 156 qubits); `ibm_fez` como segundo backend no artigo | menor erro de 2 qubits (0,0019) e de leitura (0,0108) entre as QPUs do Open Plan em 03/12/2026 |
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
    C --> D4[degrau 4<br/>4b: saída reajustada<br/>4d: SPSA no simulador]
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
| `val_sub` | animal de validação | 200 (100 por classe) | 4d (escolha do passo de parada); não vai à QPU |
| `calib_qpu` | sorteado do `calib`, por animal e classe (semente `subset_seed` + 10) | 256 | vai à QPU no mesmo job do `test_sub`; 4b |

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

`default.qubit` com `shots ∈ {256, 512, 1024, 4096}`, 5 repetições com
sementes diferentes. Mede o ruído que existe mesmo num hardware perfeito. O
espalhamento entre as 5 repetições com 512 shots, os mesmos da QPU, é o
**piso de ruído** usado nos critérios abaixo.

Implementação: as probabilidades exatas das 2ⁿ bases saem do `default.qubit`
uma vez por conjunto (`qml.probs`). Cada repetição sorteia as contagens de uma
multinomial com `shots` medidas, que é o que o `default.qubit` com shots faz.
Os n qubits saem da mesma medida, então as estimativas dos ⟨Z_i⟩ são
correlacionadas, como no hardware. Cada execução tem a sua semente, derivada
de `rung1.seed`, do conjunto, dos shots e da repetição. O piso de ruído é o
desvio padrão do F1 macro entre as 5 repetições no `test_sub` com 512 shots.

Resultado (03/12/2026, antes de entrar o 512): no teste inteiro, a média com
1024 shots fica a até 0,002 do F1 exato. O desvio do F1 no `test_sub` com
1024 shots ficou entre 0,0014 e 0,0037.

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
- **Shots.** `--shots` troca os da configuração. Com outro número que não
  1024, os arquivos ganham o sufixo `_s<shots>` (ex.:
  `rung2_ibm_kingston_s512_*`) e não sobrescrevem a execução de 1024.
- **Backends.** `--backend fake_<nome>` (ex.: `fake_torino`) usa os dados de
  calibração que vêm com o `qiskit-ibm-runtime`, sem conta. `--backend
  ibm_<nome>` lê o backend real pela conta salva com
  `QiskitRuntimeService.save_account`. Só lê propriedades e não gasta tempo de
  QPU. O backend do artigo deve ser o mesmo do degrau 3.

### Degrau 3: QPU real, sem ajuste (e o 4a)

`EstimatorV2` do `qiskit-ibm-runtime`, que devolve ⟨Z_i⟩ direto, no
`ibm_kingston`, com **512 shots**. Um job por dobra e por nível de
resiliência, com dois PUBs do mesmo circuito: o `test_sub` (400 quadros) e o
`calib_qpu` (256). Os dois conjuntos rodam juntos e veem a mesma calibração.
Por isso o mesmo job é o degrau 3 (no `test_sub`) e o 4a (no `calib_qpu`),
sem precisar de sessão.

- `resilience_level = 0`: hardware cru;
- `resilience_level = 1`: com mitigação de erro de leitura (TREX).

Implementação, pensada para o Open Plan (sem sessão, ~10 min de QPU por ciclo):

- **Mesmo circuito do degrau 2.** O degrau 3 lê o `transpiled_<backend>.qpy`
  do degrau 2. O degrau 2 do `ibm_kingston` rodou em 03/12/2026, com a
  calibração das 14h25 desse dia. Se a IBM tirar do ar um qubit do layout, o
  job falha. Nesse caso, apague o retrato e os QPY desse backend, refaça o
  degrau 2 e declare a nova calibração.
- **Nunca paga duas vezes.** O `job_id` é gravado em
  `rung3_<backend>_jobs.json` antes de esperar a fila. Se o programa cair, a
  próxima execução busca o resultado pelo `job_id`. Com o resultado gravado,
  o job nem é consultado. Um job que terminou com erro fica marcado e é
  reenviado.
- **Teto de gasto por job.** Cada job vai com `max_execution_time` igual a 2
  vezes a estimativa (circuitos × shots × 0,283 ms por shot, medido no
  piloto). Um job não gasta além disso.
- **Só gasta com confirmação.** Sem `--confirm-qpu`, o comando só mostra o
  plano (jobs, circuitos, segundos estimados, o que já está pronto) e não
  conecta na IBM. `--resilience` escolhe os níveis e `--only-folds`, as
  dobras.
- **Piloto.** `--pilot` roda 100 quadros do `test_sub` da primeira dobra, 50
  de cada classe, e mede o custo por shot.
- **Ensaio sem custo, só em chip pequeno.** Com `--backend fake_<nome>`, o
  mesmo código roda no modo local do Runtime (Aer), sem conta e sem
  confirmação. O modo local simula o chip inteiro, sem cortar os qubits
  ociosos, então só funciona em backends falsos de até 27 qubits. Os testes
  cobrem o caminho com o `fake_manila`.
- **O que fica gravado por job:** F1, trocas contra o degrau 0, encolhimento
  dos ⟨Z⟩ por conjunto, segundos de QPU, métricas do job e propriedades do
  backend.

**Piloto (03/12/2026).** 100 quadros da dobra 0 (todos da mesma classe; o
sorteio balanceado entrou depois), 1024 shots, resiliência 0. Foram 29 s de
QPU, ou seja, 0,29 s por circuito ou 0,283 ms por shot, que é praticamente o
intervalo entre shots da QPU. O custo cresce com os shots. Encolhimento de
0,76, contra 0,91 previsto pelo degrau 2 com o mesmo backend, e 0 trocas de
classe.

### Degrau 4: corrigir depois da medida

O desenho original (SPSA na QPU dentro de uma sessão) não cabe no Open Plan.
Seriam ~5.950 circuitos por dobra, ~29 min de QPU, e mais de 60 jobs em
sequência, cada um esperando a fila, com a calibração mudando entre eles. O
degrau 4 passa a ser:

**4a. Hardware antes do ajuste.** São os ⟨Z⟩ do `calib_qpu` medidos no mesmo
job do degrau 3.

**4b. Recalibrar a saída.** Com os ⟨Z⟩ do `calib_qpu` medidos na QPU,
reajusta a camada `out` (n → 2) por regressão logística com pesos
balanceados. A regularização sai de validação cruzada estratificada (5
partes) dentro do `calib_qpu`. A avaliação usa os ⟨Z⟩ do `test_sub` do mesmo
job, então não há circuito novo. O mesmo procedimento roda em cada braço
(`sim_ideal`, `sim_ruido`, `qpu_r0`, `qpu_r1`) com os ⟨Z⟩ do `calib_qpu`
daquele braço. Isso mede quanto da perda é só o encolhimento dos ⟨Z⟩, que uma
reescala linear corrige, e compara essa correção clássica com a mitigação da
IBM (resiliência 1).

**4d. Ajuste do circuito no simulador com ruído.** SPSA só nos pesos do
circuito, no Aer com o ruído do `ibm_kingston` (512 shots), partindo dos
pesos do simulador e da saída do 4b.

| item | escolha |
|---|---|
| batch | 32 quadros do `calib`, sorteados a cada passo |
| passos | até 60 |
| sementes | 5 por dobra |
| avaliação | `val_sub` a cada 10 passos; fica o passo com maior F1 macro |
| saída | reajustada no fim como no 4b |

Não gasta QPU. Mostra se ajustar o circuito ganharia algo além do 4b, sob o
ruído que o modelo conhece.

**4c (SPSA na QPU)** fica fora, a não ser que apareça acesso pago, pelo
IBM Quantum Credits ou por uma parceria da Unicamp.

## Braços comparados

Todos no mesmo `test_sub` de cada dobra:

| braço | o que é | onde roda | dissertação | artigo |
|---|---|---|---|---|
| `sim_ideal` | ⟨Z⟩ exatos | degrau 0 | sim | sim |
| `sim_shots` | 512 e 1024 shots, 5 repetições | degrau 1 | sim | sim |
| `sim_ruido` | Aer + ruído do `ibm_kingston`, 512 shots | degrau 2 | sim | sim |
| `qpu_r0` | QPU crua | degrau 3, mês 1 | sim | sim |
| `qpu_r1` | QPU com mitigação de leitura | degrau 3, meses 1 e 2 | sim | sim |
| `*_recal` | saída reajustada com o `calib_qpu` do mesmo braço | 4b | sim | sim |
| `sim_ruido_ft` | circuito ajustado por SPSA no simulador com ruído | 4d | sim | sim |
| `c1` | C1 vencedor, clássico | — | sim | sim |
| `qpu_r0_dia2` | repetição do `qpu_r0` em outro dia | mês 3 | — | sim |
| `qpu_fez_r0` | `qpu_r0` no `ibm_fez`, 2 dobras | mês 3 | — | sim |
| `sim_ruido_torino` | degrau 2 com o `fake_torino` (calibração de fev/2025) | já rodado | — | sim (sensibilidade) |

## Critérios, fixados antes dos jobs do mês 1

A unidade independente é o animal (n = 4). Por animal, sobre o `test_sub`:

- **Degraus 0 e 0b:** os critérios da seção do degrau 0 e |ΔZ| < 10⁻⁶ no 0b.
  Atendidos nas 4 dobras.
- **Q1, "o H1 sobrevive ao hardware":**
  |F1(`qpu_r1`) − F1(`sim_ideal`)| ≤ máx(0,02; piso de ruído com 512 shots)
  em pelo menos 3 dos 4 animais. O piso de ruído é o desvio do F1 entre as 5
  repetições do degrau 1. O `qpu_r0` é reportado com o mesmo critério.
- **Q2, de onde vem a perda:** para o F1 e para o encolhimento,

  | componente | diferença |
  |---|---|
  | amostragem | `sim_shots` − `sim_ideal` |
  | ruído que o modelo prevê | `sim_ruido` − `sim_shots` |
  | ruído que o modelo não captura | `qpu_r0` − `sim_ruido` |

  É descritivo, por animal, com média e desvio entre animais.
- **Q3, "a correção recupera":** um braço corrigido (`qpu_r1`,
  `qpu_r0_recal` ou `qpu_r1_recal`) recupera se tiver encolhimento mais
  perto de 1 que o `qpu_r0` e F1 maior ou igual ao dele, em pelo menos 3 dos
  4 animais. Se o `qpu_r0` não perder F1 (dentro do piso), Q3 é avaliada só
  pelos ⟨Z⟩, e a conclusão é que não havia perda de F1 a recuperar.
- **"A vantagem sobre o C1 sobrevive":** só se aplica se o H1 venceu o C1 no
  simulador pelo critério do README. Vale se o melhor braço de QPU continua
  acima do `c1` nos mesmos animais.
- **Só no artigo:** estabilidade entre dias,
  |F1(`qpu_r0_dia2`) − F1(`qpu_r0`)| por animal, comparado com o piso; e
  dependência do backend, `qpu_fez_r0` contra `qpu_r0` nas 2 dobras.

**Métricas por animal:** F1 macro no `test_sub` balanceado e reponderado;
encolhimento; |Δz| médio; trocas de classe contra o `sim_ideal`; McNemar
pareado por quadro contra o `sim_ideal`, como complemento. O bootstrap sobre
quadros é reportado com o aviso de que é otimista, porque quadros vizinhos
são quase iguais.

## Orçamento

A 0,283 ms por shot (piloto), um job por dobra com 656 circuitos (400 do
`test_sub` + 256 do `calib_qpu`) e 512 shots custa ~95 s com resiliência 0.
A resiliência 1 deve custar de 1 a 1,5 vez isso; o primeiro job dela mede o
valor.

| ciclo do Open Plan | jobs | estimativa | destino |
|---|---|---|---|
| mês 1 (dez/2026; ~9,5 min livres depois do piloto) | r0 nas dobras 0 a 3; r1 na dobra 0 | 7,9 a 8,7 min | dissertação |
| mês 2 | r1 nas dobras 1 a 3 | 4,8 a 7,1 min, com sobra para refazer | dissertação |
| mês 3 | r0 de novo nas dobras 0 a 3 (outro dia); r0 no `ibm_fez`, 2 dobras | ~9,5 min | artigo |

Se a resiliência 1 custar mais de 1,5 vez a 0, o mês 2 prioriza as dobras na
ordem 1, 2, 3, e o que faltar passa para o mês 3, no lugar do `ibm_fez`.

Os degraus 0 a 2, o 4b e o 4d rodam localmente e não custam tempo de QPU.

## Ordem de execução

Feito até 03/12/2026: exportação, degraus 0, 0b, 1 (256, 1024 e 4096 shots)
e 2 (`fake_torino` e `ibm_kingston`, 1024 shots), e o piloto.

**Mês 1 (dissertação):**

1. Degrau 1 de novo, agora com 512 shots também. Sem custo; os números de
   256, 1024 e 4096 não mudam, porque a semente depende dos shots.
2. Degrau 2 do `ibm_kingston` com 512 shots no `test_sub` e no `calib_qpu`
   (`--shots 512 --sets test_sub calib_qpu`). Sem custo; usa o mesmo QPY.
3. Degrau 3, resiliência 0, dobras 0 a 3: um job por dobra.
4. Degrau 3, resiliência 1, dobra 0. Mede o custo da resiliência 1.
5. 4b em todos os braços disponíveis e 4d no servidor.

**Mês 2 (dissertação):** degrau 3, resiliência 1, dobras 1 a 3; 4b nesses
braços; tabela `hardware_by_subject.csv` e figuras.

**Mês 3 (artigo):** degrau 2 do `ibm_fez` (sem custo); `qpu_r0_dia2` nas 4
dobras; `qpu_fez_r0` em 2 dobras.

A dissertação é fechada com os dados dos meses 1 e 2. O artigo contém tudo
isso, mais o mês 3 e a sensibilidade ao `fake_torino`.

## Código

| arquivo | papel | situação |
|---|---|---|
| `src/hybrid_hardware.py` | exportação dos ângulos, degraus 0 a 3, circuito em Qiskit | pronto |
| `run_hardware.py` | orquestrador: `export`, `rung0`, `rung0b`, `rung1`, `rung2`, `rung3`, `all` | pronto |
| `scripts/run_hardware_server.sh` | o mesmo no servidor, com nohup, CPU e nice 19 | pronto |
| `configs/hardware_binary.json` | tamanhos e semente dos subconjuntos, tolerâncias | pronto |
| `tests/test_hardware.py` | tradução Qiskit × PennyLane, exportação contra o grid, degraus 1 a 3 com backend falso, retomada pelo `job_id`, sem QPU | pronto |
| 4b e 4d | recalibração da saída; SPSA no simulador com ruído | a fazer |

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
| `rung2_<backend>[_s<shots>]_z_<conjunto>.npz`, `predictions_rung2_<backend>[_s<shots>]_*.csv`, `rung2_<backend>[_s<shots>]_summary.json` | degrau 2 (sem sufixo = 1024 shots) |
| `angles_calib_qpu.npz` | os 256 quadros do `calib` que vão à QPU, com o índice no `calib` |
| `rung3_<backend>_jobs.json` | `job_id` de cada job enviado, horário, segundos de QPU |
| `rung3_<backend>_s<shots>_r<nível>_<conjunto>_z.npz`, `predictions_rung3_<backend>_s<shots>_r<nível>_<conjunto>.csv`, `rung3_<backend>_s<shots>_summary.json` | degrau 3, um par de arquivos por conjunto do job (o piloto usa o prefixo `rung3_piloto`) |

E, uma vez por cenário, `main_results_hardware/binary/_backend/<backend>/`:
modelo de ruído, `target`, propriedades e data da calibração.

Degraus 1 e 2, depois do 0 e do 0b, sem refazer a exportação:

```bash
nice -n 19 ~/hwenv/bin/python run_hardware.py rung1 --results_dir ../main_results
nice -n 19 ~/hwenv/bin/python run_hardware.py rung2 --results_dir ../main_results --backend fake_torino --threads 4
```

Mês 1, com a conta da IBM salva no servidor:

```bash
# sem custo: degrau 1 com 512 shots, e degrau 2 do ibm_kingston com 512 shots no test_sub e no calib_qpu
nice -n 19 ~/hwenv/bin/python run_hardware.py rung1 --results_dir ../main_results
nice -n 19 ~/hwenv/bin/python run_hardware.py rung2 --results_dir ../main_results --backend ibm_kingston --shots 512 --sets test_sub calib_qpu --threads 4
# plano da resiliência 0 nas 4 dobras, sem enviar nada
~/hwenv/bin/python run_hardware.py rung3 --results_dir ../main_results --backend ibm_kingston --resilience 0
# envia (gasta QPU)
~/hwenv/bin/python -u run_hardware.py rung3 --results_dir ../main_results --backend ibm_kingston --resilience 0 --confirm-qpu
# resiliência 1 só na dobra 0 (gasta QPU)
~/hwenv/bin/python -u run_hardware.py rung3 --results_dir ../main_results --backend ibm_kingston --resilience 1 --only-folds 0 --confirm-qpu
```

Mês 2: `--resilience 1 --only-folds 1 2 3`.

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
