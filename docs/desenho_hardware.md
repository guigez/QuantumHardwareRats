# Desenho: o H1 em hardware quântico real

Proposta de extensão, ainda sem código. O treino do grid continua como está
(simulador ideal). Este experimento começa depois dele, sobre o H1 vencedor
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
| modelo extra | o melhor H1 com `n_qubits = 4` no `grid_summary.csv`, se o vencedor for maior | circuito raso, quase sem SWAP; mostra o efeito do tamanho |
| dobras | as 4 (teste nos animais 1, 9, 10 e 11) nos degraus 0 a 3; o degrau 4 primeiro em uma | o degrau 4 é o mais caro |
| H2, H3 | fora | o H2 é mais profundo; o H3 é pulado no binário |

O `hybrid_grid.py` apaga o `model.pt` dos candidatos que perderam. Para ter o
modelo extra, rode o grid binário com a opção que os mantém, ou retreine só
aquele candidato.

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
| `calib` | animais de treino | 512 (256 por classe) | degrau 4 (ajuste) |
| `val_sub` | animal de validação | 200 (100 por classe) | degrau 4 (escolha do passo de parada) |

- Os degraus 0 a 2 são reportados no teste inteiro **e** no `test_sub`. Todas
  as comparações entre degraus são pareadas sobre o `test_sub`.
- Os quadros são sorteados espalhados no tempo, não em blocos, porque quadros
  vizinhos são quase iguais. Mesmo assim, o intervalo de confiança por
  bootstrap sobre quadros é otimista: a unidade independente continua sendo o
  animal, como no resto do projeto.
- O `test_sub` só é avaliado no degrau 4 no fim, uma vez, como no grid.

## Os degraus

### Degrau 0: simulador ideal (hoje)

`default.qubit`, sem shots. É a referência.

**Verificação obrigatória:** no teste inteiro, as predições têm de bater com o
`predictions_test.csv` do treino. Se não baterem, a exportação dos ângulos tem
erro.

### Degrau 0b: tradução para Qiskit

O hardware IBM recebe um circuito Qiskit. Escreva o mesmo circuito à mão
(AngleEmbedding RY; StronglyEntanglingLayers com `Rot(φ,θ,ω) = RZ(ω)·RY(θ)·RZ(φ)`
e CNOTs de alcance `r = (l mod (n−1)) + 1` na camada l; BasicEntanglerLayers
com RY e anel de CNOTs), ou converta com o plugin `pennylane-qiskit`.

**Verificação obrigatória:** no Aer em vetor de estado, os ⟨Z_i⟩ têm de bater
com o degrau 0 até ~1e-6 em todas as imagens do `test_sub`. Isso garante que
toda a diferença dos degraus seguintes é física, não erro de tradução.

### Degrau 1: shots finitos

`default.qubit` com `shots ∈ {256, 1024, 4096}`, 5 repetições com sementes
diferentes. Mede o ruído que existe mesmo num hardware perfeito. O espalhamento
entre as 5 repetições com 1024 shots é o **piso de ruído** usado nos critérios
abaixo.

### Degrau 2: simulador com ruído do backend

Aer com `NoiseModel.from_backend(<backend escolhido>)`, 1024 shots, o circuito
**transpilado uma vez** para o backend (mesmo layout, mesma otimização) e
reaproveitado nos degraus 2, 3 e 4. É o ensaio geral: se o modelo desmorona
aqui, a QPU não vai salvar. Também é onde o degrau 4 é testado antes de gastar
tempo de QPU.

Registre: backend, data da calibração usada pelo modelo de ruído, layout
físico, profundidade e número de portas de 2 qubits depois da transpilação.

### Degrau 3: QPU real, sem ajuste

`EstimatorV2` do `qiskit-ibm-runtime` (devolve ⟨Z_i⟩ direto), 1024 shots, o
`test_sub` inteiro num job só (um circuito parametrizado, um conjunto de
parâmetros por imagem). Duas configurações:

- `resilience_level = 0`: hardware cru;
- `resilience_level = 1`: com mitigação de erro de leitura (barata).

Registre o `job_id`, o horário e as propriedades do backend no momento do job.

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

## Código previsto

| arquivo | papel |
|---|---|
| `src/hybrid_hardware.py` | exportação dos ângulos, circuito em Qiskit, avaliação de ⟨Z⟩ em cada degrau, SPSA |
| `run_hardware.py` | orquestrador: `export`, `rung --level 0..3`, `finetune`, `aggregate` |
| `configs/hardware_binary.json` | backend, shots, tamanhos dos conjuntos, hiperparâmetros do SPSA, sementes do sorteio |
| `tests/test_hardware.py` | degrau 0b em Aer e um passo de SPSA em simulador, sem QPU |

Saídas em `<resultados>/binary/fold_XX/h1_vqc/hardware/`: os ângulos, um CSV
de ⟨Z⟩ e de predições por braço, o log do SPSA, os `job_id` e as propriedades
do backend. A tabela final de braços por animal vai em
`binary/_tabelas/hardware_by_subject.csv`.

Dependências novas: `qiskit`, `qiskit-aer`, `qiskit-ibm-runtime` (e
`pennylane-qiskit`, se a tradução for pelo plugin).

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
