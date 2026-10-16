# Diário de anotações — TCC2

Registro cronológico de tudo o que foi feito no projeto: o quê, como, decisões,
dificuldades e resultados. Material de apoio para escrever o TCC.

Tarefa original (Jack Ulbra, 14/08/2026):
- usar o dataset do KIBA
- usar o MREDTA para gerar os embeddings dos fármacos e das proteínas do KIBA
- guardar os embeddings para usar depois
- fazer anotações sobre tudo o que fizer
- extra: um gráfico para visualizar os embeddings dos fármacos e outro das
  proteínas (cada item do dataset é um ponto no espaço do embedding), para
  mostrar visualmente como isso se comporta
- extra 2: pegar dois fármacos próximos, buscar informações sobre eles
  (PubChem ou DrugBank) e ver se têm características semelhantes; fazer algo
  parecido para as proteínas
- registrar o ambiente de execução: % de uso de CPU, RAM total usada, memória
  de vídeo (se houver) e armazenamento (inclusive quanto ocupam os embeddings)

> Os dois últimos itens estavam na mesma conversa, mas só foram copiados para
> cá em 15/10/2026.

---

## Fundamentos (seção de consulta, escrita em 15/10/2026)

> Esta seção não é diário. Ela junta, num lugar só, **o que é cada peça do
> projeto, por que foi escolhida, como funciona e como avaliamos o resultado**,
> para servir de base aos capítulos de fundamentação e metodologia do TCC.
> Números técnicos (camadas, parâmetros, dados de treino) foram conferidos nos
> arquivos de configuração dos modelos e nas páginas oficiais deles no Hugging
> Face, não escritos de memória. A seleção de ChemBERTa e ProtBERT foi feita em
> agosto, sem registro do motivo; as justificativas abaixo são as razões técnicas
> que sustentam essa escolha. **Se houve outro motivo (indicação do Jack, artigo
> do MREDTA etc.), acrescentar aqui.**

### F1. O problema em uma frase
Queremos que o computador preveja **o quanto um fármaco se liga a uma
proteína** (afinidade, em inglês *drug–target affinity*, DTA). Para isso, cada
fármaco e cada proteína precisam virar **números**, porque modelos de
aprendizado de máquina só trabalham com números. O **embedding** é essa
tradução.

### F2. O dataset: KIBA
- **O que é:** um conjunto de medidas de afinidade entre inibidores e
  **proteínas quinase** (Tang et al., 2014). O "KIBA score" combina três tipos
  de medida de laboratório (Ki, Kd e IC50) numa escala só.
- **Versão usada:** a do repositório do DeepDTA (Öztürk et al., 2018), a mesma
  usada por vários artigos de DTA (inclusive, segundo o README, pelo MREDTA).
  Isso garante que dá para comparar com a literatura.
- **Tamanho:** 2111 fármacos, 229 proteínas e uma matriz `Y` de 2111 × 229 com
  **118.254 afinidades medidas**. O resto (~76%) é vazio (NaN), porque nem
  todo par foi testado.
- **Arquivos:**
  - `ligands_can.txt`: ID ChEMBL → SMILES do fármaco;
  - `proteins.txt`: ID UniProt → sequência de aminoácidos;
  - `Y`: matriz de afinidade, em pickle (ver as precauções de segurança na
    entrada de 15/10).
- **Os dados de entrada são só texto:**
  - **SMILES** é a molécula escrita como texto. Por exemplo, `CC(=O)O` é o
    ácido acético: C = carbono, O = oxigênio, `=` = ligação dupla, parênteses =
    ramificação, números = fechamento de anéis.
  - **Sequência de proteína** é a cadeia de aminoácidos, uma letra por
    aminoácido (20 letras padrão). Por exemplo, `MKTAYIAKQR...`.
- **Limitação dos dados:** os SMILES do KIBA **não têm estereoquímica**
  (nenhum `@`, `/` ou `\`). Moléculas "espelhadas" viram o mesmo texto (ver
  15/10).

### F3. O que é um embedding
- É uma **lista fixa de números** (um vetor) que representa um item. Aqui,
  cada fármaco vira 768 números e cada proteína vira 1024.
- **Analogia:** é como dar um "endereço" para cada item num espaço com
  centenas de dimensões. A ideia central é que **itens parecidos recebem
  endereços próximos**.
- **Por que não usar o texto direto?** O modelo de previsão precisa de
  entradas do mesmo tamanho e com significado numérico. "Parecido" no texto
  (trocar uma letra) pode ser muito diferente na química, e vice-versa.
  Um bom embedding já traz esse conhecimento embutido.
- **De onde vem o "conhecimento":** de um modelo **pré-treinado** (F4), que já
  leu milhões de moléculas ou proteínas antes. Nós só usamos o que ele
  aprendeu; não treinamos nada nesta etapa.

### F4. Os modelos: ChemBERTa e ProtBERT

#### Como modelos desse tipo aprendem (pré-treino por "preencher lacunas")
Os dois são **Transformers** (Vaswani et al., 2017) da família **BERT**
(Devlin et al., 2019). O treino é feito assim: pega-se uma sequência, escondem-se
~15% dos pedaços (`[MASK]`) e o modelo tenta adivinhar o que foi escondido.
Isso se chama *masked language modeling*. Para acertar, ele precisa aprender
as "regras da linguagem": valência dos átomos e grupos funcionais, no caso das
moléculas; padrões de dobramento e domínios, no caso das proteínas. Ninguém
rotula nada, por isso dá para usar quantidades enormes de dados.

O mecanismo-chave é a **atenção**: cada pedaço da sequência "olha" para todos os
outros e decide quais são importantes para entender o seu contexto. Por isso o
vetor de cada pedaço, no fim, carrega informação da sequência inteira.

#### Ficha técnica (conferida nos `config.json` e nas páginas dos modelos)

| | **ChemBERTa** (`seyonec/ChemBERTa-zinc-base-v1`) | **ProtBERT** (`Rostlab/prot_bert`) |
|---|---|---|
| Lê | SMILES | sequência de aminoácidos |
| Arquitetura | RoBERTa (variante do BERT) | BERT |
| Camadas / cabeças de atenção | 6 / 12 | 30 / 16 |
| Tamanho do vetor (dimensão) | **768** | **1024** |
| Parâmetros | **44 milhões** | **420 milhões** |
| Vocabulário | 767 pedaços (BPE em nível de byte) | 30 (21 letras de aminoácido + tokens especiais) |
| Tamanho máximo aceito | 512 tokens | treinado com até 2048 aminoácidos |
| Dados de pré-treino | **100 mil SMILES** do ZINC, 5 épocas (página do modelo) | **UniRef100: 217 milhões de proteínas** (página do modelo) |
| Referência | Chithrananda, Grand & Ramsundar, 2020 | Elnaggar et al., 2021 (ProtTrans) |

#### Por que esses dois (justificativa técnica)
1. **São especialistas no tipo de dado.** Um modelo de texto comum não
   entenderia `CC(C)C1=NC2=...`; esses foram treinados exatamente nesse tipo
   de entrada.
2. **São pré-treinados.** Aproveitamos o que aprenderam em milhões de exemplos
   sem precisar de supercomputador. O KIBA, sozinho, é pequeno demais (2111
   fármacos, 229 proteínas) para aprender a "linguagem" do zero.
3. **Só precisam do que o KIBA tem:** texto (SMILES e sequência). Não exigem
   estrutura 3D, que nem sempre existe.
4. **São abertos, gratuitos e citados**, o que facilita reproduzir e justificar.
5. **Funcionam com as mesmas ferramentas** (Hugging Face Transformers), com o
   mesmo código para os dois.

#### Limitações dos modelos (para discutir no TCC)
- **ChemBERTa-zinc foi treinado com pouco dado** (100 mil moléculas, contra 217
  milhões de proteínas no ProtBERT). Existem versões maiores (ex.: ChemBERTa-2,
  MoLFormer) que poderiam ser testadas.
- **No ProtBERT há alternativas mais novas.** O próprio artigo do ProtTrans
  apresenta o ProtT5, e a Meta tem a família ESM-2. Ficam como comparação
  possível.
- **Os modelos foram usados "congelados"** (como extratores de características,
  sem ajuste fino). A página do ProtBERT avisa que ajuste fino pode dar
  resultados melhores em algumas tarefas.

### F5. Como o embedding é gerado, passo a passo (`generate_Embeddings.py`)

```
SMILES   ─► tokenizar ─► ChemBERTa ─► 1 vetor (768) por token  ─► média ─► 1 vetor de 768
Proteína ─► tokenizar ─► ProtBERT  ─► 1 vetor (1024) por token ─► média ─► 1 vetor de 1024
```

**Passo 1, tokenizar (quebrar em pedaços).**
- ChemBERTa: o SMILES é quebrado em pedaços aprendidos (BPE). Exemplo real com
  o Purvalanol A: `CC`, `(`, `C`, `)`, `C`, `(`, `CO`, `)`, `NC`, `1`, `=`, ...
- ProtBERT: **cada aminoácido é um token**. O código coloca espaço entre as
  letras (`MKT` → `M K T`), porque o modelo foi treinado assim, e troca as
  letras raras U, Z, O, B por X, seguindo a convenção do modelo
  (`preprocess_protein_sequence`).
- Os dois tokenizadores acrescentam um token de início e um de fim
  (`[CLS]`/`[SEP]` no ProtBERT, `<s>`/`</s>` no ChemBERTa).

**Passo 2, lotes e enchimento (batch e padding).** As sequências são
processadas em grupos de 16 (`BATCH_SIZE`). Dentro de um grupo, as menores são
completadas com tokens vazios (*padding*) até o tamanho da maior. Uma máscara
(`attention_mask`) marca o que é real (1) e o que é enchimento (0).

**Passo 3, truncamento (corte).** Sequências maiores que o limite são
cortadas: `MAX_LEN_DRUG = 128` e `MAX_LEN_PROTEIN = 1000` tokens, **contando
início e fim**. Na prática:
- **Proteínas:** o modelo vê só os **primeiros 998 aminoácidos**. 45 das 229
  foram cortadas, e em 10 delas o domínio quinase ficou inteiro de fora (ver
  15/10).
- **Fármacos:** **22 dos 2111** SMILES passam de 128 tokens e foram cortados
  (descoberto ao escrever esta seção, ver F9). O README dizia que 128 "sobra
  folga", o que não é verdade para as moléculas grandes.

**Passo 4, passar pelo modelo.** O modelo devolve a última camada oculta
(`last_hidden_state`): **um vetor para cada token**. Uma proteína de 500
aminoácidos vira 502 vetores de 1024 números.

**Passo 5, juntar num vetor só (*mean pooling*).** O código tira a **média dos
vetores de todos os tokens reais**, usando a máscara para ignorar o
enchimento. Sem a máscara, sequências curtas teriam a média "diluída" pelos
tokens vazios.
- Alternativa não testada: usar só o vetor do token inicial (`[CLS]`). A média
  costuma representar melhor a sequência toda, mas fica como teste de
  sensibilidade.
- Efeito colateral conhecido da média: os vetores ficam todos parecidos entre
  si (cosseno médio de ~0,9 entre quaisquer dois fármacos). É o que chamamos
  de **anisotropia** (ver F7).

**Passo 6, salvar.**
- `drug_embeddings.npy` (2111 × 768) e `protein_embeddings.npy` (229 × 1024),
  em `float32` (4 bytes por número).
- `drug_ids.json` / `protein_ids.json`: **qual linha é qual ID**. Esse arquivo
  liga cada embedding à matriz de afinidade; sem ele, os vetores não servem.
- Guardamos **um vetor por entidade, não por par**: 7,4 MB contra ~848 MB se
  salvássemos o par concatenado (ver 15/10).

**Detalhes de implementação que já deram problema (registrados no código):**
- ProtBERT carregado com `BertTokenizer`/`BertModel`, e não com `Auto...`: o
  `config.json` dele é antigo, sem o campo `model_type`, e a conversão
  automática do tokenizador era instável.
- `torch.no_grad()`: desliga o cálculo de gradientes, porque não estamos
  treinando. Economiza memória e tempo.
- O processo é **determinístico**: rodar de novo dá exatamente os mesmos
  números (testado em 15/10, diferença 0,0).

### F6. As bibliotecas e o papel de cada uma

**Geração dos embeddings**

| Biblioteca | Versão no venv | Para que serve aqui |
|---|---|---|
| PyTorch (`torch`) | 2.13.0 | O "motor" das redes neurais: executa os modelos |
| Transformers (Hugging Face) | 5.15.0 | Baixa e carrega ChemBERTa e ProtBERT com poucas linhas; tokenizadores |
| `tokenizers`, `safetensors` | 0.22.2, 0.8.0 | Dependências do Transformers (tokenização rápida, leitura dos pesos) |
| `sentencepiece`, `protobuf` | 0.2.2, 7.35.1 | Estão no requirements desde o começo, mas o código atual **não precisa** delas (o ProtBERT usa WordPiece via `BertTokenizer`). Mantidas por segurança |
| NumPy | 2.5.2 | Matrizes de números; formato `.npy` dos embeddings |
| tqdm | 4.70.0 | Barra de progresso no terminal |

**Análise e visualização**

| Biblioteca | Versão | Para que serve aqui |
|---|---|---|
| scikit-learn | 1.9.0 | PCA e t-SNE (`reduce_dimensionality.py`) |
| umap-learn | 0.5.12 | UMAP, o mapa 2D principal |
| matplotlib | 3.11.1 | Todos os gráficos |
| RDKit | 2026.3.6 | Química: lê o SMILES, calcula peso molecular, logP e anéis aromáticos, gera fingerprints e Tanimoto |
| SciPy | 1.18.0 | Correlações (Pearson, Spearman) |
| Biopython | 1.88 | Alinhamento de sequências de proteína (identidade) |
| psutil | 7.2.2 | Medir CPU e RAM durante a execução |

**Bases externas consultadas** (não são bibliotecas; são APIs web públicas):
- **PubChem**: identidade e propriedades das moléculas;
- **ChEMBL**: nomes e alvos com atividade medida;
- **UniProt**: família, domínios e função das proteínas.

### F7. Ferramentas de análise: o que cada uma mede

**Similaridade cosseno (a "distância" entre embeddings).** Mede o ângulo entre
dois vetores: 1 = mesma direção, 0 = sem relação. É a medida de proximidade
usada em todas as análises de vizinhos.
- **Cuidado (anisotropia):** como os vetores apontam todos mais ou menos na
  mesma direção, o cosseno médio entre dois itens *quaisquer* já é ~0,89
  (fármacos) e ~0,82 (proteínas). Então 0,98 não é "quase idêntico". O que
  vale é a **posição relativa** (quem é o vizinho de quem).

**Redução de dimensionalidade (para desenhar).** Não dá para desenhar 768
dimensões, então elas são "achatadas" para 2:
- **PCA:** achatamento linear, que mantém as direções de maior variação. Usado
  como pré-processamento (até 50 componentes) e para correlacionar com
  propriedades.
- **UMAP** (McInnes et al., 2018) e **t-SNE** (van der Maaten & Hinton, 2008):
  achatamentos não lineares que preservam **vizinhanças locais**. Usamos os
  dois para ver se a estrutura se repete.
- **Cuidado:** distâncias no mapa 2D **não são confiáveis**. Grupos e vizinhos
  locais são; a distância entre grupos distantes não é. Exemplo real: o par de
  proteínas mais próximo do dataset (AMPK α1/α2) aparece separado no UMAP. Por
  isso as análises numéricas usam sempre o espaço original.

**Medidas de "parecido de verdade" (referência externa ao embedding).**
- **Tanimoto com fingerprint de Morgan** (Rogers & Hahn, 2010): a molécula vira
  uma lista de 2048 "sim/não" (quais fragmentos ela tem, raio 2), e o Tanimoto
  é a fração de fragmentos em comum (1 = iguais; ~0,1 = sem relação). É o
  padrão da química medicinal para similaridade estrutural.
- **Identidade de sequência:** alinha duas proteínas (Needleman-Wunsch,
  BLOSUM62) e conta a fração de posições com a mesma letra. Acima de ~40%,
  em geral, as proteínas são da mesma família; perto de 15%, sem relação.
- **Correlação dos perfis de afinidade no KIBA:** para dois fármacos, compara
  as afinidades de cada um com as mesmas proteínas (linhas da matriz `Y`);
  para duas proteínas, as colunas. Correlação alta = "se ligam às mesmas
  coisas". É a medida mais ligada ao objetivo do TCC.
- **1-NN (vizinho mais próximo):** prevê a família de uma proteína copiando a
  família do seu vizinho mais próximo. Se acerta muito mais que o acaso, o
  embedding separa famílias.
- **Correlação de Spearman:** mede se duas grandezas crescem juntas (ex.:
  posição no PCA × peso molecular), sem exigir relação linear.

**Linha de base (sempre).** Todo número é comparado com o que o **acaso** daria:
pares aleatórios, rótulos embaralhados ou "chutar a classe mais comum". Sem essa
comparação, o número não diz nada. 57% só significa algo porque o acaso dá 16%.

### F8. Como sabemos se o embedding é bom (eficácia)
Embedding não tem "nota" própria. A avaliação é em três níveis:

**Nível 1: funciona tecnicamente?** (feito)
- Os formatos estão certos (2111 × 768; 229 × 1024), os IDs estão alinhados e
  a geração é reprodutível (bit a bit).
- Isso garante que nada quebrou, não que o embedding é útil.

**Nível 2: ele captura o que já sabemos? Avaliação "intrínseca"** (feito em
07/10 e 15/10)

| Pergunta | Resultado | Acaso | Onde |
|---|---|---|---|
| A principal direção do espaço dos fármacos (PC1) segue o tamanho da molécula? | Spearman −0,68 com o peso molecular | — | 07/10 |
| Os grupos isolados de fármacos no mapa são quimicamente distintos? | sim (glicosídeos polares, lipídios, estaurosporinas) | — | 07/10 |
| O vizinho de um fármaco tem estrutura parecida? | Tanimoto 0,52 | 0,12 | 15/10 |
| O vizinho de uma proteína é da mesma família? | 57% de acerto | 27% (classe mais comum), 16% (embaralhado) | 07/10 |
| O vizinho de uma proteína tem sequência parecida? | 22,9% de identidade | 15,1% | 15/10 |
| Fármacos vizinhos se ligam às mesmas proteínas no KIBA? | r = 0,70 | 0,14 | 15/10 |
| Proteínas vizinhas são alvo dos mesmos fármacos no KIBA? | r = 0,59 | 0,28 | 15/10 |
| Lendo as bases, os pares vizinhos são parecidos? | sim: Purvalanol A/B, Kenpaullone/Azakenpaullone, AMPK α1/α2, ROCK1/2, VEGFR1/2 | o par distante não tem nada em comum | 15/10 |

**Conclusão do nível 2:** o embedding tem informação real e interpretável,
bem acima do acaso, para fármacos e para proteínas. Também mostrou **onde
falha**: proteínas truncadas sem domínio quinase, SMILES truncados,
estereoisômeros idênticos e separação apenas parcial das famílias.

**Nível 3: ele ajuda a prever afinidade? Avaliação "extrínseca", o teste de
verdade** (ainda não feito)
1. Montar os pares (fármaco, proteína, afinidade) juntando os embeddings pelos IDs.
2. Treinar um modelo que recebe os dois vetores e prevê a afinidade (no
   começo pode ser simples, ex.: uma rede pequena sobre os vetores
   concatenados).
3. Avaliar em pares que o modelo **nunca viu**, com as métricas usuais do KIBA:
   - **MSE** (erro quadrático médio): o quanto o valor previsto erra, em média
     (menor = melhor);
   - **CI** (*concordance index*, Gönen & Heller, 2005): de cada dois pares, com
     que frequência o modelo acerta qual tem afinidade maior (0,5 = acaso;
     1 = perfeito).
4. Comparar com linhas de base: o DeepDTA reporta CI ≈ 0,86 no KIBA (conferir
   o valor exato no artigo) e variantes nossas (pooling `[CLS]`, domínio
   quinase recortado, limites de truncamento maiores).
5. Cuidado com o tipo de divisão treino/teste: separar pares ao acaso é mais
   fácil do que testar com **fármacos ou proteínas novos** (que o modelo nunca
   viu). Esse segundo cenário mostra se o embedding realmente generaliza.

**Só o nível 3 diz se o embedding é eficaz para o problema do TCC.** Até
agora mostramos que ele é **promissor e interpretável**, e encontramos
problemas que vale corrigir antes de treinar.

### F9. Limitações conhecidas e como corrigir

| Limitação | Tamanho do problema | Correção possível | Custo |
|---|---|---|---|
| **Proteínas truncadas** (limite de 998 aminoácidos) | 45 de 229; em 10, o domínio quinase ficou inteiro de fora; em 13, cortado | (a) subir o limite para ~2048, que o ProtBERT viu no treino: só 4 proteínas (> 2046 aa) continuariam cortadas; (b) recortar o domínio quinase pelas coordenadas do UniProt; (c) média de janelas deslizantes | (a) mais memória e tempo (a atenção cresce com o quadrado do tamanho); (b) e (c) mais código |
| **SMILES truncados** (limite de 126 tokens úteis) | **22 de 2111** fármacos, todos grandes (peso mediano 1089 Da); o pior (CHEMBL409397, 3741 Da, 502 tokens) teve só 25% lido; inclui suramina e ácido chebulágico. **Testado:** com limite 512, os vetores mudam pouco (cosseno mediano 0,988; o pior, 0,841) e os grupos do mapa não mudam | **subir `MAX_LEN_DRUG` para 512**, o máximo do ChemBERTa e suficiente para todos. Já gerado em `embeddings/teste_smiles_512/`; falta decidir se vira o oficial | baixo: ~1,5 min |
| Sem estereoquímica no SMILES | 32 grupos, 75 fármacos com embedding idêntico e afinidades diferentes | usar SMILES isomérico do ChEMBL/PubChem (o modelo pode não ter sido treinado com estereo) | médio |
| Mean pooling não comparado com `[CLS]` | desconhecido | gerar as duas versões e comparar nos níveis 2 e 3 | baixo |
| Modelos congelados, sem ajuste fino | desconhecido | ajuste fino na tarefa de DTA | alto |
| ChemBERTa pequeno (100 mil moléculas no pré-treino) | desconhecido | testar modelos químicos maiores | médio |

**Onde os SMILES truncados caem no mapa (verificado em 15/10):** os 22 estão
**todos fora da nuvem principal** do UMAP. **21 deles** caem num mesmo grupo de
66 fármacos, no **alto à direita** do mapa (peso mediano de 779 Da, contra 370
da nuvem principal). É a região que, em 07/10, foi descrita como "moléculas
grandes e polares, parecidas com glicosídeos". O outro truncado está num grupo
pequeno de 12 moléculas muito polares (logP mediano −6,5).
- Como os grupos foram identificados: DBSCAN sobre as coordenadas 2D do UMAP
  (`eps` 0,5 e 0,8 deram o mesmo resultado para os truncados). Os tamanhos dos
  grupos não batem exatamente com os de 07/10, porque lá a divisão foi feita a
  olho.
- **Ressalva:** corte e tamanho andam juntos (só moléculas grandes são
  cortadas). Para separar uma coisa da outra, gerei os embeddings de novo com
  limite de 512 (`teste_limite_smiles.py`, entrada de 15/10, seção 3c).
  **Resultado: o grupo se isola por ser de moléculas grandes, não por causa do
  corte.** Sem corte, os 22 continuam fora da nuvem principal, e moléculas
  grandes que nunca foram cortadas ficam nos mesmos grupos.

### F10. Glossário rápido
- **Afinidade (DTA):** o quão forte um fármaco se liga a uma proteína.
- **Quinase:** família de proteínas que transferem fosfato; alvos comuns de
  remédios contra câncer. O KIBA é todo de quinases.
- **Domínio quinase:** a parte da proteína que faz a reação, onde a maioria
  dos inibidores se liga.
- **SMILES:** molécula escrita como texto.
- **Token:** pedaço de texto que o modelo lê (um aminoácido, um fragmento de SMILES).
- **Embedding:** vetor de números que representa um item.
- **Pré-treino:** fase em que o modelo aprende a "linguagem" com muitos dados sem rótulo.
- **Ajuste fino (*fine-tuning*):** continuar treinando o modelo numa tarefa específica.
- **Pooling:** juntar os vetores de vários tokens num vetor só.
- **Padding / attention mask:** enchimento para igualar tamanhos / marcação do que é real.
- **Truncamento:** cortar sequências maiores que o limite.
- **Cosseno:** medida de proximidade entre vetores.
- **Anisotropia:** todos os vetores apontando para direções parecidas.
- **PCA / UMAP / t-SNE:** formas de resumir muitas dimensões em poucas (para desenhar).
- **Tanimoto:** similaridade entre moléculas pelos fragmentos em comum.
- **Identidade de sequência:** % de letras iguais entre duas proteínas alinhadas.
- **Parálogos:** proteínas "irmãs" que vieram da duplicação de um mesmo gene.
- **Linha de base:** o resultado do acaso, usado como comparação.
- **MSE / CI:** métricas de erro / de ordenação usadas para avaliar a previsão de afinidade.

### F11. Referências citadas nesta seção
- Tang J. et al. (2014). *Making sense of large-scale kinase inhibitor
  bioactivity data sets: a comparative and integrative analysis.* J. Chem.
  Inf. Model. (KIBA)
- Öztürk H., Özgür A., Ozkirimli E. (2018). *DeepDTA: deep drug–target binding
  affinity prediction.* Bioinformatics.
- Vaswani A. et al. (2017). *Attention is all you need.* NeurIPS. (Transformer)
- Devlin J. et al. (2019). *BERT: pre-training of deep bidirectional
  transformers for language understanding.* NAACL.
- Liu Y. et al. (2019). *RoBERTa: a robustly optimized BERT pretraining approach.* arXiv.
- Chithrananda S., Grand G., Ramsundar B. (2020). *ChemBERTa: large-scale
  self-supervised pretraining for molecular property prediction.* arXiv:2010.09885.
- Elnaggar A. et al. (2021). *ProtTrans: towards cracking the language of
  life's code through self-supervised deep learning and high performance
  computing.* IEEE TPAMI (preprint bioRxiv 2020, doi 10.1101/2020.07.12.199554).
- McInnes L., Healy J., Melville J. (2018). *UMAP: uniform manifold
  approximation and projection for dimension reduction.* arXiv.
- van der Maaten L., Hinton G. (2008). *Visualizing data using t-SNE.* JMLR.
- Kobak D., Berens P. (2019). *The art of using t-SNE for single-cell
  transcriptomics.* Nature Communications.
- Rogers D., Hahn M. (2010). *Extended-connectivity fingerprints.* J. Chem.
  Inf. Model. (fingerprint de Morgan/ECFP)
- Gönen M., Heller G. (2005). *Concordance probability and discriminatory
  power in proportional hazards regression.* Biometrika. (CI)
- Manning G. et al. (2002). *The protein kinase complement of the human
  genome.* Science. (grupos de quinase)

> Conferir os dados bibliográficos completos (volume, páginas) antes de usar
> no texto final. Aqui estão autores, ano, título e veículo.


---

## Antes deste diário (reconstruído a partir do git e dos arquivos)

> Estas entradas foram escritas depois, olhando os commits `d03f1a5` e
> `8f45b0f` e os arquivos gerados em `embeddings/` (datados de 18/08/2026).

### Geração dos embeddings — `generate_Embeddings.py` (commit `d03f1a5`)
- **Dados:** `ligands_can.txt` e `proteins.txt` do repositório do DeepDTA
  (`hkmztrk/DeepDTA/data/kiba`), salvos em `kiba_raw/`.
  2111 fármacos (IDs ChEMBL → SMILES canônico) e 229 proteínas
  (IDs UniProt → sequência de aminoácidos).
- **Modelos:** ChemBERTa (`seyonec/ChemBERTa-zinc-base-v1`) para os SMILES
  e ProtBERT (`Rostlab/prot_bert`) para as sequências.
- **Pooling:** média da última camada oculta, ponderada pela attention mask
  (ignora o padding), em vez do token `[CLS]`.
- **Pré-processamento do ProtBERT:** espaço entre os aminoácidos, e U/Z/O/B → X.
- **Truncamento:** SMILES com max_len 128 e proteínas com 1000 tokens.
- **Dificuldades registradas no código:**
  - O `AutoTokenizer` do ProtBERT tentava converter o vocabulário via
    sentencepiece e era instável no Colab. Solução: usar `BertTokenizer`
    direto, já que o vocabulário é WordPiece.
  - O `config.json` do `Rostlab/prot_bert` é antigo e não tem o campo
    `model_type`, então o `AutoModel` não sabe qual arquitetura carregar.
    Solução: usar `BertModel` explicitamente.
- **Saída:** `embeddings/drug_embeddings.npy` (2111 × 768),
  `embeddings/protein_embeddings.npy` (229 × 1024), arquivos de IDs
  (índice → ID do KIBA) e os textos originais em JSON.

### Redução de dimensionalidade — `reduce_dimensionality.py` (commit `8f45b0f`)
- PCA (até 50 componentes) → UMAP 2D e t-SNE 2D, separadamente para
  fármacos e proteínas.
- Hiperparâmetros menores para as proteínas, porque são só 229 amostras:
  UMAP com `n_neighbors` 10 em vez de 15 e t-SNE com `perplexity` 20 em vez de 30.
- Gráficos em `embeddings/reduced/`. Todos os pontos têm a mesma cor, então
  dá para ver os grupos, mas não o que eles significam.

### Revisão do que estava feito (05/10/2026)
- Tudo da lista do Jack já tinha versão. Pendências encontradas:
  1. Confirmar se ChemBERTa + ProtBERT corresponde ao que o Jack chama de
     "usar o MREDTA". A Nicole decidiu deixar esse ponto de lado.
  2. Os gráficos estão sem cor, ou seja, sem nenhuma propriedade associada.
  3. Falta o número de proteínas truncadas.
  4. O README cita `generate_kiba_embeddings.py`, mas o arquivo se chama
     `generate_Embeddings.py`.
  5. `embeddings/` está no `.gitignore`, então os embeddings existem só localmente.
  6. O `.gitignore` lista `.venv/`, mas a pasta se chama `venv/`.

---

## 07/10/2026 — Colorir os gráficos por propriedades (pendência 2)

**Objetivo:** pintar cada ponto dos gráficos UMAP e t-SNE por uma propriedade
conhecida, para ver se a organização do embedding reflete algo interpretável
(química dos fármacos e família das proteínas).

### Preparação
- Instalei o RDKit no venv (`venv/bin/pip install rdkit`, versão 2026.3.6) para
  calcular as propriedades dos fármacos a partir do SMILES. Adicionado ao
  `requirements.txt`.
- Testei a API REST do UniProt
  (`https://rest.uniprot.org/uniprotkb/search?...&fields=accession,protein_families&format=tsv`).
  Ela respondeu e trouxe a família de **todas as 229 proteínas**, sem nenhuma faltando.
- **Fato descoberto:** 44 das 229 proteínas têm mais de 1000 resíduos (o tamanho
  vai de 215 a 4128), então foram **truncadas** na hora de gerar o embedding
  (pendência 3 resolvida).
  **[Corrigido em 15/10]** O número certo é **45**: o `max_length=1000` inclui
  os tokens `[CLS]` e `[SEP]`, então o ProtBERT vê 998 resíduos, e a MERTK
  (999 aa) também foi cortada (perdeu 1 resíduo). Ver a entrada de 15/10.
- O KIBA é um dataset de quinases, mas nem toda proteína é uma quinase
  catalítica. Pelo UniProt, existem subunidades reguladoras (subunidades beta e
  gama da AMPK, subunidade beta da CK2, ativador da CDK5), quinases de lipídio
  (família PI3/PI4K) e a PDK/BCKDK.

### Implementação — `color_embeddings.py`
- **Não recalcula UMAP nem t-SNE.** Reaproveita as coordenadas salvas em
  `embeddings/reduced/{entity}_{umap,tsne}.npy` e importa `load_embeddings()`
  de `reduce_dimensionality.py`, para garantir a mesma ordem de linhas dos IDs.
  Assim os gráficos coloridos são exatamente os mesmos mapas já gerados,
  só que pintados.
- **Fármacos:** com o RDKit, calcula o peso molecular (`Descriptors.MolWt`),
  o logP (`Crippen.MolLogP`) e o número de anéis aromáticos. Os 2111 SMILES
  foram lidos sem erro.
- **Proteínas:** calcula o tamanho da sequência, uma marcação de "truncada"
  (> 1000 resíduos) e o grupo de quinase, derivado do texto `protein_families`
  do UniProt. O texto completo fica em cache em `kiba_raw/protein_families.json`,
  e o script só acessa a rede se o cache faltar. Os grupos seguem a
  classificação de Manning et al. (2002): TK, TKL, STE, CK1, AGC, CAMK, CMGC,
  "Outras Ser/Thr" (NEK, Aurora, Polo, IKK, CK2, WEE1…) e
  "Fora da superfamília PK" (PI3K/PI4K, subunidades da AMPK e da CK2,
  ativador da CDK5, PDK/BCKDK).
- As propriedades ficam salvas em `embeddings/drug_properties.csv` (2111 linhas)
  e `embeddings/protein_properties.csv` (229 linhas), na mesma ordem dos `.npy`.
- **Escolhas de visualização** (seguindo boas práticas de dataviz):
  - Para propriedades contínuas, uma rampa sequencial de um único matiz
    (azul claro → escuro), sem arco-íris, com UMAP e t-SNE lado a lado
    e uma colorbar compartilhada.
  - O grupo de quinase tem 9 categorias. Num scatter com 9 cores, várias
    ficariam indistinguíveis, inclusive para daltônicos. Por isso usei
    **small multiples**: um painel por grupo, com o grupo em azul e o
    restante em cinza.
  - Os pontos são desenhados em ordem aleatória (com seed fixa), para que
    nenhum valor fique sempre por cima.
  - **Desvio do plano:** em vez de um PNG por método e propriedade, gerei
    um painel com UMAP e t-SNE lado a lado para cada propriedade. Fica mais
    fácil comparar os dois métodos.

### Dificuldades
- **Outliers de peso molecular.** Na primeira versão, a escala de cor ia de
  150 a 3741 Da. Como só 21 fármacos passam de 1000 Da (a mediana é 378 Da),
  quase todos os pontos ficaram no mesmo azul-claro. **Solução:** limitar a
  escala de cor aos percentis 1–99, com setas na colorbar ("extend") indicando
  que existem valores além dos limites. Isso foi aplicado a todas as
  propriedades contínuas.
- **Ticks da escala log.** No tamanho de sequência, a colorbar mostrava
  `4×10³`. Troquei por ticks fixos (500, 1000, 2000) em notação comum.
- **CSV com `431.0`.** O tamanho da sequência saía como float. Corrigido
  para inteiro.

### Saídas (`embeddings/reduced/colored/`)
- `drug_mol_weight.png`, `drug_logp.png`, `drug_aromatic_rings.png`
- `protein_seq_length.png`, `protein_truncated.png`
- `protein_kinase_group_umap.png`, `protein_kinase_group_tsne.png`

### Observações e resultados
Além de olhar os gráficos, medi algumas coisas para não depender só da
impressão visual. As correlações são de Spearman, calculadas sobre os
componentes do PCA. O kNN foi feito com validação cruzada de 5 folds no
embedding original, com distância cosseno.

**Fármacos (ChemBERTa):**
- O espaço se organiza fortemente por **tamanho da molécula**. O PC1 tem
  correlação de −0,68 com o peso molecular. Nos gráficos, há um gradiente
  claro de peso molecular de um lado ao outro da nuvem principal, tanto no
  UMAP quanto no t-SNE.
- Os PCs 2 e 3 se correlacionam com o número de anéis aromáticos
  (0,49 e 0,63) e, mais fracamente, com o logP.
- Os **grupos isolados** do UMAP são quimicamente distintos:
  - Os dois grupos isolados no alto à direita (104 e 38 fármacos) têm
    moléculas grandes (mediana de 609 Da) e **polares** (logP mediano entre
    −0,7 e −0,1). Parecem produtos naturais ou glicosídeos, como
    indolocarbazóis com açúcar e policetídeos.
  - O canto superior esquerdo (11 fármacos) reúne moléculas lipídicas de
    cadeia longa, sem anéis aromáticos (ex.: análogos de esfingosina e
    de fosfolipídio).
  - O grupo à direita, no meio (76 fármacos), tem moléculas grandes e
    lipofílicas (mediana de 560 Da, logP 4,5), com vários sistemas de anéis
    (ex.: análogos de estaurosporina).
- **Conclusão:** o ChemBERTa capta propriedades físico-químicas globais
  (tamanho, aromaticidade, polaridade), e os outliers do mapa são classes
  químicas "atípicas" em relação aos inibidores de quinase típicos.

**Proteínas (ProtBERT):**
- O **tamanho da sequência** também domina. O PC1 tem correlação de 0,44 com
  o tamanho (p < 1e-11). O grupo isolado no canto do UMAP tem 6 proteínas
  longas: mTOR e DNA-PK (família PI3K, com 2549 e 4128 resíduos), LRRK2 (2527),
  ROS1 (2347), ALK (1620) e PASK (1323).
  **[Corrigido em 15/10]** A versão original desta nota dizia "receptores de
  insulina e de IGF1 (2347 e 1620) e TRPM7 (1323)". Os tamanhos estavam certos,
  mas os nomes não: conferindo os IDs no UniProt, 2347 aa é ROS1 (P08922),
  1620 é ALK (Q9UM73) e 1323 é PASK (Q96RG2). Também não são exatamente "as 6
  mais longas" (CDC42BPA, com 1732, fica fora do grupo). O que as 6 têm em
  comum é outra coisa: **o domínio quinase de todas fica inteiro depois do
  resíduo 998**, ou seja, fora do trecho que o ProtBERT viu (ver 15/10).
- A **família de quinase aparece, mas fraca.** Um vizinho mais próximo (1-NN)
  acerta o grupo de quinase **57%** das vezes. A linha de base da classe
  majoritária é 27%, e com rótulos embaralhados o acerto é 16%. Ou seja,
  existe sinal de família no embedding, mas ele não separa os grupos de forma
  limpa. No gráfico, CK1 fica bem agrupado, CMGC e AGC aparecem parcialmente
  concentrados, e TK (o maior grupo, 62 proteínas) se espalha pelo mapa todo.
- Ao repetir o 1-NN só com as proteínas **não truncadas**, o acerto continua
  em 56%. Portanto, o truncamento não parece ser o que atrapalha a separação
  por família.
- Uma hipótese para o TCC: o mean pooling sobre a sequência inteira mistura
  o domínio quinase (que define a família) com o resto da proteína (domínios
  regulatórios, transmembrana etc.). Um teste possível seria gerar o
  embedding só do domínio quinase, ou usar o pooling por `[CLS]`, e comparar.

### Arquivos alterados ou criados nesta etapa
- novo: `color_embeddings.py`, `NOTAS.md`
- alterados: `README.md` (nova seção), `requirements.txt` (`rdkit`)
- gerados (fora do git): `embeddings/*_properties.csv`,
  `embeddings/reduced/colored/*.png`, `kiba_raw/protein_families.json`

---

## 15/10/2026 — Pendências, extra 2 (vizinhos próximos) e ambiente de execução

**Contexto:** ao revisar o que faltava, vi que a lista de tarefas no topo deste
arquivo não tinha dois pedidos do Jack: o extra 2 e o registro do ambiente de
execução. A lista foi atualizada. Nesta etapa fiz:
1. correções pequenas de pendências da revisão de 05/10;
2. o extra 2 (fármacos e proteínas vizinhos, com busca em bases externas);
3. a medição do ambiente de execução (próxima seção).

### 1. Correções pequenas
- **Pendência 4 (resolvida):** o README e o docstring do script citavam
  `generate_kiba_embeddings.py`. Agora citam o nome real,
  `generate_Embeddings.py`.
- **Pendência 6 (resolvida):** `.gitignore` agora ignora `venv/` e
  `__pycache__/` (antes só tinha `.venv/`).
- **Pendência 5 (continua aberta):** `embeddings/` segue fora do git, ou seja,
  os embeddings só existem nesta máquina. Falta decidir onde guardar uma cópia
  (Drive, release do GitHub, Git LFS...). Eles ocupam ~7 MB.
- **Pendência 1 (continua aberta):** confirmar com o Jack o que ele quer dizer
  com "usar o MREDTA".
- `get-docker.sh` (instalador oficial do Docker) está solto na pasta e não faz
  parte do TCC. Não mexi nele.
- Instalei no venv `psutil` 7.2.2 (medir CPU/RAM) e `biopython` 1.88
  (alinhar sequências de proteínas). Adicionados ao `requirements.txt`.

### 2. Extra 2 — itens próximos no embedding têm características semelhantes?

**Script:** `analise_vizinhos.py`. **Saídas:** `resultados/vizinhos_farmacos.json`,
`resultados/vizinhos_proteinas.json` e `resultados/vizinhos_umap.png`. O cache
das consultas fica em `kiba_raw/vizinhos_cache/` e `kiba_raw/chembl_names.json`.
Com o cache, a análise roda sem internet; demora ~2–3 min, quase todo esse
tempo nos alinhamentos de proteínas longas.

#### Como foi feito (método)
- **"Próximo" = similaridade cosseno no embedding original** (768d ChemBERTa /
  1024d ProtBERT), e **não** a distância no mapa UMAP/t-SNE. O mapa 2D distorce
  distâncias: o par de proteínas mais próximo de todo o dataset (AMPK α1/α2)
  aparece visivelmente separado no UMAP (ver `vizinhos_umap.png`).
- **Os pares foram escolhidos por regras fixas, escritas no topo do script**,
  para não parecer escolha a dedo:
  - fármacos: (1) o par mais próximo com SMILES diferentes; (2) pares de
    *vizinhos mútuos* (cada um é o vizinho nº 1 do outro, entre os 2111) em que
    os dois têm nome no ChEMBL; (3) contraste: o par **menos** similar entre os
    fármacos com nome;
  - proteínas: (1) os 3 pares mais próximos; (2) o par mais próximo com grupos
    de quinase **diferentes** (contraexemplo); (3) contraste: o par menos similar.
- **Por que exigir nome:** a maioria dos fármacos do KIBA é composto de triagem
  sem nome (só ID ChEMBL), com pouca informação além de estrutura e ensaios.
  Consultei a API do ChEMBL em lote para os 2111 IDs: 2099 foram encontrados,
  **133 têm nome** e só 11 são medicamentos aprovados (fase 4).
- **Fontes consultadas:**
  - **PubChem** (API PUG REST): CID a partir do ID ChEMBL, fórmula, peso,
    XLogP, TPSA, doadores/aceptores de H e descrição (que costuma vir do ChEBI).
  - **ChEMBL**: alvos humanos com atividade relevante, pChEMBL ≥ 6 (≤ 1 µM).
    Usei o ChEMBL porque o PubChem não resume bem os alvos de compostos de
    pesquisa, e o DrugBank só cobre bem medicamentos e exige cadastro para usar
    a API.
  - **UniProt** (para as proteínas): nome, gene, família, domínios e função.
- **Três medidas objetivas, além do texto das bases:**
  - fármacos: **similaridade de Tanimoto** (fingerprint de Morgan, raio 2, 2048
    bits; 1 = estrutura igual, ~0,1 = sem relação);
  - proteínas: **identidade de sequência** (alinhamento global BLOSUM62,
    padrões do EMBOSS needle; identidade = posições idênticas / comprimento do
    alinhamento);
  - ambos: **correlação entre os perfis de afinidade no próprio KIBA**. Isso
    responde "os dois se ligam às mesmas coisas?" com os dados do próprio TCC.
    Para um fármaco, o perfil é a linha dele na matriz `Y` (afinidade com as
    229 proteínas); para uma proteína, é a coluna. A correlação de Pearson usa
    só as posições medidas para os dois, com no mínimo 10 medidas em comum.

#### Dificuldades e decisões
- **Matriz `Y` do KIBA vem em pickle.** No repositório do DeepDTA, a matriz de
  afinidade (2111 × 229, NaN = não medido; 118.254 valores) é um arquivo
  pickle. Abrir pickle de fonte externa pode executar código arbitrário. Por
  isso: (a) inspecionei os opcodes com `pickletools` antes de abrir, e ele só
  referencia `numpy._reconstruct`, `numpy.ndarray` e `numpy.dtype`; (b) o script
  usa um unpickler que **só aceita essas três classes**; (c) salvei o resultado
  em `kiba_raw/Y.npy`, um formato que não executa código. A ordem das linhas e
  colunas é a mesma de `ligands_can.txt` / `proteins.txt`, que é a mesma dos
  embeddings.
- **Correlação NaN.** Os valores do KIBA são arredondados em 0,1 e se
  concentram entre 11 e 12. Quando dois itens têm poucas medidas em comum, um
  dos perfis pode ser constante, e a correlação não existe. Esses casos agora
  são descartados (retornam `null`).
- **Métrica de identidade errada na 1ª versão.** Eu dividia as posições
  idênticas pelo tamanho da sequência *menor*. Com isso, o par de contraste
  (MAPK9, 424 aa, × DNA-PK, 4128 aa) saiu com 45% de identidade, o que é
  absurdo: o alinhamento espalha a sequência curta pela longa e pesca resíduos
  iguais isolados. Troquei pela definição do EMBOSS (divide pelo comprimento
  do alinhamento), e o mesmo par passou para 4,6%.
- **A análise rodou ao mesmo tempo que a medição do ambiente** (seção 3). Ela
  usa 1 núcleo por ~3 min, o que pode ter atrasado um pouco 1–2 lotes do
  ProtBERT na medição.

#### Achado extra: fármacos com SMILES idênticos têm embeddings idênticos
- Os 2111 fármacos têm só **2068 SMILES distintos**. São 32 grupos de
  duplicados, que envolvem 75 fármacos (o maior grupo tem 8, isômeros de um
  indolocarbazol glicosilado).
- **Causa:** os SMILES do KIBA (`ligands_can.txt`) **não têm estereoquímica**
  (nenhum `@`, `/` ou `\`). Estereoisômeros, como os enantiômeros CHEMBL206955
  e CHEMBL382638 (que no ChEMBL diferem só em `[C@@H]`/`[C@H]`), viram a mesma
  string e, portanto, recebem **o mesmo embedding** (cosseno ≥ 0,999999).
- **Por que importa para o TCC:** as afinidades desses "gêmeos" no KIBA não são
  iguais. A maior diferença por par tem mediana de 0,64 e chega a 2,78, quando o
  desvio padrão geral do KIBA é 0,84. Qualquer modelo que use só esse SMILES
  terá um erro que não dá para eliminar nesses casos. Vale citar como limitação.

#### Visão geral (todos os itens, não só os pares escolhidos)

| | Fármacos (ChemBERTa) | Proteínas (ProtBERT) |
|---|---|---|
| Cosseno médio entre todos os pares | 0,894 | 0,821 |
| Tanimoto médio: vizinho mais próximo × pares aleatórios | **0,52 × 0,12** | — |
| Identidade mediana: vizinho mais próximo × 200 pares aleatórios | — | **22,9% × 15,1%** |
| Correlação mediana dos perfis no KIBA: vizinho mais próximo × aleatórios | **0,70 × 0,14** | **0,59 × 0,28** |

- **O espaço é "anisotrópico":** o cosseno médio entre *todos* os pares é
  ~0,9, ou seja, todos os vetores apontam mais ou menos para a mesma direção
  (comportamento conhecido do mean pooling de modelos BERT). Um cosseno de
  0,98 parece altíssimo, mas, para fármacos, é só "bem próximo". O que
  importa é a **posição relativa** (quem é o vizinho de quem), não o valor
  absoluto.
- Em análises exploratórias (fora do script): a correlação de Spearman entre
  cosseno e Tanimoto, em 20 mil pares aleatórios, é 0,41. O teto do Tanimoto
  do vizinho mais próximo (escolhendo o vizinho pelo próprio Tanimoto) é 0,67;
  o embedding chega a 0,52. Ou seja, ele recupera boa parte da semelhança
  estrutural, mas não toda.
- Dos 2111 fármacos, 978 têm vizinho mútuo; das 229 proteínas, 94.

#### Fármacos — pares analisados

**(1) Par mais próximo do dataset: CHEMBL1974254 × CHEMBL1982466**
(cosseno 0,99998; vizinhos mútuos; Tanimoto 0,79)
- PubChem CIDs 49830362 e 49830351. Mesmo esqueleto: ureia de
  4-amino-7-(1-metilpirazol-4-il)tieno[3,2-c]piridina. A única diferença é o
  substituinte no anel da ureia: **etoxila × metila**. Peso 484,6 × 454,5;
  XLogP 4 nos dois.
- ChEMBL: os dois são **inibidores multi-tirosina-quinase** com quase os mesmos
  alvos principais: VEGFR1 (pChEMBL 9,6 e 9,2), ABL1, LCK/LYN/BLK/FYN, CSF1R,
  KIT, AXL. Cada um tem 37 alvos com pChEMBL ≥ 6.
- KIBA: perfis de afinidade com **r = 0,87** em 112 proteínas medidas para os dois.
- **Leitura:** é uma série química de análogos, provavelmente do mesmo
  trabalho de química medicinal. São próximos na estrutura, nos alvos e no
  KIBA.

**(2) Purvalanol A (CHEMBL23327) × Purvalanol B (CHEMBL23254)**
(cosseno 0,98613; vizinhos mútuos entre os 2111; Tanimoto 0,71)
- PubChem CIDs 456214 e 448991. As duas são **purinas 2,6,9-trissubstituídas**
  com o mesmo amino-álcool (R)-valinol em C2 e isopropila em N9. A diferença:
  o Purvalanol B tem um **ácido carboxílico** no anel anilina (3-cloroanilina
  no A × ácido 2-cloro-4-aminobenzoico no B). Por isso o B é mais pesado (432,9
  × 388,9) e mais polar (TPSA 125 × 87,9).
- ChEMBL: os dois são **inibidores de CDK**: CDK1/ciclina B, CDK2/ciclina A e
  E, CDK5/p25, com pChEMBL ~8,2–8,4 (≈ 5 nM). A descrição do ChEBI no PubChem
  classifica o B como "protein kinase inhibitor".
- Literatura (conhecimento geral, não tirado das APIs): os purvalanóis vêm de
  bibliotecas de purinas derivadas da olomoucina (Gray et al., *Science*,
  1998). O ácido do Purvalanol B reduz a permeabilidade celular, então o A é o
  mais usado em células.
- KIBA: **r = 0,91**, mas só com 17 proteínas em comum.
- **Leitura:** vizinhos no embedding com o mesmo mecanismo (inibição de CDK) e
  o mesmo perfil no KIBA. O embedding "não liga" para a diferença do grupo
  ácido, que muda a farmacocinética mas não o alvo.

**(3) Kenpaullone (CHEMBL296586) × Azakenpaullone (CHEMBL336961)**
(cosseno 0,98735; vizinhos mútuos entre os 2111; Tanimoto 0,67)
- PubChem CIDs 3820 e 6538897. As duas são **paullonas** (indolobenzazepinona
  com bromo na posição 9). A azakenpaullone troca **um CH do anel benzênico
  por N** (anel piridínico). Peso quase igual (327,2 × 328,2); a aza é um pouco
  mais polar (XLogP 3,3 × 2,2).
- PubChem/ChEBI: a kenpaullone é descrita como "inibidor ATP-competitivo de
  CDKs e GSK3β"; a 1-azakenpaullone, como "inibidor de tau-proteína quinase
  (GSK-3) e ativador da via Wnt".
- ChEMBL: os dois têm **GSK-3β e GSK-3α** como alvos principais (pChEMBL
  8,1–8,4). A diferença está na seletividade: a kenpaullone também pega CDKs
  (CDK2 7,0; CDK9 7,2), e a aza bem menos (CDK2 6,3). Isso bate com a
  literatura, que trata a 1-azakenpaullone como a versão *seletiva* para GSK-3.
- KIBA: **r = 0,83** em 80 proteínas em comum.
- **Leitura:** mesma família química, mesmo alvo principal e perfis
  parecidos. O embedding junta as duas, mas uma diferença fina de
  seletividade (CDK) não é algo que dê para ver só pela proximidade.

**Todos os pares de vizinhos mútuos com nome (regra 2), para registro:**

| Par | Cosseno | Tanimoto | r no KIBA (n) |
|---|---|---|---|
| Altenusin × Desmethylaltenusin | 0,99295 | 0,71 | 0,79 (23) |
| Kenpaullone × Azakenpaullone | 0,98735 | 0,67 | 0,83 (80) |
| Purvalanol A × Purvalanol B | 0,98613 | 0,71 | 0,91 (17) |
| Norlichexanthone × Quercetin | 0,97863 | 0,48 | — (3) |
| Cyclapolin 1 × Cyclapolin 9 | 0,92374 | 0,69 | 1,00 (12) |

Altenusin e norlichexanthone/quercetina são produtos naturais polifenólicos.
Não aprofundei esses pares porque têm menos literatura e poucas medidas no
KIBA. Os dados brutos de todos estão no JSON.

**(4) Contraste — Edelfosine (CHEMBL28509) × Olomoucine (CHEMBL280074)**
(cosseno 0,293; o par menos similar entre os 133 com nome; Tanimoto 0,025)
- Edelfosine: **éter lipídico** (alquil-lisofosfolipídio com cadeia C18 e
  fosfocolina), XLogP 7,6, antitumoral que age em membrana. Ela está no grupo
  de "moléculas lipídicas de cadeia longa" já visto em 07/10.
- Olomoucine: **purina pequena, inibidora de CDK** (peso 298, XLogP 1,5), a
  "mãe" dos purvalanóis.
- Nenhuma medida em comum no KIBA.
- **Leitura:** distantes no embedding e sem nada em comum: classe química,
  tamanho, polaridade e mecanismo são todos diferentes.

#### Proteínas — pares analisados

**(1) AMPK α2 (PRKAA2, P54646) × AMPK α1 (PRKAA1, Q13131)** — o par mais
próximo do dataset (cosseno 0,99590; vizinhos mútuos)
- UniProt: as duas são **subunidades catalíticas α da AMPK**, o sensor de
  energia da célula. Mesma família (CAMK, subfamília SNF1), mesmo tamanho (552
  × 559 aa) e domínio quinase na mesma posição. A descrição de função no
  UniProt é praticamente o mesmo texto.
- Identidade de sequência: **74,9%** (são parálogos).
- KIBA: **r = 0,995** em 58 fármacos medidos para as duas, ou seja, os
  inibidores se ligam a elas de forma quase idêntica.

**(2) ROCK2 (O75116) × ROCK1 (Q13464)** — 2º par mais próximo (cosseno 0,99586)
- UniProt: **Rho-quinases 1 e 2**, que regulam o citoesqueleto de actina (família
  AGC). A **arquitetura de domínios é idêntica e na mesma ordem**: quinase,
  AGC C-terminal, REM-1, RhoBD, PH.
- Identidade: **64,6%**. KIBA: **r = 0,886** em 742 fármacos em comum.
- As duas têm mais de 998 aa e foram truncadas, mas o domínio quinase (até o
  resíduo ~354) ficou inteiro no trecho visto.

**(3) VEGFR1 (FLT1, P17948) × VEGFR2 (KDR, P35968)** — 3º par (cosseno 0,99419)
- UniProt: os dois são **receptores de VEGF** (tirosina-quinases, subfamília
  CSF-1/PDGF), com a mesma arquitetura: 7 domínios Ig extracelulares +
  domínio quinase. Função: angiogênese.
- Identidade: **44,0%**. KIBA: **r = 0,756** em 797 fármacos em comum.
- O domínio quinase (resíduos ~830–1160) foi **cortado no meio** pelo
  truncamento. Mesmo assim os dois ficaram próximos, provavelmente pela
  semelhança dos 7 domínios Ig.

**(4) Contraexemplo — DNA-PK (PRKDC, P78527) × LRRK2 (Q5S007)** — o par mais
próximo com grupos de quinase diferentes (cosseno 0,99337; LRRK2 é o 2º
vizinho da DNA-PK, e a DNA-PK é o 1º da LRRK2)
- UniProt: a DNA-PK é da família **PI3/PI4K** (reparo de DNA; 4128 aa). A
  LRRK2 é uma **TKL** com domínios Roc/COR (GTPase), ligada a Parkinson (2527
  aa). Funções e famílias são diferentes.
- Identidade: **15,8%** (nível de pares aleatórios). KIBA: só 1 fármaco em comum.
- **Por que ficaram tão próximas:** o domínio catalítico das duas fica **muito
  depois do resíduo 998** (na DNA-PK começa no 3722; na LRRK2, no 1879).
  O ProtBERT só viu os primeiros 998 resíduos, então **o embedding dessas
  proteínas não contém o domínio quinase**. O que sobra é a região N-terminal.
  Hipótese (não verificada): nas duas, essa região é formada por repetições em
  hélice α (HEAT na DNA-PK; armadillo/anquirina na LRRK2), o que explicaria a
  semelhança.

**(5) Contraste — JNK2 (MAPK9, P45984) × DNA-PK (P78527)** — o par menos similar
(cosseno 0,016; identidade 4,6%)
- JNK2 é uma MAP quinase pequena (424 aa, CMGC); a DNA-PK é a maior proteína do
  dataset. A distância é dominada pelo fato de a DNA-PK ser um outlier.

#### Achado importante: o truncamento apagou o domínio quinase de 10 proteínas
O contraexemplo me levou a checar, no UniProt, onde fica o domínio catalítico
de cada uma das **45 proteínas truncadas** (> 998 resíduos):

| Situação do domínio catalítico | Nº | Proteínas |
|---|---|---|
| inteiro no trecho visto | 22 | ROCK1/2, EGFR, ERBB2/4, ABL1/2, PDGFRA/B, ... |
| cortado no meio | 13 | VEGFR1/2/3 (FLT1, KDR, FLT4), PI3K α/β/γ/δ, JAK1/2/3, TYK2, RET, TEK |
| **inteiro fora** | **10** | INSR, IGF1R, MET, MST1R, ROS1, ALK, MTOR, PRKDC, LRRK2, PASK |

- As **6 proteínas do grupo isolado do UMAP** (MTOR, PRKDC, LRRK2, ROS1, ALK,
  PASK) estão **todas** entre as 10 com o domínio inteiro fora. Isso explica o
  grupo isolado melhor do que "são as mais longas" (o que eu tinha escrito em
  07/10, agora corrigido). As outras 4 (INSR, IGF1R, MET, MST1R) **não** estão
  no grupo. Ficam do lado do mapa mais próximo dele (entre a 16ª e a 47ª
  proteína mais próxima do grupo, de 229), mas não junto. Uma explicação
  possível: nesses 4 receptores, os primeiros 998 resíduos são o domínio
  extracelular, que é bem diferente da região N-terminal das 6 do grupo.
- Nas JAKs, o UniProt anota dois domínios: "Protein kinase 1" (pseudoquinase,
  inteira no trecho visto) e "Protein kinase 2" (a quinase de verdade, cortada).
- **Implicação para o TCC:** para ~10% das proteínas do KIBA, o embedding
  não "vê" o sítio onde os fármacos se ligam. Opções para testar: (a) gerar o
  embedding a partir do **domínio quinase** recortado (coordenadas do UniProt);
  (b) usar uma janela deslizante sobre a sequência inteira e fazer a média das
  janelas; (c) usar um modelo com contexto maior.
- Isso não contradiz o resultado de 07/10 de que o 1-NN por família quase não
  muda sem as truncadas (56% × 57%). Aquilo media a separação de famílias no
  geral; aqui o efeito aparece em proteínas específicas.

#### Conclusão do extra 2
- **Fármacos:** sim, vizinhos no embedding do ChemBERTa tendem a ser
  **análogos estruturais da mesma série química, com os mesmos alvos**. Isso
  vale nos três pares analisados e também no geral: Tanimoto de 0,52 contra
  0,12, e perfis de afinidade no KIBA com correlação de 0,70 contra 0,14. O
  embedding não diferencia estereoisômeros, porque o SMILES de entrada não tem
  estereoquímica.
- **Proteínas:** os pares mais próximos são **parálogos**, com mesma família,
  mesma arquitetura de domínios, mesma função e perfis de afinidade quase
  iguais (r de 0,76 a 0,995). Mas a proximidade também pode ser um
  **artefato do truncamento**: duas proteínas sem domínio quinase no trecho
  visto ficam "parecidas" sem ter nada em comum.
- O gráfico `resultados/vizinhos_umap.png` mostra onde os pares caem no UMAP.
  Os fármacos vizinhos ficam sobrepostos também no mapa; AMPK α1/α2 aparecem
  separadas, apesar de serem o par mais próximo no espaço original.

### 3. Ambiente de execução (CPU, RAM, memória de vídeo, armazenamento)

**Script:** `profile_embeddings.py`. **Saídas:** `resultados/ambiente_execucao.json`
(resumo), `resultados/ambiente_timeline.csv` (amostras a cada 0,5 s),
`resultados/ambiente_timeline.png` (gráfico) e `resultados/ambiente_execucao.log`
(saída do terminal).

#### Como foi medido
- Não havia medição da geração original (agosto), e esses números não dá para
  recuperar depois. Por isso **rodei a geração inteira de novo**, chamando as
  mesmas funções de `generate_Embeddings.py` (mesmos modelos, `max_length`,
  batch 16, mean pooling).
- Uma thread separada amostra a cada 0,5 s, com o `psutil`: % de CPU do
  processo, % de CPU do sistema, RAM do processo (RSS) e RAM usada no sistema.
  Cada amostra é marcada com a etapa em andamento.
- **% de CPU normalizada:** 100% = os 8 núcleos lógicos ocupados.
- Memória de vídeo: o script mede com `torch.cuda.max_memory_allocated()`,
  mas esta máquina não tem GPU (ver abaixo).
- Os modelos vieram do cache local (`HF_HUB_OFFLINE=1`), então o tempo de
  download não entra na medição. O script original usa `force_download=True`
  no ProtBERT, o que baixaria 1,7 GB a cada execução; aqui isso foi evitado.
- Os embeddings novos foram para `embeddings/profiling_run/`, para não
  sobrescrever os originais, e depois foram comparados com eles.
- Data: 15/10/2026, das 19:26 às 19:57.

#### Máquina

| Item | Valor |
|---|---|
| CPU | Intel Core i7-1185G7 @ 3,00 GHz (11ª geração, notebook), 4 núcleos físicos / 8 lógicos |
| RAM | 15,3 GB (a quantidade que o WSL2 enxerga) |
| GPU | **nenhuma**: `torch.cuda.is_available()` = False e não há `nvidia-smi` |
| Disco | 1007 GB (19 GB usados antes desta etapa) |
| Sistema | Windows + WSL2 (kernel 6.18, Ubuntu, glibc 2.39) |
| Software | Python 3.12.3, PyTorch 2.13.0, Transformers 5.15.0; PyTorch usou 4 threads |

#### Resultados

| Etapa | Tempo | CPU do processo (média) | Pico de RAM do processo |
|---|---|---|---|
| Carregar ChemBERTa | 0,4 s | — | — |
| Embeddings dos 2111 fármacos | **91 s** (≈ 43 ms por fármaco) | 49,7% | **1,1 GB** |
| Carregar ProtBERT | 3,7 s | 18% | 2,5 GB |
| Embeddings das 229 proteínas | **29,0 min** (≈ 7,6 s por proteína) | 49,7% | **3,2 GB** |
| **Total** | **30,6 min** | 49,6% | **3,2 GB** |

- **CPU:** ficou estável em ~50%, ou seja, **4 dos 8 núcleos lógicos a 100%**.
  O PyTorch usa por padrão um thread por núcleo físico (4), então o
  processador não ficou saturado. A CPU do sistema inteiro ficou em média
  em 54% durante as proteínas.
- **RAM:** o pico do processo foi 3,2 GB, durante o ProtBERT (modelo de ~420 M
  parâmetros + ativações de lotes de 16 sequências × 1000 tokens). O ChemBERTa
  é bem mais leve (1,1 GB). O pico de RAM usada no sistema inteiro foi 4,6 GB,
  mas isso inclui o Windows/WSL e os outros programas abertos. Conclusão:
  **8 GB de RAM bastam**.
- **Memória de vídeo:** **não se aplica**. Não há GPU e tudo rodou em CPU. Numa
  GPU, o ProtBERT seria muito mais rápido. Fica como sugestão medir no Colab
  com GPU (o script já mede a VRAM automaticamente se houver CUDA).
- **Gargalo:** o ProtBERT ocupa **95% do tempo total**. Proteínas são longas
  (até 1000 tokens contra ≤ 128 dos SMILES), o modelo é ~9× maior que o
  ChemBERTa (~420 M × ~45 M parâmetros) e o custo da atenção cresce com o
  quadrado do comprimento.
- **Interferência:** durante a medição, rodei a análise de vizinhos (seção 2)
  algumas vezes, entre os minutos ~5 e ~16. As pequenas quedas de CPU no
  gráfico nesse trecho coincidem com essas execuções. O tempo do ProtBERT pode
  estar alguns % acima do que seria com a máquina livre.

#### Armazenamento

| O quê | Tamanho |
|---|---|
| `drug_embeddings.npy` (2111 × 768, float32) | **6,49 MB** (= 2111 × 768 × 4 bytes + 128 bytes de cabeçalho) |
| `protein_embeddings.npy` (229 × 1024, float32) | **0,94 MB** (= 229 × 1024 × 4 + 128) |
| **Total dos embeddings** | **7,4 MB** |
| IDs (`drug_ids.json` + `protein_ids.json`) | 37 KB |
| Pasta `embeddings/` completa (embeddings + SMILES/sequências + reduções + gráficos + CSVs) | 10,2 MB |
| `kiba_raw/` (dados brutos do KIBA + matriz Y + caches de consultas) | 4,7 MB |
| Modelo ChemBERTa no cache do Hugging Face | 358 MB (2 cópias de 179 MB) |
| Modelo ProtBERT no cache do Hugging Face | **3,37 GB** (2 cópias de 1,68 GB) |

- **Os embeddings são pequenos (7,4 MB).** O espaço vai quase todo para os
  modelos. O cache tem **cada modelo duas vezes**, em `pytorch_model.bin` e em
  `model.safetensors`: o Transformers baixou também a conversão para
  safetensors. O mínimo necessário é ~1,86 GB (uma cópia de cada).
- **Por que guardar por entidade e não por par:** o KIBA tem 118.254 pares
  medidos. Guardar o vetor concatenado (768 + 1024 dimensões) de cada par
  ocuparia 118.254 × 1792 × 4 bytes ≈ **848 MB**. Guardando um vetor por
  fármaco e um por proteína e juntando pelo ID na hora do treino, são 7,4 MB,
  ~115× menos.

#### Reprodutibilidade e onde a geração original rodou
- **Os embeddings novos são idênticos bit a bit aos de agosto**: a diferença
  absoluta máxima é 0,0 nos dois arquivos. O cosseno mínimo dá 0,99999988 só
  por arredondamento no cálculo da norma. A geração é **determinística**:
  rodar de novo dá exatamente o mesmo resultado.
- **A geração original provavelmente rodou nesta mesma máquina, em CPU, e não
  no Colab.** O script e o README recomendam o Colab, mas há quatro indícios:
  (a) os modelos foram baixados nesta máquina em 18/08, das 15:44 às 15:48;
  (b) `drug_embeddings.npy` foi gravado às 15:46 e `protein_embeddings.npy` às
  16:11, ~25 min de ProtBERT, compatível com os 29 min medidos aqui (que
  tiveram interferência); (c) o resultado é idêntico bit a bit, o que é
  esperado no mesmo hardware/CPU, enquanto numa GPU os números costumam variar
  nas últimas casas decimais; (d) o `.gitignore` foi criado nesta máquina no
  mesmo dia. (A confirmar: a geração de agosto foi feita neste notebook?)
- Os arquivos de `embeddings/profiling_run/` (7,2 MB) são cópias idênticas e
  podem ser apagados.

### 3b. Achados ao escrever a seção "Fundamentos" (mais tarde, no mesmo dia)
- **22 dos 2111 SMILES também foram truncados.** O limite `MAX_LEN_DRUG = 128`
  (126 tokens úteis) não é "folgado", como dizia o README: os SMILES vão de 16
  a 502 tokens (mediana 46). Os cortados são moléculas grandes (peso mediano
  1089 Da); o pior caso teve só 25% do SMILES lido. **Correção barata:** subir o
  limite para 512, o máximo do ChemBERTa. Detalhes em Fundamentos, F9.
- **O ProtBERT foi pré-treinado com sequências de até 2048 aminoácidos**
  (página do modelo). O limite de 1000 foi escolha nossa. Com ~2048, só 4
  proteínas continuariam cortadas.
- **O ChemBERTa-zinc foi pré-treinado com só 100 mil SMILES** (página do
  modelo), contra 217 milhões de proteínas do ProtBERT. É uma limitação a citar.
- `sentencepiece` e `protobuf` estão no requirements, mas o código atual não
  precisa delas.
- **Às 20:22, os arquivos `embeddings/reduced/*.npy` (coordenadas de PCA, UMAP e
  t-SNE) foram apagados pela Nicole** e **restaurados por ela às 20:35**.
  Conferi depois: formatos certos, sem NaN, e as coordenadas batem exatamente com
  valores anotados antes (ex.: DNA-PK em [11,48; 4,54] no UMAP das proteínas,
  extensão do mapa igual). Ou seja, são os mesmos dados de agosto.
- Com as coordenadas de volta, conferi a hipótese dos SMILES truncados: os 22
  estão fora da nuvem principal, 21 num mesmo grupo de moléculas grandes no alto
  à direita do mapa. Detalhes e ressalva em Fundamentos, F9.

### 3c. Teste: o grupo de moléculas grandes existe por causa do corte do SMILES?

**Pergunta.** Os 22 SMILES cortados (limite de 128 tokens) estão todos fora da
nuvem principal do UMAP, 21 num mesmo grupo de moléculas grandes. Mas só
moléculas grandes são cortadas, então não dava para saber se o isolamento vem
**do corte** (o modelo leu só parte da molécula) ou **do tamanho/classe
química**.

**Como testei** (`teste_limite_smiles.py`; saídas em
`resultados/teste_limite_smiles.json` e `.png`):
1. Gerei de novo os embeddings dos 2111 fármacos com `max_length = 512`, o
   máximo do ChemBERTa (o maior SMILES tem 502 tokens, então nada é cortado).
   Mesmo código de `generate_Embeddings.py`; só muda o limite. Os vetores
   ficaram em `embeddings/teste_smiles_512/`; **os originais não foram
   tocados**. Levou ~2 min.
2. Comparei vetor a vetor com os originais.
3. Comparei os 10 vizinhos mais próximos (espaço original, cosseno) de cada
   um dos 22, antes e depois.
4. Recalculei o UMAP **dos dois conjuntos agora**, com o mesmo código e a mesma
   versão da biblioteca. Assim, uma diferença não pode vir de versão do
   umap-learn. E contei quantos dos 22 ficam fora da nuvem principal (DBSCAN,
   eps 0,5, o mesmo da verificação anterior).
5. **Controle:** olhei onde ficam as moléculas **grandes (> 900 Da) que nunca
   foram cortadas** (SMILES ≤ 128 tokens). Se elas também se isolam, o tamanho
   ou a classe química já explicam o grupo.

**Resultados.**
- **Os 2089 fármacos não cortados ficaram idênticos** (diferença máxima 0,0).
  Isso confirma que o limite só afeta quem passava dele, e que o enchimento
  (padding) maior nos lotes não altera nada (a máscara funciona).
- **Os 22 cortados mudaram pouco:** cosseno antes × depois com mediana 0,988
  (mín. 0,841, máx. 1,000). Quanto mais cortado, mais mudou: o pior caso
  (CHEMBL409397, 3741 Da, só 25% lido antes) foi o que mais mudou (0,841, com só
  2 dos 10 vizinhos mantidos). Os que perderam 1–2% do SMILES praticamente não
  mudaram.
- **Vizinhos:** em mediana, 7 dos 10 vizinhos se mantêm. Os vizinhos continuam
  sendo moléculas grandes (peso mediano dos vizinhos 966 Da antes e 941
  depois; mediana geral do KIBA: 378).
- **Mapa:** os 22 estão fora da nuvem principal **antes e depois** (22 de 22
  nos dois casos). O grupo de moléculas grandes continua existindo e
  separado.
- **Controle:** as **12** moléculas grandes não cortadas também estão **todas
  fora da nuvem principal**. 4 delas (polifenóis do tipo tanino e um éster de
  triterpeno) estão no **mesmo grupo** dos 21 cortados. As outras 8 são
  **peptídeos ricos em arginina** e formam um grupinho próprio (o de logP
  mediano −6,5), junto com o 22º cortado.
- **Bônus de reprodutibilidade:** o UMAP recalculado a partir dos embeddings
  originais saiu **igual ao de agosto** (diferença < 0,0001). Ou seja, o mapa
  também é reprodutível com as versões atuais das bibliotecas.

**Conclusão.** O grupo isolado é de **moléculas grandes e quimicamente
atípicas** (produtos naturais polifenólicos, glicosídeos, peptídeos), e
**existiria mesmo sem o corte**. O corte alterava um pouco os vetores dessas
22 moléculas, bastante só nas mais cortadas, mas não mudava a organização
geral do espaço.

#### Recomendação: adotar os embeddings com limite 512 como oficiais
**Situação em 15/10:** recomendado, mas **ainda não feito**. A Nicole pediu
para deixar anotado; a troca fica para depois.

**Por quê:**
- São **mais completos**: nenhuma molécula cortada (hoje 22 estão
  incompletas, e uma delas teve só 25% lido).
- **Custo quase zero:** gerar leva ~2 min, e só 22 dos 2111 vetores mudam; os
  outros 2089 são idênticos.
- **Não mexe nas conclusões já tiradas:** a organização do espaço é a mesma
  (teste acima).
- **Fazer antes de treinar o modelo de previsão.** Se a troca for feita
  depois, o treino teria de ser refeito.

**Contra:** nada relevante. Só dá o trabalho de refazer os arquivos que
dependem de `drug_embeddings.npy`.

**Passos para fazer a troca (quando for decidido):**
1. Em `generate_Embeddings.py`, mudar `MAX_LEN_DRUG = 128` para `512` e
   corrigir o comentário ("SMILES do KIBA são curtos, 128 tokens sobra
   folga").
2. Substituir `embeddings/drug_embeddings.npy` pelo de
   `embeddings/teste_smiles_512/drug_embeddings.npy` (ou rodar a geração de
   novo, que dá o mesmo resultado). Antes, guardar o antigo como
   `drug_embeddings_limite128.npy`, para não perder a referência.
3. Rodar de novo, nesta ordem: `reduce_dimensionality.py` (PCA/UMAP/t-SNE dos
   fármacos), `color_embeddings.py` (gráficos coloridos) e
   `analise_vizinhos.py` (vizinhos).
4. Conferir se os números do diário mudam (Tanimoto do vizinho, correlação
   dos perfis, PC1 × peso molecular). Espera-se que não, ou muito pouco.
   Anotar a diferença, se houver.
5. Atualizar README (seção "Truncamento"), Fundamentos (F5 e F9) e registrar
   a troca neste diário, com a data.

### 4. Estado das tarefas do Jack ao fim de 15/10

| Tarefa | Situação |
|---|---|
| Usar o dataset do KIBA | feito |
| Gerar embeddings com "o MREDTA" | feito com ChemBERTa + ProtBERT. **Falta confirmar** se é isso que o Jack quer dizer com MREDTA (pendência 1) |
| Guardar os embeddings | feito, em `embeddings/` (7,4 MB). **Ainda só local** (pendência 5). Recomendado trocar os dos fármacos pela versão com limite 512 (ver 3c) |
| Anotações | este arquivo |
| Extra: gráficos dos embeddings | feito (07/10) |
| Extra 2: vizinhos + PubChem/bases | **feito hoje** (seção 2) |
| Ambiente de execução | **feito hoje** (seção 3), sem dados de GPU porque a máquina não tem |

**Próximos passos sugeridos:** (a) perguntar ao Jack sobre o MREDTA;
(b) decidir onde guardar uma cópia dos embeddings; (c) testar embedding do
domínio quinase recortado para as 23 proteínas com domínio cortado ou fora;
(d) se houver acesso a GPU (Colab), rodar `profile_embeddings.py` lá para ter
os números de VRAM; (e) **recomendado:** adotar os embeddings dos fármacos com limite 512
como oficiais **antes de treinar o modelo de previsão** (já gerados em
`embeddings/teste_smiles_512/`; motivos e passos em 3c); (f) avaliar
`MAX_LEN_PROTEIN` ≈ 2048 para as proteínas (ver 3b e Fundamentos, F9).

### Arquivos alterados ou criados nesta etapa
- novos: `analise_vizinhos.py`, `profile_embeddings.py`, `teste_limite_smiles.py`,
  `resultados/` (JSONs, CSV, PNGs e log desta etapa; arquivos pequenos, que
  podem ir para o git)
- alterados: `NOTAS.md` (tarefas, correções de 07/10, esta entrada),
  `README.md` (nome do script, truncamento, seções novas),
  `generate_Embeddings.py` (só o nome no docstring), `color_embeddings.py`
  (limite de truncamento 1000 → 998; CSV e gráficos regerados),
  `requirements.txt` (`scipy`, `psutil`, `biopython`), `.gitignore`
- gerados fora do git: `kiba_raw/Y.npy`, `kiba_raw/chembl_names.json`,
  `kiba_raw/vizinhos_cache/`, `embeddings/profiling_run/`
