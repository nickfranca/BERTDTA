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
| ~~Mean pooling não comparado com `[CLS]`~~ **[Resolvido em 05/11/2026]** | **deixou de ser limitação:** a média venceu nas 3 medidas externas (ver entrada de 05/11). Falta só o lado das proteínas | feito para os fármacos em `compara_pooling.py` | baixo |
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

---

## 22/10/2026 — Proposta: exemplo de 2 próximos × 2 distantes (ainda não implementado)

**Contexto:** a Nicole definiu o foco do TCC: **uma evolução do DeepDTA usando
transformers (ChemBERTa e ProtBERT)**. A análise da redução de dimensionalidade
fica **para depois**. Agora o assunto é vizinhos próximos: ela pediu um
exemplo de dois itens próximos e dois distantes. **Nada foi implementado no
projeto.** Os números abaixo vêm de consultas avulsas (scripts no scratchpad,
fora do git), com os mesmos dados e as mesmas medidas de `analise_vizinhos.py`
(cosseno no espaço original, Tanimoto Morgan r=2 2048 bits, identidade
EMBOSS/BLOSUM62, Pearson dos perfis no `Y` do KIBA com ≥ 10 medidas em comum).

**Ideia:** montar um "quadrado" de 2 fármacos × 2 proteínas, ancorado em itens
que já aparecem na análise de 15/10, para que a proximidade no embedding se
traduza em **afinidade**, que é o que o DeepDTA prevê.

| Par | Cosseno | Posição | Semelhança "real" | r dos perfis no KIBA (n) |
|---|---|---|---|---|
| Kenpaullone × Azakenpaullone (próximos) | 0,987 | 1º vizinho (99,9º percentil) | Tanimoto 0,67 | 0,83 (80) |
| Kenpaullone × Fasudil (distantes) | 0,871 | 1688º de 2110 (23,8º percentil) | Tanimoto 0,14 | 0,24 (80) |
| ROCK1 × ROCK2 (próximas) | 0,996 | 1º vizinho | identidade 64,6% | 0,886 (742) |
| ROCK1 × GSK-3β (distantes) | 0,703 | 193º de 228 (13,5º percentil) | identidade ainda não calculada | 0,20 (925) |

Scores do KIBA (versão do DeepDTA: **maior = mais afinidade**; mediana 11,5):

| | GSK-3β (P49841) | ROCK1 (Q13464) | ROCK2 (O75116) |
|---|---|---|---|
| Kenpaullone | **13,87** | 11,8 | 11,7 |
| Azakenpaullone | **14,03** | 11,1 | 11,2 |
| Fasudil | 11,7 | **12,75** | **13,1** |

- Leitura: as duas paullonas (vizinhas) se ligam forte à GSK-3β e fraco às
  ROCKs. O Fasudil (distante delas) faz o inverso. As duas ROCKs (vizinhas)
  recebem o mesmo fármaco forte. Isso bate com a literatura: o Fasudil é
  inibidor de ROCK, e as paullonas são inibidoras de GSK-3/CDK. Isso também
  confirma que, nesse `Y`, maior = mais afinidade.
- **Cuidado com a anisotropia:** um cosseno de 0,871 já é "distante" para os
  fármacos (o 5º percentil é 0,78 e a mediana é 0,913). Para as proteínas, o 5º
  percentil é 0,60 e a mediana é 0,85.
- **Por que não reaproveitar os contrastes de 15/10** (Edelfosine × Olomoucine,
  JNK2 × DNA-PK): são outliers (lipídio de cadeia longa; proteína truncada de
  4128 aa). "Distante de um outlier" é trivial. Aqui o par distante é de
  inibidores de quinase "normais" e de duas quinases "normais".
- **Alternativa mais extrema para proteínas:** ROCK1 × Q9Y6M4 (família CK1,
  provavelmente CSNK1G3, falta confirmar no UniProt). Cosseno 0,596 (4,7º
  percentil), identidade 10,6%, r 0,24 (507). Fica de reserva, porque não fecha o
  quadrado com os fármacos.
- **Achado lateral para investigar depois:** JNK2 (MAPK9, 424 aa) e Q13557
  (família CAMK, 499 aa) têm o menor cosseno médio com o resto do dataset,
  junto com DNA-PK e LRRK2. Ao contrário dessas duas, elas **não** estão
  truncadas, então o motivo é outro.
- **Para a implementação (quando for aprovada):** fixar a regra de escolha no
  código (âncora = par de vizinhos mútuos com nome; distante = item com nome
  e ≥ 50 medidas, fora dos outliers, abaixo do percentil X), calcular a
  identidade ROCK1 × GSK-3β, buscar as informações no PubChem/ChEMBL/UniProt
  para o Fasudil e a GSK-3β e gerar a figura/tabela do quadrado.

### Mesma data — versão com medicamentos conhecidos (pedido da Nicole)
A Nicole pediu exemplos com **medicamentos conhecidos**, para deixar no texto.
Continua sem implementação; números de consultas avulsas, com as mesmas medidas.

- **Só 11 fármacos do KIBA são medicamentos aprovados** (fase 4 no ChEMBL):
  entrectinibe, belumosudil, infigratinibe, rucaparibe, palbociclibe,
  niclosamida, minaprina, gatifloxacino, mebendazol, cafeína e zidovudina. Em
  fase 3 há mais 9 (fasudil, alisertibe, saracatinibe, barasertibe...).
- **Armadilha:** entre esses 11, o par de maior cosseno é belumosudil ×
  mebendazol (0,971, percentil 98,3), mas o Tanimoto é 0,23 e não são vizinhos
  mútuos. Não há dois medicamentos aprovados que sejam análogos entre si. Um
  cosseno alto isolado engana (anisotropia). O exemplo de "próximos" precisa
  ser **medicamento × seu vizinho real no dataset**.

**Próximos — Palbociclibe (Ibrance, câncer de mama; inibidor de CDK4/6) ×
CHEMBL365847** (cosseno 0,9977; vizinhos mútuos; Tanimoto 0,82; r 0,74 em só
11 proteínas). A estrutura é idêntica, exceto por **um átomo**: o anel
2-aminopiridina do palbociclibe vira um anel benzênico (N → CH).

**Próximos, alternativa com mais dados — Entrectinibe (Rozlytrek; inibidor de
TRK/ROS1/ALK) × CHEMBL1973961** (cosseno 0,9845; vizinhos mútuos; Tanimoto
0,71; **r 0,59 em 94 proteínas**). Diferença: a tetra-hidropiranilamina vira
metoxila.

Outros medicamentos com análogo como vizinho mútuo: saracatinibe ×
CHEMBL217090 (cos 0,9947; Tan 0,83; r 0,96 em 19) e fasudil × CHEMBL75773 (cos
0,9793; Tan 0,90; a homopiperazina vira piperazina; só 9 medidas em comum).

**Distantes — Entrectinibe × Cafeína** (cosseno 0,754; a cafeína é o 2082º
vizinho do entrectinibe, de 2110; 3,5º percentil; Tanimoto 0,08). Alternativa:
entrectinibe × zidovudina (AZT, antirretroviral), cosseno 0,739, 2087º de
2110, Tanimoto 0,10. Cafeína e AZT têm só ~11 medidas no KIBA e nenhuma
proteína em comum com o entrectinibe. Então a comparação de "distantes" se
apoia em estrutura, tamanho e mecanismo, não no perfil de afinidade.

Mecanismos e nomes comerciais acima são conhecimento geral; **conferir no
PubChem/ChEMBL ao implementar**.

---

## 02/11/2026 — Decisão: incluir o Davis agora (antes do treino)

**Contexto:** a Nicole quer avaliar nos **dois** datasets (Davis e KIBA) para
poder comparar com a tabela do artigo do DeepDTA, e perguntou se era melhor
inserir o Davis agora ou depois. Até aqui o projeto usa **só o KIBA** (busca por
"davis" no repositório: zero ocorrências).

**Resposta: agora**, mas só a *geração dos embeddings* e a *parametrização dos
scripts*. A análise exploratória do Davis (vizinhos, UMAP, coloração) fica para
depois. Motivos abaixo, com os dados conferidos.

### Como o Davis é (conferido, não de memória)
Arquivos baixados de `https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/davis/`
(mesma fonte do KIBA), inspecionados em pasta isolada no scratchpad.

| | Davis | KIBA |
|---|---|---|
| Fármacos | 68 | 2111 |
| Proteínas | **442** | 229 |
| SMILES: mediana / máx (caracteres) | 61 / **92** | 54 / 590 |
| Proteínas: mediana / máx (aa) | 708 / 2549 | 620 / 4128 |
| Proteínas > 998 aa (truncadas) | **116 de 442 (26%)** | 45 de 229 (20%) |
| SMILES com estereoquímica | 0 de 68 | 0 de 2111 |
| SMILES distintos | 68 de 68 | 2068 de 2111 |
| Formato dos IDs de proteína | nome do gene + mutação | acesso UniProt |

- **Sobreposição entre os dois:** 0 proteínas em comum **pelo ID** (o Davis usa
  `ABL1`, o KIBA usa `P00519`), e só 9 SMILES em comum. Para cruzar os dois será
  preciso mapear gene → UniProt.

### Por que agora, e não depois
1. **As decisões caras de refazer são as de pré-processamento, e o Davis muda
   elas.** O limite `MAX_LEN_PROTEIN = 998` corta **116 das 442** proteínas do
   Davis — proporcionalmente mais que no KIBA (45 de 229). O problema já
   registrado em 15/10 (truncamento apagou o domínio quinase de 10 proteínas do
   KIBA) tende a ser maior aqui. Melhor fixar a política de truncamento **uma
   vez, olhando os dois datasets**, do que fixar para o KIBA, treinar, e depois
   descobrir que o Davis precisa de outra — o que obrigaria a refazer o treino.
2. **O `MAX_LEN_DRUG` deixa de ser problema no Davis:** o maior SMILES tem 92
   caracteres, então nada é cortado nem com o limite atual de 128. Ou seja, a
   pendência de adotar 512 é **só do KIBA**. Saber disso agora simplifica a
   decisão.
3. **Achado novo e importante: o Davis tem proteínas mutantes e fosforiladas.**
   Os IDs incluem `ABL1`, `ABL1(E255K)`, `ABL1(F317I)`, `ABL1(F317I)p` — ou
   seja, variantes da mesma proteína que diferem por **um único aminoácido**, e
   formas fosforiladas (sufixo `p`). O ProtBERT vai dar embeddings quase
   idênticos para elas, mas as afinidades medidas **são diferentes**. Isso é
   exatamente o mesmo problema já documentado em 15/10 para os estereoisômeros
   do KIBA (SMILES iguais → embedding igual → afinidade diferente), e dá um
   **segundo exemplo, mais forte, para a seção de limitações do TCC**. Descobrir
   isso agora é muito melhor que descobrir no capítulo de resultados.
   **A verificar:** quantos grupos de variantes existem e qual a diferença
   máxima de afinidade dentro de cada grupo (mesma conta feita para os
   "gêmeos" do KIBA).
4. **Custo baixo:** 68 fármacos é desprezível. As 442 proteínas são ~2× as do
   KIBA, então a geração deve levar na ordem de algumas vezes o tempo do KIBA —
   minutos, não horas, já que não há GPU e o KIBA já rodou nesta máquina.
5. **Custo de refatorar cresce com o tempo:** hoje `generate_Embeddings.py` tem
   `DATA_DIR = "kiba_raw"` e a `BASE_URL` fixos. Parametrizar por dataset é uma
   mudança pequena **agora**, enquanto o código está fresco. Depois de construir
   o treino em cima de caminhos no formato do KIBA, fica bem maior.

### O que NÃO fazer agora
Repetir a análise exploratória completa no Davis (vizinhos + PubChem/UniProt,
UMAP, coloração por propriedades). Aqueles achados são sobre o comportamento do
**ChemBERTa/ProtBERT**, não sobre o KIBA em si; refazer tudo dobraria o trabalho
com pouco ganho. O que vale repetir no Davis é só a conta de variantes do item 3.

### Ponto aberto a resolver antes do treino
As **escalas dos rótulos são diferentes**: o KIBA usa o score KIBA (mediana
11,5; maior = mais afinidade) e o Davis usa Kd, que no DeepDTA entra como
−log10(Kd/1e9). Isso afeta a função de perda e a forma de reportar as métricas
(MSE e CI não são comparáveis entre datasets sem cuidado). **Conferir o `Y` do
Davis** com o mesmo unpickler restrito usado para o KIBA.

### Passos propostos (nesta ordem)
1. Parametrizar `generate_Embeddings.py` por dataset (`kiba` | `davis`): a
   `BASE_URL`, o `DATA_DIR` e a saída em `embeddings/<dataset>/`.
2. Decidir a política de truncamento **uma vez** para os dois (ver F9 e o
   achado de 15/10) e, só então, gerar os embeddings dos dois.
3. Baixar e conferir o `Y` do Davis (unpickler restrito → `.npy`).
4. Contar as variantes mutantes/fosforiladas do Davis e a dispersão de
   afinidade dentro de cada grupo.
5. Confirmar com o Jack que avaliar nos dois datasets é o esperado.

### Implementação da parametrização (02/11)
`generate_Embeddings.py` agora aceita `--dataset {kiba,davis}`:

```
python generate_Embeddings.py                  # KIBA (default, comportamento antigo)
python generate_Embeddings.py --dataset davis  # Davis
```

**O que mudou no script:**
- `BASE_URL` fixa virou `DEEPDTA_BASE` + o nome do dataset, e um dicionário
  `DATASETS` diz a pasta de entrada e de saída de cada um.
- `download_kiba_files()` → `download_dataset_files(dataset, data_dir)` e
  `load_kiba_raw()` → `load_dataset_raw(data_dir)`. Não usam mais variável
  global; recebem os caminhos por parâmetro.
- `main()` ganhou `argparse` e resolve os caminhos no início.
- **Aviso novo ao rodar:** o script agora imprime quantas proteínas serão
  truncadas, para o corte não passar em silêncio.
- Comentários dos limites corrigidos: o `MAX_LEN_DRUG = 128` dizia só "SMILES
  do KIBA são curtos", sem mencionar que corta 22 moléculas; o
  `MAX_LEN_PROTEIN = 1000` não dizia que equivale a 998 resíduos nem quantas
  proteínas corta.

**Decisão sobre as pastas:** os embeddings do KIBA continuam direto em
`embeddings/`, e só o Davis vai para `embeddings/davis/`. É assimétrico de
propósito: mover o KIBA para `embeddings/kiba/` invalidaria os caminhos citados
nas análises e neste diário (e em `analise_vizinhos.py`,
`reduce_dimensionality.py`, `color_embeddings.py`) sem ganho prático. O motivo
está comentado no código, para não parecer descuido.

**Testado** (sem gerar embeddings ainda, só a parte de dados):

| dataset | fármacos | proteínas | proteínas truncadas | saída |
|---|---|---|---|---|
| kiba | 2111 | 229 | 45 | `embeddings/` |
| davis | 68 | 442 | **116** | `embeddings/davis/` |

Os arquivos do Davis foram baixados para `davis_raw/` (acrescentado ao
`.gitignore`). **Os embeddings do Davis ainda NÃO foram gerados** — falta
decidir a política de truncamento antes (ver passo 2 da seção acima).

### Referências — dados bibliográficos conferidos (02/11)
Conferidos no PubMed e nas páginas dos periódicos, não de memória. Isso resolve
em parte a ressalva do F11 ("conferir volume e páginas antes do texto final").

- **Davis (dataset novo):** Davis M.I., Hunt J.P., Herrgard S., Ciceri P.,
  Wodicka L.M., Pallares G., Hocker M., Treiber D.K., Zarrinkar P.P. (2011).
  *Comprehensive analysis of kinase inhibitor selectivity.* Nature
  Biotechnology, **29**(11), 1046–1051. doi 10.1038/nbt.1990. PMID 22037378.
  - **Cuidado:** existe um artigo de título parecido no **mesmo volume** da
    mesma revista — Anastassiadis et al. (2011), *Comprehensive assay of kinase
    catalytic activity reveals features of kinase inhibitor selectivity*,
    29(11), 1039–1045, doi 10.1038/nbt.2017. **Não são o mesmo trabalho.**
  - O artigo original mediu **72** inibidores contra 442 domínios catalíticos
    de quinase; o dataset do DeepDTA traz **68** fármacos. Ou seja, **o DeepDTA
    filtrou**. Vale checar o critério antes de escrever o número no TCC.
  - Outra diferença a verificar: o artigo fala em *domínios catalíticos*, mas as
    sequências do `proteins.txt` do Davis têm mediana de 708 aa e máximo de
    2549 aa, ou seja, parecem ser **proteínas inteiras**, não só o domínio.
- **KIBA:** Tang J., Szwajda A., Shakyawar S., Xu T., Hintsanen P.,
  Wennerberg K., Aittokallio T. (2014). *Making sense of large-scale kinase
  inhibitor bioactivity data sets: a comparative and integrative analysis.*
  Journal of Chemical Information and Modeling, **54**(3), 735–743.
  doi 10.1021/ci400709d. PMID 24521231.
  - A matriz original do artigo é bem maior (52.498 compostos × 467 alvos,
    246.088 scores). O subconjunto do DeepDTA (2111 × 229) é **filtrado**;
    descrever no TCC como subconjunto, não como "o KIBA".
- **DeepDTA:** Öztürk H., Özgür A., Ozkirimli E. (2018). *DeepDTA: deep
  drug–target binding affinity prediction.* Bioinformatics, **34**(17),
  i821–i829. doi 10.1093/bioinformatics/bty593.
  - **Ordem dos autores difere entre versões:** a versão da revista e o PMC
    listam Özgür em 2º e Ozkirimli em 3º; o preprint do arXiv (1801.10193)
    inverte. **Citar a versão da revista.**

### Trabalhos relacionados: isto já foi feito antes (importante)
Busca feita em 02/11. **Já existem trabalhos que usam ChemBERTa e/ou ProtBERT
para prever DTA no Davis e no KIBA**, com o DeepDTA como baseline. Dois
exemplos que apareceram: um modelo que compara MolFormer-XL, RoBERTa-base e
ChemBERTa como codificador de fármaco (o ChemBERTa saiu melhor no Davis), e um
que combina ProtBERT com ChemBERT e um codificador de grafo.

**Por que isso importa:** a contribuição do TCC **não** pode ser "primeiro a
usar transformers no lugar das CNNs do DeepDTA" — isso já existe. O
posicionamento precisa ser outro, e as opções honestas são:
(a) **reprodução e avaliação controlada** (trocar só o codificador, mantendo o
resto do DeepDTA igual, para isolar o efeito dos embeddings pré-treinados);
(b) **análise do espaço de embeddings** — que é justamente o que já está feito
aqui (vizinhos, UMAP, Tanimoto, truncamento) e que a maioria desses trabalhos
não faz;
(c) **as limitações documentadas**: estereoisômeros no KIBA e mutantes/formas
fosforiladas no Davis recebendo embeddings quase idênticos com afinidades
diferentes.
**(b) e (c) são os diferenciais mais defensáveis**, porque saem de trabalho já
feito e são específicos.

**A fazer:** levantamento sério de trabalhos relacionados, com os artigos lidos
e citados corretamente. Os dois exemplos acima vieram de busca web e **não
foram lidos**; não citar sem ler. Os valores de CI do DeepDTA que aparecem
nesses resumos (≈0,86 no KIBA) variam entre artigos — **pegar do artigo
original**, não de tabelas de terceiros.

### 02/11 (continuação) — O que é o limite e por que NÃO subir para 2046 no run principal

A Nicole perguntou o que é esse limite e se subir tem impacto negativo. Tem, e
um dos pontos achados aqui **muda a recomendação que eu tinha dado** (de subir
para ~2046).

**O que é o limite.** É o `max_length` passado ao tokenizador, com
`truncation=True`, em `embed_batch()`. É o número máximo de *tokens* que o
modelo lê. No ProtBERT 1 token = 1 aminoácido, e 2 tokens são gastos com
`[CLS]` e `[SEP]`: daí `MAX_LEN_PROTEIN = 1000` ler 998 resíduos. O que passa
disso é **descartado antes de o modelo ver** — não é comprimido nem resumido.
Confirmado: o `config.json` do ProtBERT tem `max_position_embeddings: 40000`,
então o **modelo** não impõe o limite; 998 foi escolha nossa.

#### Impacto negativo 1 (decisivo): o DeepDTA truncou igual
Conferido no artigo do DeepDTA (arXiv 1801.10193): eles fixaram o comprimento
máximo de proteína em **1000 no KIBA** e **1200 no Davis**, escolhidos para
cobrir ≥ 80% das proteínas; o que passa é truncado e o que falta é preenchido
com zero. Os SMILES foram limitados a 100 (KIBA) e 85 (Davis) caracteres.

**Consequência para o TCC:** o nosso 998 é praticamente o mesmo do DeepDTA no
KIBA. Se o objetivo é mostrar o efeito de **trocar o codificador** (CNN →
transformer), o truncamento tem de ficar igual ao do baseline; senão mudam duas
coisas ao mesmo tempo e não dá para dizer o que causou a diferença.

**Decisão revista:**
- **Run principal:** manter 1000 no KIBA e usar **1200 no Davis** (igual ao
  DeepDTA). Isso também preserva todas as análises já feitas e documentadas.
- **Experimento extra:** rodar com ~2046 e comparar. Isso vira **resultado do
  TCC** ("dar mais sequência ao modelo ajuda?"), aproveitando o achado de 15/10
  (truncamento apagou o domínio quinase de 10 proteínas). Guardar as duas
  versões, não substituir.
- **A fazer:** `MAX_LEN_PROTEIN` precisa virar parâmetro por dataset (hoje é
  constante única), para 1000/1200 conviverem.

#### Impacto negativo 2: tempo
Medido em 15/10: as **229** proteínas do KIBA levaram **29 min** em CPU, 95% do
tempo total do script. O custo da atenção cresce com o **quadrado** do
comprimento. O código usa `padding=True`, que preenche até a maior sequência
**do lote**, então subir o limite só encarece os lotes que contêm proteínas
longas — mas são justamente 45 (KIBA) e 116 (Davis).
- **Estimativa grosseira** (não medido): KIBA com 2046 → ~1h; Davis, que tem
  **442** proteínas, já com 1200 → ~1h; com 2046 → algumas horas. Medir antes
  de assumir.

#### Impacto negativo 3: risco de estourar a RAM
Pico medido: **3,2 GB** com lotes de 16 × 1000 tokens. A memória da atenção
também cresce com o quadrado do comprimento: a 2046 tokens, esses lotes pedem
~4× mais. A máquina tem 15,3 GB, então provavelmente cabe, mas com folga menor.
**Mitigação:** baixar `BATCH_SIZE` (16 → 4) quando o limite for alto.

#### Impacto negativo 4 (o mais subtil): diluição pelo mean pooling
O embedding final é a **média** de todos os tokens lidos. O domínio quinase tem
~300 resíduos. Lendo 998, ele pesa ~30% da média; lendo 2046, pesa ~15%. Ou
seja, **incluir mais sequência pode enfraquecer justamente a parte que
interessa** (o sítio onde o fármaco se liga).
- Subir o limite corrige "o domínio ficou de fora" e agrava "o domínio está
  diluído". Qual efeito ganha é **questão empírica** — mais um motivo para
  tratar o 2046 como experimento comparativo, e não como correção óbvia.
- Isso reforça as alternativas (b) e (c) do F9 (recortar o domínio pelo UniProt;
  média de janelas), que atacam a diluição em vez de só ler mais.

#### Impacto negativo 5: invalida análises já documentadas
Todos os achados sobre proteínas (vizinhos, UMAP, o grupo isolado de 6, as 10
com domínio fora) foram com 998. Trocar o default obrigaria a refazer e
reconferir os números anotados. Com a decisão revista acima, isso **não** é mais
necessário.

---

## 02/11/2026 — DECISÃO FECHADA + texto de limitação para o artigo

**Decisão da Nicole:** manter o truncamento como está. Não subir o limite.

**Implementado:** `MAX_LEN_PROTEIN` (constante única) virou `max_len_protein`
por dataset, dentro de `DATASETS`, com os **mesmos valores do DeepDTA**:

| dataset | limite | resíduos lidos | proteínas cortadas |
|---|---|---|---|
| kiba | 1000 | 998 | 45 de 229 (20%) |
| davis | 1200 | 1198 | **61 de 442 (14%)** |

O valor do KIBA **não mudou**, então nenhuma análise já feita foi invalidada.
O script agora imprime o limite e quantas proteínas serão cortadas ao rodar.
O motivo da escolha está comentado no código, para ninguém "corrigir" sem ler.

> **Nota:** usei 1200 no Davis porque é o valor do DeepDTA para esse dataset
> (o 1000 é o do KIBA). Se a intenção era 1000 nos dois, é mudar um número em
> `DATASETS`. Com 1200 o corte no Davis cai de 116 para 61 proteínas.

---

### TEXTO PARA O ARTIGO — Limitação: truncamento das sequências
> Escrito para a seção de limitações do TCC (leitores: banca e orientador).
> Adaptar o estilo ao resto do texto. Todos os números foram medidos neste
> projeto e as fontes estão conferidas.

**Limitação.** As representações de proteína utilizadas neste trabalho são
obtidas a partir de uma versão truncada da sequência de aminoácidos. O
ProtBERT recebe no máximo 1.000 tokens para o KIBA e 1.200 para o Davis, dos
quais dois são consumidos pelos marcadores `[CLS]` e `[SEP]`, resultando em
998 e 1.198 resíduos efetivamente lidos. O que excede esse comprimento é
descartado antes do processamento, e não comprimido ou resumido.

**Magnitude.** O truncamento afeta 45 das 229 proteínas do KIBA (20%) e 61 das
442 do Davis (14%). A proteína mais longa do KIBA possui 4.128 resíduos, de
modo que, no pior caso, menos de um quarto da sequência é efetivamente
processado.

**Justificativa da escolha.** Os limites adotados são os mesmos do DeepDTA
(ÖZTÜRK; ÖZGÜR; OZKIRIMLI, 2018), trabalho tomado como referência. A decisão é
deliberada: como o objetivo é avaliar o efeito da substituição dos
codificadores convolucionais por modelos de linguagem pré-treinados, alterar
simultaneamente o pré-processamento impediria atribuir eventuais diferenças de
desempenho à troca de arquitetura. Registra-se que o limite não decorre de
restrição do modelo — o ProtBERT admite até 40.000 posições, conforme sua
configuração — mas de uma escolha metodológica de comparabilidade.

**Consequência observada.** A análise do espaço de embeddings evidenciou que o
truncamento não é uniforme em seus efeitos. Em 10 das 229 proteínas do KIBA, o
domínio catalítico situa-se integralmente além do ponto de corte, e em outras
13 é interrompido ao meio. Nesses casos, a representação não contempla a região
de ligação do fármaco. Um exemplo ilustrativo é o par DNA-PK (P78527) e LRRK2
(Q5S007), que apresenta similaridade de cosseno de 0,993 — estando entre os
pares mais próximos do conjunto — apesar de pertencerem a famílias distintas e
compartilharem apenas 15,8% de identidade de sequência. A proximidade decorre
de ambas as representações descreverem exclusivamente regiões N-terminais, uma
vez que seus domínios catalíticos iniciam-se nos resíduos 3.722 e 1.879,
respectivamente. Trata-se, portanto, de artefato do pré-processamento, e não de
similaridade biológica.

**Observação adicional (não trivial).** A simples ampliação do limite não
constitui solução direta. Como o embedding resulta da média dos vetores de
todos os tokens lidos (*mean pooling*), ampliar a janela reduz o peso relativo
do domínio catalítico — que possui cerca de 300 resíduos — na representação
final: de aproximadamente 30% da média com 998 resíduos para cerca de 15% com
2.046. Dessa forma, ampliar a leitura mitiga a ausência do domínio, mas
intensifica sua diluição, de modo que o resultado líquido é questão empírica.

**Encaminhamentos.** Três alternativas permanecem em aberto para trabalhos
futuros: (i) ampliar o limite para 2.046 resíduos — valor até o qual o ProtBERT
foi pré-treinado, e que reduziria o truncamento a 4 proteínas em cada conjunto
— tratando-o como condição experimental adicional e não como substituição do
procedimento atual; (ii) extrair o embedding a partir do domínio catalítico
recortado, utilizando as coordenadas anotadas no UniProt; e (iii) empregar
janelas deslizantes sobre a sequência completa, agregando-as posteriormente.

**Limitação correlata (fármacos).** O mesmo mecanismo afeta as moléculas: com
o limite de 128 tokens, 22 dos 2.111 compostos do KIBA são truncados, todos de
massa elevada (mediana de 1.089 Da). No conjunto Davis não há truncamento, pois
o maior SMILES possui 92 caracteres. Verificou-se experimentalmente que a
adoção do limite de 512 tokens altera pouco as representações (cosseno mediano
de 0,988 em relação às originais) e não modifica a organização do espaço.

**Referências desta seção:**
- ÖZTÜRK, H.; ÖZGÜR, A.; OZKIRIMLI, E. DeepDTA: deep drug–target binding
  affinity prediction. *Bioinformatics*, v. 34, n. 17, p. i821–i829, 2018.
  DOI 10.1093/bioinformatics/bty593. — limites de 1.000 (KIBA) e 1.200 (Davis),
  escolhidos para cobrir ≥ 80% das proteínas.
- ELNAGGAR, A. et al. ProtTrans: towards cracking the language of life's code
  through self-supervised deep learning and high performance computing.
  *IEEE TPAMI*, 2021. — pré-treino do ProtBERT com sequências de até 2.048.
- Dados próprios: contagens e medidas registradas neste diário (15/10 e 02/11).

**Onde estão os números deste texto:**
- contagens de truncamento: medidas em `kiba_raw/proteins.txt` e
  `davis_raw/proteins.txt` (02/11);
- as 10 + 13 proteínas e o par DNA-PK × LRRK2: entrada de 15/10, seções
  "Proteínas — pares analisados" e "Achado importante";
- `max_position_embeddings: 40000`: `config.json` do `Rostlab/prot_bert` no
  cache do Hugging Face (02/11);
- teste do limite 512 nos fármacos: `teste_limite_smiles.py` e seção 3c de 15/10.

---

## 02/11/2026 — Seção "Conjuntos de dados" (roteiro do orientador)

O roteiro pedia explicitamente para **não copiar quantidades de artigos sem
verificar se correspondem à versão efetivamente utilizada**. Então medi tudo
nos arquivos baixados e **depois** comparei com o artigo do DeepDTA.
**Resultado: os números do artigo batem exatamente com os nossos arquivos.**

### Verificação (medido × publicado)

| | Medido nos arquivos | Artigo do DeepDTA | Confere? |
|---|---|---|---|
| Davis: fármacos × proteínas | 68 × 442 | "442 proteins and 68 ligands" | sim |
| Davis: interações | 30.056 (matriz cheia, **0 ausentes**) | Tabela 1: 30.056 | sim |
| KIBA: fármacos × proteínas | 2111 × 229 | "229 unique proteins and 2111 unique drugs" | sim |
| KIBA: interações | 118.254 medidas, 365.165 ausentes | Tabela 1: 118.254 | sim |

- **KIBA é esparso:** 118.254 de 483.419 células possíveis = **24,5%** preenchido.
- **Davis é denso:** todas as 30.056 células têm valor.

### Achado importante: 70% dos rótulos do Davis são valor censurado
O arquivo `Y` do Davis traz **Kd em nM** (não transformado): de 0,016 a 10.000.
**20.931 dos 30.056 valores (69,6%) são exatamente 10.000**, que é o teto do
ensaio ("não ligou" / Kd > 10.000 nM), e não uma medida real.

O DeepDTA aplica pKd = −log10(Kd/10⁹) — conferido no código deles
(`source/datahelper.py`, linha 147: `Y = -(np.log10(Y/(math.pow(10,9))))`).
Depois da transformação:

| | valor |
|---|---|
| faixa do pKd | **5,0 a 10,796** |
| mediana | 5,0 |
| no piso 5,0 (censurado) | 20.931 (69,6%) |
| acima de 5,0 (medida real) | 9.125 (30,4%) |

**Por que importa:** quase 70% do Davis é um piso constante. Um modelo pode ter
erro baixo só por acertar esse piso. **Vale reportar métricas separando os
pares censurados dos medidos** — é uma crítica previsível da banca.

### Achado importante 2: existe `ligands_iso.txt`, com estereoquímica
A mesma pasta do DeepDTA que usamos tem **dois** arquivos de ligantes:
`ligands_can.txt` (canônico, **o que usamos**) e `ligands_iso.txt` (isomérico).

| | can (usado) | iso (disponível) |
|---|---|---|
| KIBA: SMILES distintos | 2068 de 2111 | **2111 de 2111** |
| KIBA: com estereoquímica | 0 | 340 |
| Davis: com estereoquímica | 0 | 23 de 68 |

**Isso resolve a limitação dos estereoisômeros registrada em 15/10.** Com o
arquivo isomérico, os 32 grupos de embeddings idênticos (75 fármacos) deixam de
existir: todos os 2111 SMILES ficam distintos. A correção estava na mesma pasta
de onde baixamos os dados, e eu havia anotado em F9 que a saída seria buscar no
ChEMBL/PubChem — **não é necessário**.
- **Ressalva:** o ChemBERTa-zinc pode não ter sido pré-treinado com
  estereoquímica; os tokens `@`, `/`, `\` podem não ter representação útil.
  Antes de adotar, testar se os embeddings dos 32 grupos passam a diferir de
  fato. É um teste barato e vira resultado.
- **Decisão:** manter `ligands_can.txt` no run principal (é o que o DeepDTA
  usa, e preserva a comparabilidade). O isomérico entra como experimento.

### Versão dos conjuntos — o que dá para afirmar
**Não existe número de versão formal.** O que dá para registrar, e que torna o
trabalho reprodutível:
- **Origem:** repositório oficial do DeepDTA, `hkmztrk/DeepDTA`, pasta
  `data/davis/` e `data/kiba/`, ramo `master`.
- **Último commit que alterou `data/`:** `c7f9e7b48cb547b98bf9963388af8ef8126c1847`,
  de **16/07/2019**. Ou seja, os arquivos estão estáveis desde então.
- **Data de obtenção:** KIBA em agosto/2026; Davis em **02/11/2026**.
- Pistas de versão nos próprios nomes de arquivo: o Davis traz
  `drug-target_interaction_affinities_Kd__Davis_et_al.2011v1.txt` (**v1**) e o
  KIBA, `kiba_binding_affinity_v2.txt` (**v2**).
- **Os dois são subconjuntos filtrados, não os dados originais:**
  - **KIBA:** o artigo original (Tang et al., 2014) tem 52.498 compostos × 467
    alvos. A filtragem é de **He et al. (2017), SimBoost**, que manteve só
    fármacos e alvos com **ao menos 10 interações**, chegando a 2111 × 229
    (conferido no texto do DeepDTA).
  - **Davis:** o artigo original (Davis et al., 2011) mediu **72** inibidores;
    o conjunto do DeepDTA tem **68**. O critério dos 4 removidos **não foi
    localizado** no artigo — não afirmar o motivo no TCC sem achar a fonte.
- **Escore KIBA:** o DeepDTA não usa o escore cru. Segundo o artigo, os valores
  foram negados, tomou-se o mínimo dos negados e somou-se o valor absoluto
  desse mínimo a todos. Isso explica a faixa observada (0,0 a 17,2, mediana
  11,5) e o fato de **maior = mais afinidade** — o que também foi confirmado
  empiricamente em 22/10 (fasudil × ROCK e paullonas × GSK-3β).

### TEXTO PARA O ARTIGO — tabela dos conjuntos de dados
> Preenchida com os valores medidos nos arquivos. Conferir a formatação da
> citação conforme a norma adotada (ABNT/outra).

| Conjunto | Fármacos | Proteínas | Interações | Medida de afinidade | Origem dos dados |
|---|---|---|---|---|---|
| **Davis** | 68 | 442 | 30.056 (matriz completa) | Kd (nM) no arquivo; convertida em pKd = −log10(Kd/10⁹), faixa 5,0–10,8. 69,6% dos valores correspondem ao teto do ensaio (Kd = 10.000 nM; pKd = 5,0) | Subconjunto de Davis et al. (2011), obtido do repositório do DeepDTA (`hkmztrk/DeepDTA`, `data/davis/`, commit `c7f9e7b`, acesso em 02/11/2026) |
| **KIBA** | 2.111 | 229 | 118.254 de 483.419 pares possíveis (24,5%) | Escore KIBA pré-processado (negado e deslocado), faixa 0,0–17,2, mediana 11,5; valores maiores indicam maior afinidade | Subconjunto de Tang et al. (2014), filtrado por He et al. (2017) para fármacos e alvos com ≥ 10 interações, obtido do repositório do DeepDTA (`data/kiba/`, mesmo commit; acesso em agosto/2026) |

### TEXTO PARA O ARTIGO — procedimentos de preparação
> Para a subseção de preparação dos dados.

1. **Obtenção.** Os arquivos `ligands_can.txt` (SMILES canônicos),
   `proteins.txt` (sequências de aminoácidos) e `Y` (matriz de afinidade) foram
   obtidos do repositório oficial do DeepDTA.
2. **Desserialização da matriz de afinidade.** A matriz `Y` é distribuída como
   objeto serializado em formato *pickle*, cuja leitura pode executar código
   arbitrário. Adotou-se o seguinte procedimento: inspeção prévia dos opcodes
   com `pickletools`, confirmando referência apenas a `numpy._reconstruct`,
   `numpy.ndarray` e `numpy.dtype`; leitura com desserializador restrito a
   essas três classes; e conversão para o formato `.npy`, que não executa
   código. A ordem de linhas e colunas corresponde à de `ligands_can.txt` e
   `proteins.txt`, preservada nos embeddings.
3. **Valores ausentes.** No KIBA, 365.165 pares não possuem medida e são
   representados como `NaN`, sendo desconsiderados. No Davis não há ausentes.
4. **Truncamento.** As sequências de proteína foram limitadas a 1.000 tokens
   (KIBA) e 1.200 (Davis), e os SMILES a 128 tokens, com descarte do excedente.
   Limitações decorrentes desse procedimento são discutidas na seção de
   limitações.
5. **Pré-processamento para o ProtBERT.** Conforme exigido pelo modelo,
   inseriu-se espaço entre cada aminoácido e os resíduos raros ou ambíguos
   (U, Z, O, B) foram substituídos por X.
6. **Agregação.** O vetor de cada entidade resulta da média dos vetores da
   última camada oculta, ponderada pela máscara de atenção (*mean pooling*),
   descartando-se as posições de preenchimento.

### Pendências desta seção
- [ ] Achar o critério pelo qual o DeepDTA usa 68 dos 72 fármacos do Davis.
- [ ] Confirmar a citação de **He et al. (2017), SimBoost** e acrescentá-la ao
      F11 (é a fonte da filtragem do KIBA e ainda não está lá).
- [ ] Decidir se as métricas do Davis serão reportadas também **sem** os 69,6%
      de pares censurados.

---

## 02/11/2026 — DECISÃO: redução de dimensionalidade sai do TCC

**Decisão da Nicole:** não usar PCA, UMAP nem t-SNE. Os resultados desses três
**não entram no texto do TCC**; os arquivos e scripts **ficam no disco**.
**Entrada do modelo:** embeddings **completos** (768d ChemBERTa, 1024d
ProtBERT), sem redução.

### Constatação: não havia nada para desfazer no caminho do modelo
Conferido antes de mexer: no projeto, PCA/UMAP/t-SNE **só produziam figuras**.
As coordenadas 2D de `embeddings/reduced/` são lidas apenas por
`color_embeddings.py` (gráficos) e por `analise_vizinhos.py` (a figura
`vizinhos_umap.png`). **Nenhuma análise quantitativa dependia delas:** vizinhos,
cosseno, Tanimoto e identidade de sequência sempre usaram o embedding original
— está dito no próprio topo de `analise_vizinhos.py`. Portanto a decisão não
invalida nenhum número já medido.

### Correção de redação (importante)
O docstring de `reduce_dimensionality.py` dizia que o PCA servia de
"pré-processamento (**denoising** + redução de custo)". **Isso era afirmação sem
respaldo:** nada no projeto mediu remoção de ruído. Corrigido no arquivo, com
a correção marcada. Se essa palavra tivesse ido para o TCC, seria uma
afirmação impossível de sustentar numa defesa.

### ⚠ CONFLITO COM PEDIDO DO ORIENTADOR — resolver antes de escrever
A tarefa original do Jack (14/08/2026), copiada no topo deste diário, inclui:

> "extra: um gráfico para visualizar os embeddings dos fármacos e outro das
> proteínas (cada item do dataset é um ponto no espaço do embedding), para
> mostrar visualmente como isso se comporta"

**Esse pedido é exatamente o que o UMAP/t-SNE atendiam.** Tirar a redução do
TCC remove o entregável que ele pediu. **Confirmar com o Jack antes de
escrever.** Três saídas possíveis:
1. **Manter as figuras só como visualização** no capítulo exploratório, sem
   chamá-las de redução de ruído nem de etapa do pipeline. Atende o pedido e
   não compromete nada — era a opção recomendada.
2. **Trocar por visualizações que não projetam em 2D:** histograma das
   similaridades de cosseno, mapa de calor da matriz de similaridade,
   estatísticas de vizinho mais próximo (Tanimoto/identidade vs. aleatório).
   Mostram o comportamento do espaço sem distorcer distâncias. Daria trabalho
   novo, mas são defensáveis e já temos os números.
3. **Deixar de fora e justificar** na seção de metodologia, explicando que
   projeções 2D distorcem distâncias e que a análise foi feita no espaço
   original. Precisa de justificativa escrita, e contraria o pedido.

### O que cai do texto se a decisão valer como está
Dependiam dos mapas 2D (não dos embeddings originais):
- a análise de 07/10 inteira (coloração por propriedades: peso, logP, anéis
  aromáticos, famílias de quinase) e seus grupos descritos a olho;
- a identificação do "grupo isolado" de 6 proteínas (MTOR, PRKDC, LRRK2, ROS1,
  ALK, PASK) e o DBSCAN sobre as coordenadas;
- a observação de que os 22 SMILES truncados caem fora da nuvem principal;
- a correlação entre PC1 e peso molecular;
- a figura `vizinhos_umap.png`.

**Sobrevive integralmente** (foi tudo medido no espaço original):
- toda a análise de vizinhos de 15/10 e 22/10 (cosseno, Tanimoto, identidade,
  correlação dos perfis no KIBA);
- o achado das 10 proteínas com domínio quinase inteiro fora do corte (veio do
  UniProt, não do mapa) e o par DNA-PK × LRRK2;
- os SMILES idênticos de estereoisômeros e o teste do limite 512;
- **o texto de limitação escrito hoje para o artigo** — conferido: não cita
  UMAP, PCA nem t-SNE.

### Pendência
- [ ] Perguntar ao Jack sobre o conflito acima (o gráfico que ele pediu).
- [ ] Se a resposta for manter alguma visualização, decidir entre as opções 1 e 2.

---

## 02/11/2026 — Em que área este trabalho se encaixa (consulta)

A Nicole perguntou qual é "a área de engenharia de software" deste trabalho.
**Não há um nome único** — depende da parte. Mapeamento honesto:

| Parte do trabalho | Nome da área |
|---|---|
| O problema (prever afinidade fármaco–alvo) | **Bioinformática / Quimioinformática**; subárea **DTA prediction** |
| A técnica (ChemBERTa, ProtBERT, transfer learning) | **Aprendizado profundo**; **modelos de linguagem aplicados a biomoléculas** |
| Construir sistemas que têm IA dentro | **Engenharia de Software para IA (SE4AI)** / **AI Engineering** |
| Pipeline, versionamento, reprodutibilidade, deploy | **MLOps** |
| Software feito para pesquisa, com foco em reprodutibilidade | **Research Software Engineering (RSE)** |

**Conferência da área de SE4AI:** CAIN (*International Conference on AI
Engineering – Software Engineering for AI*). A edição de 2026 é no **Rio de
Janeiro**, junto com a ICSE 2026 (12–18/04/2026).

**Alerta importante para o enquadramento do TCC.** A chamada da CAIN 2026 diz
explicitamente que trabalhos "predominantemente de ciência de dados ou de
algoritmos de IA/ML, sem conexão com engenharia de software para sistemas com
IA" são rejeitados sem revisão. **Como está hoje, este TCC é aprendizado de
máquina aplicado, não pesquisa em engenharia de software.** Isso não é defeito
— só não dá para chamar de SE4AI.

Se o curso exigir enquadramento em engenharia de software, os ângulos honestos
disponíveis (e que já saem de trabalho feito) são:
- **RSE/reprodutibilidade:** proveniência dos dados (commit do repositório,
  datas de acesso), registro do ambiente de execução, desserialização segura do
  pickle, decisões de pré-processamento documentadas com o porquê.
- **MLOps:** o pipeline parametrizado por dataset, a separação entre geração de
  embeddings e treino, o versionamento dos artefatos.

**A decidir com o Jack:** qual enquadramento o curso espera.

---

## 05/11/2026 — Seção 3.4 (ChemBERTa): fatos medidos. DECISÕES AINDA ABERTAS

A Nicole pediu para **pensar junto antes de implementar**. Esta entrada
registra só os **fatos conferidos**; as decisões ficam no fim, em aberto.

### Ficha do modelo (lida do `config.json` em cache)
| Item | Valor |
|---|---|
| Checkpoint | `seyonec/ChemBERTa-zinc-base-v1` |
| Arquitetura | RoBERTa (`RobertaForMaskedLM`), **6 camadas**, 12 cabeças |
| Dimensão oculta | **768** |
| Vocabulário | **767 tokens** |
| `max_position_embeddings` | 514 |
| Tokenizador | `RobertaTokenizer` (BPE), especiais `<s> </s> <unk> <pad> <mask>` |

**Correção de nomenclatura:** o ChemBERTa é RoBERTa, então os marcadores são
`<s>` e `</s>` — **não** `[CLS]`/`[SEP]`. Estes últimos são do ProtBERT (BERT).
Não trocar os nomes no texto do TCC.

### Tokenização dos SMILES (medido nos 2111)
- Tokens por SMILES, **incluindo** os dois especiais: mínimo 16, **mediana 46**,
  máximo 502.
- Truncados em 128: **22 de 2111** (consistente com 15/10).

### Como o vetor final é obtido (conferido no código)
`embed_batch()` faz média da **última camada oculta** ponderada pela
`attention_mask`. Consequência precisa, que o roteiro pede para esclarecer:
- **tokens de preenchimento (`<pad>`): excluídos** — a máscara é 0 neles;
- **tokens especiais (`<s>`, `</s>`): INCLUÍDOS** na média — a máscara é 1 neles.

**Peso dos dois especiais na média:** mediana **4,3%**, pior caso **12,5%**
(SMILES mais curto, 16 tokens), melhor caso 1,6%.

### Verificação empírica (feita hoje)
| Comparação | Cosseno |
|---|---|
| média atual × média **sem** os especiais | **0,9984** |
| média atual × vetor do token `<s>` sozinho | **0,5394** |
| média atual × embedding salvo em agosto | **1,000000** |

Três leituras:
1. **Incluir ou não os especiais quase não muda nada** (0,9984). Dá para
   declarar a escolha e mostrar que ela é imaterial — com número.
2. **Média × `<s>` são representações muito diferentes** (0,54). Ou seja, a
   escolha da estratégia de agregação **importa de verdade**. Isso confirma a
   limitação já listada em F9 ("mean pooling não comparado com `[CLS]`").
3. **Os embeddings de agosto são reproduzíveis** com o modelo em cache hoje
   (cosseno 1,000000 no item testado).

### Armazenamento (conferido)
- `embeddings/drug_embeddings.npy`: `(2111, 768)`, **float32**, 6,5 MB.
- `embeddings/protein_embeddings.npy`: `(229, 1024)`, float32, 0,9 MB.
- A ordem das linhas corresponde a `drug_ids.json` / `protein_ids.json`.

### Congelamento e reuso (conferido)
- **Congelado:** `torch.no_grad()` + `.eval()`; nenhum parâmetro é atualizado.
  Não houve ajuste fino em nenhum momento.
- **Calculado uma vez e reutilizado:** já é o desenho atual. São 2111 vetores
  de fármaco calculados uma única vez; os pares vêm da matriz `Y`, que indexa
  esses vetores. **Consequência a declarar:** como os vetores são
  pré-calculados e congelados, o codificador **não pode** ser ajustado durante
  o treino. É ganho de custo com perda de flexibilidade.

### Pendência de reprodutibilidade encontrada
- O código chama `from_pretrained` **sem fixar `revision`**. Há **dois
  snapshots** de cada modelo no cache local, então a versão exata usada em
  agosto não é identificável só pelo cache. O teste acima sugere que o
  resultado se reproduz, mas o certo é **fixar o hash da revisão** no código.
- `generate_Embeddings.py` carrega o ProtBERT com `force_download=True`, o que
  **rebaixa qualquer cache e rebaixa a reprodutibilidade** (pode trazer versão
  nova). Era contorno para um problema de tokenizer; reavaliar.

### DECISÕES ABERTAS (discutir antes de implementar)
1. Tokens especiais na média: declarar como está (com o 0,9984) ou regerar sem?
2. Estratégia de agregação: só declarar a média, ou gerar também a versão `<s>`
   e comparar depois do treino? (cosseno 0,54 entre elas — não é detalhe)
3. Checkpoint: manter o `ChemBERTa-zinc-base-v1` (6 camadas, 100 mil moléculas
   no pré-treino) ou acrescentar um checkpoint mais recente como comparação?
4. Fixar `revision` dos dois modelos e remover o `force_download`?

### 05/11 — Decisão 3 (checkpoint do ChemBERTa): levantamento

**Surpresa 1: o tokenizador atual PRESERVA estereoquímica.** Testado hoje:

```
(S) C[C@H](N)C(=O)O   -> ['C','[','C','@','H','](','N',')','C','(=','O',')','O']
(R) C[C@@H](N)C(=O)O  -> ['C','[','C','@@','H','](','N',')','C','(=','O',')','O']
```

`@` e `@@` são **tokens distintos** no vocabulário (e `/` e `\` também). Ou
seja, o `ChemBERTa-zinc-base-v1` **vê** a diferença entre enantiômeros.
- **Consequência:** a ideia de usar `ligands_iso.txt` (02/11) é viável — o
  modelo não descarta a informação na tokenização. Falta testar se os
  embeddings de fato passam a diferir.
- **Ressalva encontrada na literatura:** um estudo relata que o tokenizador do
  **ChemBERTa-2** colapsa `[C@@H]` e `[C@H]` em `C`, perdendo a quiralidade.
  Isso **não** se aplica ao nosso checkpoint (testado acima), mas se aplicaria
  caso migrássemos para o ChemBERTa-2. Verificar antes de trocar.

**Surpresa 2: o ChemBERTa-2 (77M) é um modelo MENOR que o nosso.**
Configurações lidas direto do Hugging Face, sem baixar pesos:

| Checkpoint | dim | camadas | vocab | Pré-treino |
|---|---|---|---|---|
| **`seyonec/ChemBERTa-zinc-base-v1`** (atual) | **768** | **6** | 767 | ~100 mil (ZINC) |
| `seyonec/PubChem10M_SMILES_BPE_450k` | **768** | **6** | 52.000 | **10 milhões** (PubChem) |
| `DeepChem/ChemBERTa-77M-MLM` | 384 | 3 | 600 | **77 milhões** (PubChem) |
| `DeepChem/ChemBERTa-77M-MTR` | 384 | 3 | 600 | 77 M + 200 descritores RDKit |

Ou seja, migrar para o ChemBERTa-2 significa **trocar capacidade por dados**:
3 camadas em vez de 6 e **384 dimensões em vez de 768**. Não é "atualizar para
um modelo melhor"; é mudar três variáveis ao mesmo tempo (dados, tamanho,
dimensão de saída), além de obrigar a refazer tudo que depende de 768d.

**O `PubChem10M_SMILES_BPE_450k` é a comparação limpa:** mesma arquitetura,
mesma dimensão de saída (768), **100× mais dados de pré-treino**. Isola uma
variável só — o corpus — e entra como substituto direto, sem mexer no resto.

**Sobre MLM × MTR (se o ChemBERTa-2 for considerado):** a literatura está
**dividida**. O artigo do ChemBERTa-2 relata MTR melhor em tarefas derivadas;
um estudo independente de inibição de HIV achou o contrário (AUROC 0,793 do MLM
contra 0,733 do MTR). **Não assumir que MTR é melhor.**

**Referência:** AHMAD, W. et al. ChemBERTa-2: towards chemical foundation
models. arXiv:2209.01712, 2022.

**Recomendação (a decidir com a Nicole):** manter o `zinc-base-v1` no run
principal — é o que já está gerado, documentado e reproduzível. Se houver
espaço para **um** experimento extra de checkpoint, usar o
`PubChem10M_SMILES_BPE_450k`, por ser substituto direto e isolar a variável.
Deixar o ChemBERTa-2 de fora, ou só citar no texto como trabalho futuro.

### 05/11 — Decisão 4 implementada: revisões fixadas
**Pergunta da Nicole:** usar a mesma versão referenciada no TCC, mas aceitar
atualização se não piorar — querendo saber o que mudaria.

**Resposta: nada mudou. Não há atualização para avaliar.** Conferido na API do
Hugging Face em 05/11/2026:

| Modelo | Revisão atual no Hub | Última modificação | Está no cache local? |
|---|---|---|---|
| `seyonec/ChemBERTa-zinc-base-v1` | `761d6a18cf99db371e0b43baf3e2d21b3e865a20` | **20/05/2021** | sim |
| `Rostlab/prot_bert` | `7a894481acdc12202f0a415dd567f6cfdb698908` | **16/11/2023** | sim |

As duas últimas modificações são **anteriores** à geração dos embeddings
(18/08/2026). Ou seja, a versão que a Nicole usou **já é a mais recente**.
Não existe versão nova, então não há ganho nem risco a pesar.

**Sobre os "dois snapshots" de cada modelo** (dúvida levantada em 02/11): não
são versões diferentes do modelo. O segundo contém **apenas
`model.safetensors`** — é a conversão automática dos pesos para o formato
safetensors, que o Hub mantém em uma referência separada. Ambos foram criados
em 18/08/2026, no mesmo dia. **Não havia ambiguidade de versão.**

**Implementado em `generate_Embeddings.py`:**
1. Constantes novas `CHEMBERTA_REVISION` e `PROTBERT_REVISION` com os hashes
   acima, passadas em todos os `from_pretrained`.
2. **`force_download=True` removido** do carregamento do ProtBERT. Ele
   rebaixava o cache a cada execução e abria a porta para baixar uma versão
   diferente — exatamente o risco que a revisão fixa evita. Testado sem ele:
   carrega corretamente (`BertTokenizer`, vocab 30, hidden 1024).

**Para citar no TCC:** os checkpoints devem ser identificados por nome **e
hash de revisão**, não só pelo nome. Ex.: `seyonec/ChemBERTa-zinc-base-v1`
(revisão `761d6a1`).

### 05/11 — Decisões 1 e 2 fechadas (com experimento)

#### Decisão 1: tokens especiais — manter como está
**Decisão da Nicole:** fazer o menos custoso e **deixar claro que foi por causa
do grau de diferença mínimo**.

**Implementado:** nada muda no pipeline. Os tokens `<s>` e `</s>` continuam
**incluídos** na média (a `attention_mask` é 1 neles) e o preenchimento
`<pad>` continua **excluído** (máscara 0). A justificativa está comentada no
código de `compara_pooling.py`.

**Texto para o artigo:** "A agregação inclui os dois tokens especiais (`<s>` e
`</s>`) e exclui os tokens de preenchimento. Verificou-se que excluir também os
tokens especiais produz representações praticamente idênticas (similaridade de
cosseno de 0,9984 em relação às adotadas), razão pela qual se manteve a forma
mais simples, sem recálculo dos vetores."

#### Decisão 2: média × token `<s>` — EXPERIMENTO FEITO, a média vence
**Script novo:** `compara_pooling.py`. **Saída:** `resultados/compara_pooling.json`
e `embeddings/drug_embeddings_cls.npy`. Roda em ~1 min (CPU).

**Correção de critério, antes de rodar.** A Nicole pediu "ver qual gera um
cosseno mais próximo de 1". Isso **não é critério válido**: cosseno é sempre
comparação entre duas coisas, e **não existe um vetor de referência correto da
molécula** para servir de alvo. Comparar média com `<s>` dá um número único
(0,54), não um vencedor. Critério adotado no lugar: comparar cada estratégia
com uma **verdade externa**, usando as mesmas três medidas de 15/10.

**Resultados (2111 fármacos, mesmos pares aleatórios para as duas):**

| Medida (maior = melhor) | **média dos tokens** | token `<s>` | aleatório |
|---|---|---|---|
| Tanimoto do vizinho mais próximo | **0,518** | 0,481 | 0,121 |
| Spearman cosseno × Tanimoto | **0,402** | 0,187 | — |
| Correlação do perfil KIBA do vizinho | **0,698** | 0,662 | 0,124 |
| (cosseno médio entre todos os pares) | 0,894 | 0,765 | — |

**Conclusão: a média vence nas três.** A diferença decisiva é o Spearman —
**0,402 contra 0,187**, mais que o dobro. Essa medida responde "quando o
embedding diz 'parecidos', a química concorda?". Com o `<s>`, concorda muito
menos.

Observação: o `<s>` tem cosseno médio geral mais baixo (0,765 × 0,894), isto é,
é **menos anisotrópico** — o que poderia parecer vantagem. Mas as medidas
externas mostram que esse espaço "mais espalhado" está organizado pior. Boa
ilustração de que anisotropia baixa, por si, não é qualidade.

**Bônus de reprodutibilidade:** a estratégia da média reproduziu os embeddings
oficiais de agosto com **desvio máximo 0,00e+00** — bit a bit idênticos. Isso
confirma, de forma mais forte que o teste de 02/11, que a revisão fixada é a
mesma usada na geração original.

**Ressalva a declarar no TCC:** as três medidas são **proxy**. Elas indicam qual
representação organiza melhor o espaço, mas a resposta definitiva para a tarefa
de DTA só vem do treino com cada versão. Como as três apontam na mesma direção,
a escolha da média está justificada por evidência, não por conveniência.

**Texto para o artigo:** "A representação molecular foi obtida pela média das
representações dos tokens válidos produzidos pela última camada do modelo. Essa
estratégia foi comparada à alternativa de utilizar exclusivamente o vetor do
token inicial (`<s>`), que produz representações substancialmente distintas
(similaridade de cosseno de 0,539 entre as duas, para a mesma molécula). A
média mostrou-se superior nas três medidas de validação externa adotadas:
similaridade estrutural do vizinho mais próximo (0,518 contra 0,481 de
Tanimoto), concordância entre similaridade no espaço de representação e
similaridade estrutural (ρ de Spearman de 0,402 contra 0,187) e similaridade
dos perfis de afinidade do vizinho mais próximo (0,698 contra 0,662). Adotou-se,
portanto, a média."

#### Pendência
- [ ] Rodar a mesma comparação para as **proteínas** (ProtBERT). Custo maior:
      ~29 min de ProtBERT em CPU, mais os alinhamentos de sequência. As medidas
      externas equivalentes são identidade de sequência e perfil no KIBA.

### 05/11 — Experimento: 3 variantes do lado dos fármacos
**Script:** `compara_variantes_farmaco.py`. **Saída:**
`resultados/compara_variantes_farmaco.json`, mais
`embeddings/drug_embeddings_iso.npy` e `embeddings/drug_embeddings_pubchem10m.npy`.
Rodou em ~10 min (quase tudo download do PubChem10M, 336 MB).

**Terminologia (a Nicole perguntou).** Os nomes dos arquivos do DeepDTA vêm da
nomenclatura antiga do PubChem:
- **SMILES canônico** (`ligands_can.txt`): forma padronizada, **sem**
  estereoquímica. É o que o projeto usa.
- **SMILES isomérico** (`ligands_iso.txt`): **com** os marcadores de
  estereoquímica (`@`, `@@`, `/`, `\`).
- Atenção: "canônico" e "isomérico" **não são opostos** em geral — existe SMILES
  canônico *e* isomérico ao mesmo tempo. Nestes arquivos específicos é que um
  tem estereoquímica e o outro não.

**Régua externa:** fingerprints de Morgan do SMILES **canônico** nas três
variantes, para não medir cada uma com régua diferente.

| Variante | Tanimoto viz. | Spearman cos×Tani | Perfil KIBA viz. | cos. médio geral |
|---|---|---|---|---|
| A. zinc-base-v1 + canônico (**atual**) | 0,518 | 0,402 | 0,698 | 0,894 |
| B. zinc-base-v1 + isomérico | 0,510 | 0,415 | 0,692 | 0,882 |
| **C. PubChem10M + canônico** | **0,554** | **0,455** | **0,738** | 0,797 |

Checagem específica da estereoquímica (cosseno **dentro** dos 32 grupos que
tinham SMILES canônico idêntico):

| Variante | grupos | cosseno intragrupo | pares ainda idênticos |
|---|---|---|---|
| A (atual) | 32 | 1,0000 | **75 de 75** |
| **B (isomérico)** | 32 | 0,9875 | **0 de 75** |
| C | 32 | 1,0000 | 75 de 75 |

#### Leitura
1. **O checkpoint com mais pré-treino vence nas três medidas** (variante C):
   Tanimoto 0,554 × 0,518; Spearman 0,455 × 0,402; perfil KIBA 0,738 × 0,698.
   Melhora consistente, com a **mesma arquitetura e a mesma dimensão (768)** —
   só muda o corpus (10 M do PubChem × 100 mil do ZINC). É evidência direta de
   que o pré-treino do checkpoint atual é um gargalo real.
2. **O SMILES isomérico resolve a duplicação por completo:** de 75 pares
   idênticos para **zero**. O cosseno intragrupo cai de 1,0000 para 0,9875.
   Ou seja, a limitação dos estereoisômeros (15/10) **tem correção disponível**.
3. **Mas o ganho da variante B não aparece nas três medidas** (0,510 / 0,415 /
   0,692, praticamente empatado com A). **Isso era esperado, por construção:**
   as fingerprints de Morgan usadas como régua **não incluem quiralidade**,
   então a régua é cega justamente para a informação que B acrescenta. O
   argumento para adotar B não é melhorar essas métricas — é **remover um piso
   de erro que o modelo nunca poderia vencer** (75 fármacos com entrada
   idêntica e afinidade diferente).
4. **Anisotropia:** a variante C tem cosseno médio geral mais baixo (0,797 ×
   0,894) **e** é melhor nas medidas externas. Contraste interessante com o
   caso do token `<s>` (decisão 2), onde anisotropia menor vinha com qualidade
   pior. Conclusão: anisotropia não é, por si, indicador de qualidade — para
   qualquer lado.

#### Pendência imediata
- [ ] **Variante D: PubChem10M + isomérico** (combinar os dois ganhos). Não foi
      testada. Agora é barata (~1 min, modelo já em cache). É a candidata mais
      promissora.
- [ ] Decidir se a troca de checkpoint entra no run principal ou como
      experimento comparativo. **Atenção à comparabilidade:** o DeepDTA não usa
      ChemBERTa nenhum, então trocar de checkpoint não quebra a comparação com
      o baseline — diferente do caso do truncamento. Isso favorece adotar o
      melhor checkpoint no run principal.

### 05/11 — Variante D (PubChem10M + isomérico): resultado final das 4

| Variante | Tanimoto viz. | Spearman cos×Tani | Perfil KIBA viz. | cos. médio | pares ainda idênticos |
|---|---|---|---|---|---|
| A. zinc-base-v1 + canônico (**atual**) | 0,518 | 0,402 | 0,698 | 0,894 | **75 de 75** |
| B. zinc-base-v1 + isomérico | 0,510 | 0,415 | 0,692 | 0,882 | 0 de 75 |
| C. PubChem10M + canônico | **0,554** | **0,455** | **0,738** | 0,797 | 75 de 75 |
| **D. PubChem10M + isomérico** | 0,549 | 0,452 | 0,733 | 0,793 | **0 de 75** |

Cosseno dentro dos 32 grupos antes duplicados: A 1,0000 | B 0,9875 |
C 1,0000 | **D 0,9744**.

#### Leitura
1. **C e D estão praticamente empatadas.** As diferenças (0,005 nas três
   medidas) são **uma ordem de magnitude menores** que o ganho de A para C
   (0,036 a 0,053). **Não foi testada significância estatística** — tratar C e
   D como equivalentes nessas métricas, e **não** afirmar que C é melhor.
2. **O padrão do isomérico é consistente:** A→B e C→D custam ~0,005 nas
   medidas e resolvem 75 pares. Como já explicado, a régua (fingerprint de
   Morgan) é **cega a quiralidade**, então ela não premia a informação nova e
   só "sente" os tokens a mais. Esse custo é artefato da régua, não perda real.
3. **O modelo melhor pré-treinado usa MAIS a estereoquímica:** o cosseno
   intragrupo cai mais em D (0,9744) que em B (0,9875). Faz sentido: tendo
   visto 10 M de moléculas, ele aprendeu melhor o que `@` significa.
4. **Recomendação: variante D.** Fica com todo o ganho do pré-treino maior e
   ainda remove o piso de erro dos 75 fármacos com entrada idêntica. A escolha
   entre C e D deve se apoiar no argumento da duplicação, **não** nos números
   das três medidas, que não as distinguem.

#### ⚠ Consequência de adotar D (decidir antes de implementar)
Trocar a configuração oficial dos fármacos **invalida as análises exploratórias
do lado dos fármacos** que estão documentadas aqui (15/10 e 22/10): os pares de
vizinhos (Purvalanol A/B, Kenpaullone/Azakenpaullone, palbociclibe, entrectinibe
etc.), o Tanimoto médio do vizinho, a correlação dos perfis. Tudo isso foi
medido com a variante A.
- **Não invalida** nada do lado das proteínas, nem o achado do truncamento, nem
  a seção de conjuntos de dados.
- **Opções:** (a) refazer a análise de vizinhos dos fármacos com D — viável, o
  cache de PubChem/ChEMBL já existe; (b) manter A no capítulo exploratório e D
  no modelo, deixando claro no texto — mais confuso; (c) manter A como oficial e
  reportar C/D só como experimento.
- **Recomendado: (a).** O custo é baixo e o texto fica coerente.

#### Pendência
- [ ] Decidir entre (a), (b) e (c) acima.
- [ ] Se for (a): atualizar `generate_Embeddings.py` (checkpoint + `ligands_iso.txt`)
      e rodar de novo `analise_vizinhos.py`.
- [ ] A troca de checkpoint **não** afeta a comparação com o DeepDTA (ele não
      usa ChemBERTa), diferente do caso do truncamento.
- [ ] Verificar se o Davis também tem o problema de duplicação (lá os 68 SMILES
      já são distintos no canônico, então provavelmente não — confirmar).

### 10/11 — O que o DeepDTA faz, e RECOMENDAÇÃO REVISTA

**Pergunta da Nicole:** o DeepDTA tem essa alteração também, ou eu encontrei agora?
**Resposta: encontrei agora.** Conferido no código deles.

#### 1. A questão do checkpoint NÃO EXISTE para o DeepDTA
O DeepDTA **não usa modelo pré-treinado nenhum**. Ele usa CNN de nível de
caractere, treinada do zero com os próprios dados do KIBA/Davis. Portanto
"qual ChemBERTa usar" é uma pergunta que só o nosso trabalho tem.
- **Consequência:** trocar de checkpoint **não quebra a comparação** com o
  baseline. Não há com o que ser consistente.

#### 2. A questão do SMILES isomérico: o DeepDTA ESCOLHEU o canônico
`source/datahelper.py`, linha 142:
```python
ligands = json.load(open(fpath+"ligands_can.txt"), object_pairs_hook=OrderedDict)
```
Eles leem **`ligands_can.txt`**, o sem estereoquímica — apesar de o
`ligands_iso.txt` estar na **mesma pasta** do repositório deles desde 2019.
Ou seja: foi uma escolha (ou descuido) deles, e nós a herdamos sem saber.

#### ⚠ Isso muda a recomendação que eu dei em 05/11
Em 05/11 recomendei a variante D (PubChem10M + isomérico) para o run
principal. **Estava incompleto**, porque eu não tinha verificado qual arquivo o
DeepDTA usa. Com esse dado, vale o mesmo raciocínio já aceito para o
truncamento (02/11): **se o nosso modelo receber mais informação que o
baseline, um ganho de desempenho pode vir da informação extra, e não da troca
de CNN por transformer.** Os dois casos são diferentes entre si:

| Mudança | Quebra a comparação com o DeepDTA? | Por quê |
|---|---|---|
| Trocar o checkpoint do ChemBERTa | **Não** | o DeepDTA não usa checkpoint algum |
| Trocar canônico → isomérico | **Sim** | o DeepDTA usa o canônico; o isomérico dá informação a mais |

**Recomendação revista:**
- **Run principal: variante C** (PubChem10M + **canônico**). Pega o ganho do
  pré-treino (Tanimoto 0,554 × 0,518 etc.) **sem** dar ao nosso modelo uma
  entrada mais rica que a do baseline.
- **Experimento separado: variante D** (isomérico). Reportado como "quanto se
  ganha a mais ao não descartar a estereoquímica". Vira resultado próprio.
- **`MAX_LEN_DRUG`:** com o canônico, 22 moléculas são cortadas em 128. Subir
  para 512 zera isso e **não** quebra comparabilidade (o DeepDTA corta em 100
  *caracteres*, bem mais agressivo que os nossos 128 *tokens*). Recomendado
  subir.

#### 3. Possível contribuição original do TCC
A perda de estereoquímica no `ligands_can.txt` afeta **o DeepDTA também** — eles
simplesmente nunca mediram. Nós medimos: **32 grupos, 75 fármacos** com
embedding idêntico e afinidade diferente (diferença mediana de 0,64 e máxima de
2,78, contra desvio padrão geral de 0,84 no KIBA).
- Isso é mais forte **documentado e quantificado** do que silenciosamente
  corrigido. Enquadrar como: "identificamos e quantificamos um piso de erro
  presente no protocolo padrão da área, e mostramos que ele é removível".
- **A verificar antes de afirmar originalidade:** fazer um levantamento se
  algum trabalho da área já aponta isso. Não afirmar "somos os primeiros" sem
  essa busca.

---

## 10/11/2026 — SEÇÃO 3.4 FECHADA (as 4 decisões)

**Decisão da Nicole:** concordou com a recomendação final. Nenhuma troca no
pipeline; os experimentos viram resultado no texto.

| Decisão | Resolução | Mexe no pipeline? |
|---|---|---|
| 1. Tokens especiais na média | **Manter incluídos.** Justificar pelo cosseno 0,9984 | não |
| 2. Média × token `<s>` | **Manter a média**, agora com evidência (vence nas 3 medidas) | não |
| 3. Checkpoint | **Manter `ChemBERTa-zinc-base-v1`.** O `PubChem10M` é melhor, mas **não tem model card** — reportar como resultado, não adotar | não |
| 4. Reprodutibilidade | **Revisões fixadas** e `force_download` removido | sim (feito em 05/11) |

### Por que NÃO trocar o checkpoint (o dado que decidiu)
Conferido em 10/11 nos model cards:
- **`seyonec/ChemBERTa-zinc-base-v1`** — model card completo: 100 mil SMILES do
  **ZINC**, RoBERTa, **5 épocas**, **loss final 0,398**, tokenizador ByteLevel.
  Citável.
- **`seyonec/PubChem10M_SMILES_BPE_450k`** — `README.md` **não existe**
  (`Entry not found`). Sem documentação de corpus, épocas, loss ou protocolo. O
  "10M" e o "450k" vêm **do nome do arquivo**, não de documentação.

Adotar como método principal um artefato sem documentação de treino é fraco em
trabalho acadêmico: não há o que citar sobre como foi produzido. O ganho medido
(Tanimoto 0,554 × 0,518) é real, mas **se aproveita melhor como achado** do que
como troca. Assim o experimento rende conteúdo sem criar dependência frágil.

**Nota de honestidade:** mudei de recomendação duas vezes nesta thread (05/11
sugeri a variante D; depois a C; agora nenhuma). Os motivos foram fatos
descobertos em sequência: (a) o DeepDTA usa `ligands_can.txt`, logo trocar para
isomérico quebraria a comparação; (b) o checkpoint alternativo não tem model
card. Fica registrado para não parecer indecisão sem causa.

---

### TEXTO PARA O ARTIGO — 3.4 Extração de representações moleculares
> Cobre os sete itens do roteiro. Conferir normalização das citações.

A extração das representações moleculares utilizou o modelo **ChemBERTa**
(CHITHRANANDA; GRAND; RAMSUNDAR, 2020), na variante
`seyonec/ChemBERTa-zinc-base-v1`, fixada na revisão `761d6a1` do repositório
Hugging Face. Trata-se de um modelo de arquitetura RoBERTa com seis camadas,
768 dimensões ocultas e vocabulário de 767 tokens, pré-treinado por
modelagem de linguagem mascarada sobre aproximadamente 100 mil cadeias SMILES
do conjunto ZINC. A identificação da revisão, e não apenas do nome do modelo,
assegura que execuções futuras utilizem exatamente os mesmos pesos.

As cadeias SMILES foram obtidas do arquivo `ligands_can.txt` dos conjuntos
redistribuídos pelo DeepDTA, em sua forma canônica — a mesma empregada pelo
trabalho de referência. A tokenização utilizou o tokenizador associado ao
próprio checkpoint (`RobertaTokenizer`, de subpalavras por BPE). As cadeias
apresentaram de 16 a 502 tokens, com mediana de 46.

O comprimento máximo foi fixado em 128 tokens, com descarte do excedente,
resultando no truncamento de 22 das 2.111 moléculas do KIBA; no conjunto Davis
não houve truncamento, pois a maior cadeia possui 92 caracteres. Os tokens de
preenchimento necessários à formação dos lotes foram excluídos de todo cálculo
subsequente por meio da máscara de atenção.

A representação final de cada molécula foi obtida pela **média das
representações dos tokens válidos produzidos pela última camada oculta** do
modelo, ponderada pela máscara de atenção. Os dois tokens especiais da
arquitetura (`<s>` e `</s>`) foram mantidos na média; verificou-se que sua
exclusão produz representações praticamente idênticas às adotadas
(similaridade de cosseno de 0,9984), razão pela qual se preservou a formulação
mais simples. Essa estratégia foi comparada à alternativa de empregar
exclusivamente o vetor do token inicial, que produz representações
substancialmente distintas (similaridade de cosseno de 0,539 para a mesma
molécula) e inferior nas três medidas de validação externa adotadas:
similaridade estrutural do vizinho mais próximo (0,518 contra 0,481 de
Tanimoto), concordância entre proximidade no espaço de representação e
similaridade estrutural (ρ de Spearman de 0,402 contra 0,187) e similaridade
entre os perfis de afinidade de vizinhos mais próximos (0,698 contra 0,662).
Adotou-se, portanto, a média.

Cada molécula é assim representada por um vetor de **768 dimensões**. Os
vetores foram armazenados em formato `.npy` (precisão simples), em matriz de
2.111 × 768 para o KIBA, acompanhados de um arquivo com a lista ordenada de
identificadores, de modo que a i-ésima linha da matriz corresponde ao i-ésimo
identificador. Os parâmetros do ChemBERTa permaneceram **congelados** em todo o
processo: o modelo foi utilizado exclusivamente em modo de inferência, sem
qualquer ajuste fino.

Como um mesmo fármaco participa de múltiplos pares fármaco–proteína, sua
representação é calculada **uma única vez** e reutilizada em todas as
ocorrências, por indexação. Essa estratégia reduz o custo computacional sem
alterar o desenho experimental. Registra-se, como contrapartida, que
representações pré-calculadas e congeladas impedem o ajuste do codificador
durante o treinamento do preditor.

#### Trecho para a discussão/limitações (o experimento do checkpoint)
Avaliou-se ainda o efeito do corpus de pré-treino sobre a qualidade das
representações. Um checkpoint de arquitetura idêntica — mesma profundidade e
mesma dimensionalidade de saída — pré-treinado sobre aproximadamente 10 milhões
de moléculas do PubChem (`seyonec/PubChem10M_SMILES_BPE_450k`) produziu
representações superiores nas três medidas adotadas (Tanimoto do vizinho mais
próximo de 0,554 contra 0,518; ρ de Spearman de 0,455 contra 0,402;
similaridade de perfis de afinidade de 0,738 contra 0,698). Esse resultado
indica que o corpus de pré-treino do checkpoint adotado constitui fator
limitante das representações. Optou-se, no entanto, por não substituí-lo, uma
vez que o checkpoint alternativo não dispõe de documentação do procedimento de
treinamento, o que impediria sua caracterização adequada neste trabalho. A
substituição fica registrada como encaminhamento para trabalhos futuros.

### Pendência remanescente da 3.4
- [ ] **`MAX_LEN_DRUG`: 128 → 512?** Independente das 4 decisões acima. Hoje
      corta 22 moléculas; com 512, zero (a maior tem 502 tokens). **Não quebra
      a comparação com o DeepDTA** (eles truncam em 100 *caracteres*, bem mais
      agressivo). Já testado em 15/10: muda pouco os vetores (cosseno mediano
      0,988) e não altera a organização do espaço. Custo: ~2 min + refazer a
      análise de vizinhos dos fármacos. **Era recomendação de 15/10 fazer antes
      do treino.** Decidir.

---

## 14/11/2026 — MAX_LEN_DRUG: 128 → 512 (feito)

**Decisão da Nicole:** subir, com os motivos registrados e a justificativa do
valor escolhido. Era pendência recomendada desde 15/10 ("fazer antes de treinar
o modelo"), reaberta em 10/11.

### Por que subir (3 motivos, medidos)
1. **Corrigia dado incompleto.** Com 128 tokens, 22 das 2111 moléculas do KIBA
   eram truncadas, todas grandes. No pior caso (`CHEMBL409397`, SMILES de 590
   caracteres / 502 tokens) apenas ~25% da molécula era lido — o vetor dela
   vinha de um quarto da informação. No Davis nada era cortado.
2. **Custo praticamente nulo.** O tokenizador usa **padding dinâmico**
   (`padding=True` preenche até a maior sequência **do lote**, não até
   `max_length`), então subir o teto só encarece os lotes com moléculas longas.
   Rodou em ~1 min.
3. **Não quebra a comparação com o DeepDTA** (detalhado abaixo).

### Por que exatamente 512 — dois limites coincidem
| Limite testado | Moléculas ainda cortadas |
|---|---|
| 128 (antes) | 22 |
| 256 | 1 |
| 384 | 1 |
| **512** | **0** |

- **Teto da arquitetura:** o `config.json` do ChemBERTa tem
  `max_position_embeddings = 514`; o RoBERTa reserva 2 posições, logo **512 é o
  maior comprimento que o modelo aceita**. Não dá para subir mais.
- **Suficiência:** o maior SMILES do KIBA tem **502 tokens**, logo 512 basta
  para todos.
- **Não há compromisso a fazer:** o máximo possível é também o necessário. Isso
  é o que justifica o valor; não foi escolha arbitrária nem "número redondo".

### Por que não quebra a comparação com o DeepDTA
O DeepDTA codifica **por caractere** (cada caractere → um inteiro de uma tabela
fixa) e trunca em **100 caracteres** no KIBA. Nós codificamos **por token
(BPE)**, onde um token pode cobrir vários caracteres (`ccccc` é 1 token). **As
unidades não são comparáveis**: 128 tokens ≠ 128 caracteres.

Medido em caracteres de molécula efetivamente lidos:

| Configuração | Moléculas cortadas | Caracteres lidos (média) |
|---|---|---|
| DeepDTA (100 caracteres) | **57** de 2111 | 56,7 |
| Nós, antes (128 tokens) | 22 de 2111 | 57,6 |
| **Nós, agora (512 tokens)** | **0** | **58,1** |

- O DeepDTA **corta mais moléculas que nós** (57 × 22), antes e depois da troca.
- A molécula completa tem 58,1 caracteres de média. A diferença entre as três
  configurações é de ~1,4 caractere, ou **~2%**. Não há ganho de informação
  relevante — apenas parada de descarte.
- **Distinção importante** (ver 10/11): subir o limite dá acesso à **mesma**
  informação que o DeepDTA tem; trocar para SMILES isomérico daria um **campo**
  que o arquivo deles não tem. Só o segundo quebraria a comparação. É por isso
  que um foi feito e o outro não.

### O que mudou de fato (medido após regerar)
| | |
|---|---|
| Formato da matriz | `(2111, 768)` — **igual** ao anterior |
| Vetores **idênticos** ao anterior | **2089 de 2111** |
| Vetores que mudaram | **22** (exatamente as que eram truncadas) |
| Cosseno com o anterior, nos 22 | mediana **0,9883**, pior **0,8410** |
| Pior caso | `CHEMBL409397` (590 caracteres) |

Isso **reproduz exatamente** o teste de 15/10 (mediana 0,988, pior 0,841) —
validação cruzada de que aquele experimento estava correto.

**Nenhum par documentado foi afetado.** Conferido um a um: Purvalanol A/B,
Kenpaullone, Azakenpaullone, palbociclibe, entrectinibe, fasudil e cafeína
têm vetores **idênticos** aos de antes. A única molécula citada no diário que
mudou é a **suramina**, que aparecia como exemplo de molécula truncada (e não
como par analisado). Ou seja, os exemplos do TCC continuam valendo.

### Implementação
- `generate_Embeddings.py`: `MAX_LEN_DRUG = 512`, com os três motivos e a
  justificativa do valor comentados no próprio código.
- **Opção nova `--only {drugs,proteins,both}`** (default `both`): permite
  regerar só um lado. Usada aqui para não refazer as proteínas (~29 min em CPU)
  quando só os fármacos mudaram.
- **Backups criados** (nada foi perdido): `embeddings/drug_embeddings_limite128.npy`,
  `embeddings/drug_smiles_limite128.json`,
  `resultados/vizinhos_farmacos_limite128.json`.
- `analise_vizinhos.py` reexecutado para atualizar as estatísticas globais.

### Consequência para o texto do TCC
A limitação "SMILES truncados" (F9) **deixa de existir**: 0 moléculas cortadas
nos dois datasets. Na seção 3.4, trocar "128 tokens, 22 moléculas truncadas"
por "512 tokens, nenhuma molécula truncada", mantendo o registro de que 512 é
simultaneamente o teto do modelo e o suficiente para o dado.

### 14/11 — Verificação final: as estatísticas globais NÃO mudaram
`analise_vizinhos.py` reexecutado. Comparação da "visão geral" antes × depois:

| Medida | Antes (128) | Depois (512) |
|---|---|---|
| Tanimoto médio do vizinho mais próximo | 0,518 | **0,518** |
| Tanimoto médio de pares aleatórios | 0,121 | **0,121** |
| SMILES distintos | 2068 | 2068 |
| Pares com SMILES idênticos | 75 | 75 |
| Fármacos com nome no ChEMBL | 133 | 133 |

**Idênticas.** A troca é tão localizada (22 de 2111 moléculas) que nenhuma
estatística agregada se move.

**Resultado da operação, em resumo:** 22 moléculas passaram a ter representação
construída a partir do SMILES completo; nada mais mudou — nem os pares
documentados, nem as estatísticas globais, nem o formato da matriz. É o desfecho
ideal de uma correção: resolve o defeito e não quebra nada.

**Os números do diário anteriores a hoje continuam todos válidos.** Não há
correção a fazer em entradas antigas por causa desta troca.

---

## 14/11/2026 — Lacunas da seção 3.4 preenchidas + ERRO DE CITAÇÃO evitado

### ⚠ ACHADO CRÍTICO: o "100 mil SMILES do ZINC" NÃO está no artigo
O rascunho da 3.4 afirmava que o modelo foi "pré-treinado por modelagem de
linguagem mascarada sobre aproximadamente 100 mil cadeias SMILES do conjunto
ZINC", com a citação (Chithrananda; Grand; Ramsundar, 2020) na mesma frase.
**O artigo não diz isso.** Verificado no texto integral (versão HTML do
arXiv:2010.09885v2):

| Afirmação | O que o ARTIGO diz | O que o MODEL CARD diz |
|---|---|---|
| Corpus de pré-treino | **PubChem**, 77 M SMILES únicos: *"we curated a dataset of 77M unique SMILES from PubChem"* | **ZINC**: *"train on a large corpus of 100k SMILES strings from a commonly known benchmark dataset, ZINC"* |
| O "100 mil" | subconjunto do **PubChem**: *"We divided this dataset into subsets of 100K, 250K, 1M, and 10M"* | 100 mil do ZINC |
| ZINC | só como **trabalho futuro**: *"then to even larger sets like ZINC-15"* | é o corpus usado |
| Nome `ChemBERTa-zinc-base-v1` | **não aparece no texto**, só como URL de hiperlink | é o próprio modelo |

**As duas fontes se contradizem.** O artigo descreve pré-treino em PubChem; o
model card do checkpoint que usamos diz ZINC 100k.

**Como resolver no texto (regra: cada número com a sua fonte):**
- **ZINC + 100 mil** → citar **o model card**, nunca o artigo. E usar
  formulação atributiva: "segundo o model card do checkpoint...".
- **6 camadas e 12 cabeças de atenção** → pode citar o artigo. Confirmado:
  *"Our implementation of RoBERTa uses 12 attention heads and 6 layers"*.
  Também confere com o `config.json`.
- **768 dimensões ocultas e vocabulário de 767** → citar o **`config.json`** do
  checkpoint. O artigo **não** informa a dimensão oculta.
- **A arquitetura ser RoBERTa e o objetivo ser MLM** → pode citar o artigo.

### Lacuna 1 — vocabulário: 767 CONFIRMADO
Três fontes concordam: `config.json` `vocab_size` = 767;
`tokenizer.vocab_size` = 767; `len(tokenizer.get_vocab())` = 767.
(Cuidado: no `PubChem10M` esses números **divergem** — config diz 52000 e o
tokenizador tem 7924. No nosso não há divergência.)

### Lacuna 2 — como citar o checkpoint
Não existe regra ABNT específica para pesos de modelo. Prática recomendada:
**duas referências distintas**, porque são dois artefatos.

1. **O artigo** (método, arquitetura):
   CHITHRANANDA, S.; GRAND, G.; RAMSUNDAR, B. **ChemBERTa: Large-Scale
   Self-Supervised Pretraining for Molecular Property Prediction.**
   arXiv:2010.09885 [cs.LG], 2020. Submetido ao NeurIPS 2020 ML for Molecules
   Workshop.
2. **O checkpoint** (artefato de software, como recurso eletrônico):
   CHITHRANANDA, S. **seyonec/ChemBERTa-zinc-base-v1**. Hugging Face, 2021.
   Revisão `761d6a18cf99db371e0b43baf3e2d21b3e865a20`. Disponível em:
   https://huggingface.co/seyonec/ChemBERTa-zinc-base-v1. Acesso em: 18 ago. 2026.

Data do checkpoint: última modificação do repositório em **20/05/2021**.
Data de acesso: **18/08/2026** (quando os embeddings foram gerados).

### Lacuna 3 — estatísticas do Davis em tokens
Medido com o mesmo tokenizador do ChemBERTa, sobre `davis_raw/ligands_can.txt`:

| | Davis | KIBA |
|---|---|---|
| Moléculas | 68 | 2.111 |
| Tokens: mínimo | 32 | 16 |
| Tokens: mediana | **49** | 46 |
| Tokens: máximo | **75** | 502 |
| Truncadas em 512 | **0** | **0** |

Observação para o texto: o maior SMILES do Davis tem **75 tokens**, ou seja,
não seria truncado nem com o limite antigo de 128. O truncamento de SMILES
sempre foi um problema exclusivo do KIBA.

### Lacuna 4 — matriz do Davis: 68 × 768, agora CONFERE
**Antes de hoje, os embeddings do Davis não existiam** (`embeddings/davis/` não
existia). O rascunho afirmava, no passado, algo que não havia sido feito.
Gerados agora: `embeddings/davis/drug_embeddings.npy`, formato **(68, 768)**,
float32, mais `drug_ids.json` com 68 identificadores. Levou segundos.
- **As proteínas do Davis continuam NÃO geradas** (seriam ~1 h em CPU, 442
  sequências no limite 1200). Isso é assunto da seção 3.5, não da 3.4. Ao
  rodar, o script avisou: **61 das 442 proteínas serão truncadas**.

### Pendência
- [ ] Reescrever a frase do corpus na 3.4 com a atribuição correta (ver acima).
- [ ] Gerar os embeddings de proteína do Davis antes de escrever a 3.5.

---

## 15/11/2026 — Correção: os dois cossenos vinham de UMA molécula (n=1)

### O erro
Os valores 0,9984 (média com × sem tokens especiais) e 0,539 (média × token
inicial), reportados em 05/11 e levados ao rascunho da seção 3.4, foram
calculados sobre **uma única molécula** — a primeira do dataset — e reportados
como se fossem característica do conjunto. **n=1 não pode sustentar afirmação
sobre as 2111.** Erro meu, detectado ao responder à revisão da 3.4.

### Erro associado: limite duplicado no script
`compara_pooling.py` tinha `MAX_LEN_DRUG = 128` **cravado**, duplicando a
constante de `generate_Embeddings.py`. Quando o limite subiu para 512 (14/11),
o script continuou medindo a configuração antiga, e a tabela da 3.4 passou a
comparar colunas de configurações diferentes.
- **Corrigido:** o script agora **importa** `CHEMBERTA_MODEL`,
  `CHEMBERTA_REVISION`, `MAX_LEN_DRUG` e `BATCH_SIZE` de
  `generate_Embeddings.py`. Fonte única; não dá mais para dessincronizar.

### Valores corretos — cossenos POR MOLÉCULA, sobre as 2111 (limite 512)

| Comparação | mediana | média | mín | máx | desvio padrão |
|---|---|---|---|---|---|
| média **com** × **sem** tokens especiais | **0,9989** | 0,9987 | 0,9878 | 1,0000 | 0,0010 |
| média × token inicial (`<s>`) | **0,6626** | 0,6605 | 0,4904 | 0,8679 | 0,0603 |

- **O 0,9984 virou 0,9989.** Conclusão **inalterada** e agora sólida: até o pior
  caso do conjunto (0,9878) é praticamente idêntico.
- **O 0,539 virou 0,6626.** Diferença relevante. O adjetivo
  "substancialmente distintas" **não se sustenta mais em termos absolutos** —
  mas continua sustentável **em termos relativos**, e é assim que deve ser
  escrito: o cosseno médio entre **dois fármacos diferentes** do dataset é
  **0,894**, maior que o 0,663 entre as duas representações da **mesma**
  molécula. Ou seja, trocar a estratégia de agregação altera a representação
  **mais** do que trocar de molécula. Essa é a formulação defensável.

### As três medidas externas, todas sob 512 (tabela da 3.4 regerada)

| Medida (maior = melhor) | média dos tokens | média sem especiais | token `<s>` |
|---|---|---|---|
| Tanimoto do vizinho mais próximo | **0,518** | 0,517 | 0,482 |
| ρ de Spearman (cosseno × Tanimoto) | **0,402** | 0,404 | 0,189 |
| Perfil de afinidade do vizinho (KIBA) | **0,698** | 0,705 | 0,662 |
| (cosseno médio entre todos os pares) | 0,894 | 0,895 | 0,765 |

**Resposta à dúvida do revisor sobre a tabela:** a diferença entre as colunas
sob 128 e sob 512 é de **0,001 a 0,002** (token inicial: 0,481→0,482;
0,187→0,189; 0,662→0,662). Era "provavelmente mínima"; agora está **verificado**.
A coluna da média é idêntica (0,518 / 0,402 / 0,698), o que também confirma, por
outro caminho, o resultado de 14/11 de que a troca do limite não move
estatística agregada.

**Achado honesto a declarar:** a variante **sem** os tokens especiais é
marginalmente melhor em duas das três medidas (Spearman 0,404 × 0,402; perfil
0,705 × 0,698) e marginalmente pior em uma (Tanimoto 0,517 × 0,518). As
diferenças (0,001 a 0,007) **não distinguem as duas estratégias**, o que é
coerente com o cosseno de 0,9989 entre elas. A decisão de manter os especiais
**continua válida**, mas a justificativa correta é "as medidas não as
distinguem", e **não** "incluir é melhor".

### Qual estatística vai para o texto (decisão)
**Mediana + faixa (mínimo–máximo), sempre nomeando o n.** Nunca número solto.
Os cinco valores de cada medida ficam em `resultados/compara_pooling.json`,
para apêndice se necessário.

### Frases revisadas para a 3.4
- Tokens especiais: "Os dois tokens especiais da arquitetura foram mantidos na
  média. Verificou-se que sua exclusão produz representações praticamente
  idênticas às adotadas — mediana de 0,9989 de similaridade de cosseno sobre as
  2.111 moléculas, com mínimo de 0,9878 — e que as três medidas de validação
  externa não distinguem as duas formulações, com diferenças de no máximo
  0,007. Manteve-se, por isso, a formulação mais simples."
- Comparação com o token inicial: "As duas produzem representações distintas,
  com mediana de 0,663 de similaridade de cosseno sobre as 2.111 moléculas
  (faixa de 0,490 a 0,868). Para dimensionar essa diferença, observe-se que o
  cosseno médio entre pares de fármacos **distintos** do conjunto é de 0,894:
  a escolha da estratégia de agregação altera a representação mais do que a
  troca de molécula."

---

## 16/11/2026 — Pendências da seção 3.5 respondidas

| # | Pendência | Resposta |
|---|---|---|
| [1] | Variante do checkpoint | `Rostlab/prot_bert` |
| [2] | Hash da revisão | `7a894481acdc12202f0a415dd567f6cfdb698908` — **foi fixada** em 05/11, igual à do ChemBERTa. **Não há inconsistência entre as seções.** |
| [3] | Arquitetura (do `config.json`) | **30** camadas, **16** cabeças, **1.024** dimensões ocultas, vocabulário de **30** tokens (25 símbolos de aminoácido + 5 especiais) |
| [4] | Corpus de pré-treino | **UniRef100**. O *uso* do UniRef100 está **no artigo**; a contagem de **217 milhões de sequências** está **só no model card** — atribuir a ele |
| [5] | Onde está a especificação do pré-processamento | **NOS DOIS.** Verificado textualmente no artigo: *"tokenized with a single space (indicating word-boundaries) between each token"* e *"Non-generic or unresolved amino acids ([BOUZ]) were mapped to unknown (X)"*. Pode citar o artigo |
| [6] | Classe do tokenizador | **`BertTokenizer`**, instanciada com `do_lower_case=False` |
| [7] | Comprimentos em tokens | KIBA: 215 a 4.128, mediana **620**. Davis: 244 a 2.549, mediana **707**. (Tokens = resíduos **+ 2** especiais) |
| [8] | 1.000 e 1.200 vieram do DeepDTA? | **Sim, confirmado no artigo deles:** *"fixed maximum lengths of 85 for SMILES and 1200 for protein sequences for Davis"* e *"100 characters length for SMILES and 1000 for protein sequences"* (KIBA). A justificativa da assimetria está correta |
| [9] | Proteínas truncadas | KIBA: **45 de 229 (20%)**. Davis: **61 de 442 (14%)**. Pior caso KIBA: `P78527` (DNA-PK), 4.128 resíduos, lê 998 = **24,2%**. Pior caso Davis: `MTOR`, 2.549 resíduos, lê 1.198 = **47,0%** |
| [10] | Tokens especiais | **A verificação equivalente à da 3.4 NÃO foi feita** para as proteínas. Ver nota abaixo |
| [11] | Dimensão de saída | **1.024** |
| [12] | Formato das matrizes | KIBA: **229 × 1.024**, confirmado em disco. Davis: **442 × 1.024** — ainda **não confirmado**, ver nota abaixo |
| [13] | Custo do reuso | Ver quantificação abaixo |

### [10] Assimetria entre as seções — declarar, não esconder
Para os fármacos mediu-se o efeito de incluir os tokens especiais (mediana de
0,9989 de cosseno). Para as proteínas **essa medição não foi repetida**, porque
exigiria uma nova passagem completa do ProtBERT (~29 min em CPU só para o KIBA).
O que **foi** medido é o limite superior da influência: dado o comprimento das
sequências, os dois tokens especiais representam **0,35% (KIBA)** e **0,31%
(Davis)** dos tokens agregados — contra 4,3% de mediana nos fármacos. Ou seja,
o efeito aqui é **uma ordem de magnitude menor** que no caso já medido, onde já
era desprezível.
**Frase sugerida:** "O tratamento dos tokens especiais é idêntico ao adotado
para as moléculas. A verificação empírica de seu efeito, apresentada na seção
anterior, não foi repetida aqui; dado o comprimento das sequências proteicas,
esses dois tokens representam 0,35% e 0,31% dos tokens agregados nos conjuntos
KIBA e Davis, respectivamente, contra mediana de 4,3% no caso das moléculas, de
modo que sua influência é necessariamente menor que a já quantificada."

### [12] O processo das proteínas do Davis MORREU
Iniciado em 15/11, não concluiu: só `protein_sequences.json` foi gravado (o
despejo que ocorre **antes** da passagem do modelo). Não há
`protein_embeddings.npy`. O log, que estava no scratchpad, foi limpo.
Causa provável: a máquina foi desligada ou suspensa (o `nohup` não sobrevive a
isso). **Reiniciado em 16/11**, agora com log em `davis_proteinas.log`, dentro
do projeto, e acrescentado ao `.gitignore`.
**O 442 × 1.024 é o valor esperado, não confirmado.** Não escrever no passado
até o arquivo existir. Precisa de ~1 h com a máquina ligada.

### [13] Quantificação do ganho do reuso
O argumento correto não é o tempo de geração, e sim a **redundância evitada**:

| | KIBA |
|---|---|
| Pares com afinidade medida | 118.254 |
| Fármacos distintos | 2.111 → **56,0×** menos passagens pelo ChemBERTa |
| Proteínas distintas | 229 → **516,4×** menos passagens pelo ProtBERT |

Em tempo medido: gerar as 229 proteínas levou **29,0 min** em CPU (medição de
15/10). Recalcular por par custaria da ordem de **250 h**.
**Frase sugerida:** "Como uma mesma proteína participa de múltiplos pares, sua
representação é calculada uma única vez e reutilizada por indexação. No
conjunto KIBA, os 118.254 pares com afinidade medida envolvem apenas 229
proteínas e 2.111 fármacos distintos, de modo que o pré-cálculo reduz o número
de passagens pelo ProtBERT em um fator de 516 e pelo ChemBERTa em um fator de
56. Em termos absolutos, a geração das representações proteicas demandou 29
minutos em CPU; seu recálculo por par corresponderia à ordem de 250 horas."

### ⚠ ERRO NA REFERÊNCIA DO PROTTRANS (afeta o F11 também)
O rascunho cita "(Elnaggar et al., **2022**)"; o F11 deste diário diz **2021**.
Investigado: **os dois títulos são diferentes**, e o F11 mistura as duas fontes.

| | Preprint | Versão publicada |
|---|---|---|
| Título | ProtTrans: **Towards Cracking** the Language of Life's Code Through Self-Supervised Deep Learning and High Performance Computing | ProtTrans: **Toward Understanding** the Language of Life Through Self-Supervised Learning |
| Veículo | arXiv:2007.06225 / bioRxiv 10.1101/2020.07.12.199554 | **IEEE TPAMI**, v. 44, n. 10, p. 7112–7127 |
| Data | v1 jul/2020; v3 mai/2021 | publicação 07/07/2021; versão corrente 09/09/2022 |
| DOI | 10.48550/arXiv.2007.06225 | **10.1109/TPAMI.2021.3095381** |

**O F11 está errado:** usa o título do preprint com o veículo do periódico.
**Corrigir para uma das duas formas, sem misturar.** Recomendado citar a
publicada:
> ELNAGGAR, A. et al. **ProtTrans: Toward Understanding the Language of Life
> Through Self-Supervised Learning.** IEEE Transactions on Pattern Analysis and
> Machine Intelligence, v. 44, n. 10, p. 7112–7127, 2022.
> DOI 10.1109/TPAMI.2021.3095381.

O ano admite 2021 (primeira publicação) ou 2022 (data do fascículo), conforme a
norma adotada — escolher um e usar o mesmo em todo o trabalho.
**Conferir os campos no registro do IEEE antes de fechar a referência:** as
fontes consultadas foram catálogos e buscadores, não o registro oficial.

### Ressalva adicional sobre o pré-treino (achada na verificação)
O artigo é **internamente inconsistente** sobre o comprimento da segunda fase
do pré-treino do ProtBert: em um trecho diz *"300k steps on sequences with a
maximum length of 512 and then for another 100k steps ... maximum length of
2k"*; em outro, fala em **1024**. O model card menciona 512 e 2048. **Se o TCC
citar 2048, é interpretação do "2k", não citação literal.** Em F9 e 3b deste
diário consta "2048 (página do modelo)" — a atribuição ao model card está
correta, mas **não atribuir esse número ao artigo**.

### 16/11 — Revisão: dois bugs encontrados no próprio trabalho desta semana

Revisão pedida pela Nicole. Achados:

#### Bug 1 (grave): a tabela das variantes comparava configurações diferentes
É **o mesmo erro** que o revisor apontou na tabela do pooling, que eu havia
corrigido num lugar e deixado passar no outro.
- Os `.npy` das variantes B, C e D foram gerados em **05/11**, com
  `MAX_LEN_DRUG = 128`. Em **14/11** o projeto passou para 512 e a linha de
  base (variante A) foi regerada — mas as outras três, não.
- Assim, os números do trecho de discussão da 3.4 (PubChem10M: Tanimoto 0,554;
  Spearman 0,455; perfil 0,738) estão sob **128**, contra a linha de base sob
  **512**. **Não citar esses três valores no TCC até a regeração.**
- Agravante: `compara_variantes_farmaco.py` **reaproveita** arquivo existente.
  Rodar de novo usaria os arquivos de 128 **em silêncio**, reportando-os como
  atuais.
- `compara_variantes_farmaco.json` **não registrava** `max_len_drug`, então não
  havia como detectar isso pelo resultado.

**Correção da causa, não só do sintoma:** o limite agora entra no **nome do
arquivo** (`drug_embeddings_pubchem10m_len512.npy`). Mudança de configuração
gera outro nome, e a colisão deixa de ser possível. Os arquivos de 128 foram
preservados com sufixo `_len128`. O JSON passou a registrar `max_len_drug`.

#### Bug 2: `NameError` latente
Ao enxugar o import de `compara_variantes_farmaco.py` eu removi `BATCH_SIZE`,
que **continuava sendo usado** nas linhas 83 e 85. O script quebraria ao rodar.
- **`py_compile` não pegou**, porque `NameError` é erro de execução, não de
  sintaxe. Lição: validar com **import real**, não só compilação.
- Corrigido. Os três scripts foram testados por import de fato.

#### Fila em execução (não exige nada da Nicole)
`fila.sh`, em segundo plano, três etapas em sequência — em sequência e não em
paralelo porque a máquina tem 4 núcleos e o ProtBERT usa todos:
1. aguarda o Davis terminar (11 de 28 lotes às 20:30; ~29 min restantes);
2. `compara_pooling_proteina.py --dataset kiba` → fecha a pendência [10] da 3.5
   (~29 min);
3. `compara_variantes_farmaco.py` → regera as variantes sob 512 e corrige o
   Bug 1 (~10 min).

Log em `fila_proteinas.log` (ignorado pelo git).

#### Observação de ferramenta
`python -I` (modo isolado) remove o diretório atual do `sys.path`, então **não
importa os módulos do projeto**. Os scripts devem ser executados com
`venv/bin/python script.py`, sem `-I`. O `-I` segue valendo para ler dados
baixados de fora, como foi feito com os arquivos do DeepDTA.

### 16/11 — Seção 3.5 (ProtBERT): pendências preenchidas
- [1]–[9], [11], [13] preenchidos no texto. [5] cita o artigo ProtTrans.
- **Achado novo:** o limite do script é em **tokens**, incluindo [CLS] e [SEP]
  (`generate_Embeddings.py:209,215`). Efetivo: 998 resíduos (KIBA) e 1.198
  (Davis). O DeepDTA corta em 1.000/1.200 **resíduos**. Diferença real: só
  **1 proteína** a mais truncada no KIBA (45 contra 44); no Davis, 61 nos dois
  casos. Texto ajustado para "comparáveis a menos de dois resíduos".
- Nenhuma sequência contém U, Z, O ou B → substituição por X sem efeito.
- [10]: texto provisório com argumento das proporções (0,35%/0,31% vs 4,3%).
  A `fila.sh` já roda `compara_pooling_proteina.py --dataset kiba` depois do
  Davis → **trocar pela medição quando sair**.
- [12]: Davis em andamento (19/28 lotes às 20:44). 442 × 1.024 ainda não
  confirmado. KIBA: 229 × 1.024.
- Referência ProtTrans: usado 2022 (fascículo, IEEE TPAMI 44(10)). Conferir
  no IEEE Xplore e usar o mesmo ano em todo o trabalho; corrigir o F11.

### 16/11 — Pendência [12] FECHADA: matriz de proteínas do Davis gerada
`embeddings/davis/protein_embeddings.npy`: **(442, 1024)**, float32, 1,8 MB.
Sem NaN. `protein_ids.json` com 442 identificadores, na mesma ordem.
Tempo: ~47 min em CPU (28 lotes de 16, ~101 s por lote).

**Formatos confirmados, prontos para o texto:**

| | Fármacos | Proteínas |
|---|---|---|
| KIBA | 2.111 × 768 | 229 × 1.024 |
| **Davis** | **68 × 768** | **442 × 1.024** |

A frase da 3.5 pode sair do condicional. **Todas as 13 pendências da 3.5
estão agora respondidas**, exceto a [10], que está na fila (é medição, não
bloqueio).

### 16/11 — Treino do modelo: script criado
**Script:** `treina_modelo.py`. Primeira peça do que faltava de verdade no TCC.

**Desenho do experimento.** O DeepDTA tem (1) codificadores CNN treinados do
zero e (2) uma cabeça densa que recebe as duas representações concatenadas.
Este trabalho substitui **só a (1)**. A (2) é reproduzida **idêntica**, de
propósito — se a cabeça mudasse junto, não daria para atribuir a diferença de
desempenho à troca do codificador.

**Cabeça reproduzida** (conferida em `source/run_experiments.py`, linhas 79–93,
e `source/arguments.py`):
`concat → Dense(1024, relu) → Dropout(0,1) → Dense(1024, relu) →
Dropout(0,1) → Dense(512, relu) → Dense(1)`, Adam, MSE, lr 0,001, lote 256,
100 épocas. Acrescentamos **parada antecipada** (paciência 10) — é o único
desvio, e serve para não gastar época depois que a validação para de melhorar.

**Divisões oficiais do DeepDTA**, baixadas de `data/kiba/folds/`. Conferido:
5 folds de 19.709 (treino) + 19.709 (teste) = **118.254**, exatamente os pares
medidos, **sem sobreposição**. Os índices se referem à ordem de
`np.where(~np.isnan(Y))`, que é como o próprio DeepDTA enumera os pares.
Protocolo: treina em 4 folds, 5º para parada antecipada, reporta no teste.
Com `--cv`, roda as 5 rotações.

**CI validado antes de usar** (é a métrica principal do DeepDTA):

| Caso de teste | Esperado | Obtido |
|---|---|---|
| ordenação perfeita | 1,0 | 1,0 |
| ordenação invertida | 0,0 | 0,0 |
| previsões todas empatadas | 0,5 | 0,5 |
| previsão aleatória (n=3000) | ~0,5 | 0,503 |
| independência do tamanho do bloco | — | confirmada |

É O(n²) em 19.709 pontos (~194 milhões de pares), por isso calculado em blocos.

**Cuidado contra vazamento:** a padronização das features é ajustada **só no
treino** (média e desvio dos índices de treino), nunca no conjunto completo.
Sem isso o resultado sairia otimista — e é pergunta provável da banca.

**Referência para comparar:** DeepDTA no KIBA, MSE 0,194 e CI 0,863.
**Conferir no artigo antes de citar** — esses valores vieram de resumos de
terceiros, não da tabela original.

### 16/11 — Davis concluído + Seção 3.6 (combinação das representações)
- **Davis proteínas: concluído às 20:58**, `(442, 1024)` float32, sem NaN →
  pendência [12] da 3.5 fechada. A fila seguiu para a medição [10] (KIBA).
- 3.6 [1]: 768 + 1.024 = **1.792** dimensões (conferido em `treina_modelo.py:134`).
- 3.6 [4] **respondida pelo código**, não por suposição: `treina_modelo.py`
  aplica **padronização z-score por dimensão** do vetor concatenado, com média e
  desvio estimados **só nos pares de treino** (folds de treino, sem o fold de
  validação nem o de teste). Sem vazamento. Detalhe: como a estatística é por
  par, fármacos/proteínas frequentes pesam mais na média.
- 3.6 [2]: o docstring do `treina_modelo.py` dá o motivo real — a concatenação
  vem da **cabeça do DeepDTA reproduzida de propósito**, para isolar o efeito
  da troca de codificador. Não há no projeto teste de soma/produto/outer.
  **Nicole precisa confirmar** que esse é o motivo dela antes de ir para o texto.
- 3.6 [3]: deixado sem citação (descrição da própria abordagem). O MREDTA
  segue em aberto com o Jack, então não usar como contraste ainda.

### 16/11 — Correção na 3.6: "sem alterações" era forte demais
- A cabeça do DeepDTA é reproduzida na **arquitetura e hiperparâmetros**, mas
  há **dois acréscimos nossos** em `treina_modelo.py`: padronização z-score da
  entrada (o DeepDTA não tem, pois aprende a partir das sequências) e parada
  antecipada (`PACIENCIA = 10`). Texto da 3.6 ajustado para declarar os dois.

### 16/11 — Remissões resolvidas pelo guia de estruturação
- 3.5, truncamento: `[REMETER: Seção 5.4]` → **Seção 4.6** (o guia põe o
  truncamento na lista de limitações da 4.6; a 5.4 só enumera, sem discutir).
- 3.6, padronização + parada antecipada: padronização fica **na própria 3.6**
  (o guia manda tratá-la lá); parada antecipada → **Seção 3.8** (protocolo).

### 16/11 — [10] da 3.5 medido + Seção 3.7 (MLP) preenchida pelo código
- **[10] fechado** (`resultados/compara_pooling_proteina_kiba.json`): cosseno
  entre média com e sem [CLS]/[SEP], 229 proteínas do KIBA: mediana 0,999986,
  mínimo 0,999915 (Q00534). Peso dos especiais: mediana 0,32%, máx 0,92%.
  Reprodução dos vetores oficiais: desvio máximo 0,0. Davis não medido.
- 3.7, conferido em `treina_modelo.py:78-91`: **3 camadas ocultas**
  (1.024, 1.024, 512), ReLU, dropout 0,1 só depois das duas primeiras, saída
  linear 1 neurônio, MSE, Adam, lr 0,001 **constante** (sem scheduler), lote
  256, máx 100 épocas, parada antecipada paciência 10 no MSE da validação
  (fold 4) com restauração dos melhores pesos. **Mesma configuração para
  Davis e KIBA** (nenhum parâmetro por dataset).
- ⚠ **Davis não pode ser treinado ainda:** `davis_raw/` só tem `ligands_can.txt`
  e `proteins.txt`. Faltam `Y.npy` (com a conversão pKd = −log10(Kd/1e9)) e
  `folds/`. Precisa baixar do DeepDTA e montar.
- Rodando às 21:27: `treina_modelo.py --dataset kiba` (via `proxima_etapa.sh`)
  e, em paralelo, `compara_variantes_farmaco.py` (via `fila.sh`). O
  `proxima_etapa.sh` vai rodar `compara_variantes_farmaco.py` **de novo** no fim
  → repetição inútil (~10 min), não estraga nada.

### 16/11 — Pendência [10] FECHADA: tokens especiais nas proteínas (medido)
**Script:** `compara_pooling_proteina.py`. **Saída:**
`resultados/compara_pooling_proteina_kiba.json`. 229 proteínas, ~25 min em CPU.

| | Fármacos (3.4) | **Proteínas (3.5)** |
|---|---|---|
| Cosseno média **com** × **sem** especiais — mediana | 0,9989 | **0,999986** |
| mínimo | 0,9878 | **0,999915** |
| desvio padrão | 0,0010 | **0,000015** |
| Peso dos 2 especiais — mediana | 4,3% | **0,322%** |
| Peso dos 2 especiais — máximo | 12,5% | **0,922%** |

- **A assimetria entre as seções deixa de existir:** agora as duas foram medidas.
- O efeito nas proteínas é **~70× menor** que nos fármacos (distância de 1,0:
  1,4 × 10⁻⁵ contra 1,1 × 10⁻³). Até a proteína mais afetada (`Q00534`) fica a
  0,999915 de cosseno. **A escolha é irrelevante aqui, e agora com número.**
- **Validação cruzada importante:** a agregação "com especiais" reproduziu
  `embeddings/protein_embeddings.npy` com **desvio máximo 0,0** — bit a bit.
  Confirma que a revisão fixada do ProtBERT é a mesma usada na geração de
  agosto, e que o script de medição replica o pipeline oficial.

**Frase para a 3.5 (substitui a formulação condicional sugerida antes):**
"Os dois tokens especiais foram mantidos na média, como no caso das moléculas.
Verificou-se que sua exclusão produz representações praticamente idênticas às
adotadas: mediana de 0,999986 de similaridade de cosseno sobre as 229
proteínas, com mínimo de 0,999915. O efeito é inferior ao observado para as
moléculas, como esperado, dado que esses dois tokens representam 0,322% dos
tokens agregados, em mediana, contra 4,3% no caso das cadeias SMILES."

### 16/11 — Bug 1 corrigido: variantes regeradas sob o limite 512

| Variante | Tanimoto viz. | Spearman | Perfil KIBA | pares idênticos |
|---|---|---|---|---|
| A. zinc-base-v1 + canônico (**atual**) | 0,518 | 0,402 | 0,698 | 75/75 |
| B. zinc-base-v1 + isomérico | 0,510 | 0,416 | 0,692 | **0/75** |
| **C. PubChem10M + canônico** | **0,554** | **0,455** | **0,738** | 75/75 |
| D. PubChem10M + isomérico | 0,549 | 0,452 | 0,734 | **0/75** |

Comparando com os valores de 128 (agora obsoletos): as diferenças são de
**0,001 a 0,004** (C: 0,554→0,554; 0,455→0,455; 0,738→0,738 — idênticos;
B: Spearman 0,415→0,416; D: perfil 0,733→0,734).
**Conclusão: o Bug 1 não alterava nenhuma conclusão** — mas agora os números
estão todos sob a mesma configuração e **podem ser citados**. O JSON passou a
registrar `max_len_drug: 512`.

### 16/11 — Seção 3.8 (protocolo): respostas pelo código
- [1] KIBA usa os arquivos oficiais `train_fold_setting1.txt` e
  `test_fold_setting1.txt` (5 × 19.709 + 19.709 = 118.254). Davis: arquivos
  **ainda não estão no projeto**.
- [2] ⚠ **Não houve seleção de hiperparâmetros.** Foram copiados do DeepDTA.
  A validação só serve à parada antecipada. O rascunho da 3.8 afirmava seleção
  → reescrito.
- [3] Padrão do script = **1 rodada** (folds 0–3 treino, 4 validação). Com
  `--cv`, 5 rotações + média/desvio, que é o que o DeepDTA reporta. O treino que
  está rodando agora (via `proxima_etapa.sh`) é **sem `--cv`** → serve de teste,
  mas o número oficial deveria vir de `--cv`.
- [4] SEED = 0 (`torch.manual_seed` + `np.random.seed`), o mesmo nas 5
  rotações. Não há `use_deterministic_algorithms` → não prometer reprodução bit a bit.
- [5] UniRef100 já confirmado no artigo do ProtTrans (pendência [4] da 3.5).
- stdout do treino vai para `treino.log` com buffer → log vazio até o fim.

### 16/11 — Seção 3.9 (métricas)
- [4] **confirmado no código** (`treina_modelo.py`, `val = dt > 0`): o CI só
  conta pares com afinidade observada distinta. No Davis inteiro, os pares
  empatados em 5,0 são C(20.931, 2) / C(30.056, 2) = **48,5%** de todos os pares
  → ficam fora do CI. No teste, a fração exata só sai quando o Davis tiver Y e folds.
- Erros no rascunho: (a) "CI varia entre 0,5 e 1,0" está errado, o certo é 0 a 1
  (0 = ordem invertida); (b) "5,0 = limite superior do ensaio" é ambíguo: é o
  teto de Kd (10.000 nM), ou seja, o **piso** de afinidade; (c) a definição de
  b_i e b_j estava trocada em relação ao DeepDTA.
- [3] citar Öztürk et al. (2018), cuja notação é idêntica, + Gönen & Heller
  (2005), que já está nas referências (linha ~398 deste diário).

---

## 18/11/2026 — PRIMEIRO RESULTADO DO MODELO (KIBA)

### Números do DeepDTA — agora CONFERIDOS na tabela original
Lido no artigo (PMC6129291), Tabela 4 (KIBA) e Tabela 3 (Davis), texto literal:

| Modelo | KIBA: CI | KIBA: MSE | Davis: CI | Davis: MSE |
|---|---|---|---|---|
| KronRLS | 0,782 (0,0009) | 0,411 | 0,871 (0,0008) | 0,379 |
| SimBoost | 0,836 (0,001) | 0,222 | 0,872 (0,002) | 0,282 |
| **DeepDTA (CNN+CNN)** | **0,863 (0,002)** | **0,194** | **0,878 (0,004)** | **0,261** |

Os valores que eu vinha citando de terceiros (0,194 / 0,863) **estão corretos**.
Desvios entre parênteses. Tabela 6 (rm2 e AUPR) **não foi verificada** no texto
original — não citar ainda.

### O protocolo deles (trecho literal, seção 3.3) — importante
> "We utilized the same five training sets that we used in 5-fold cross
> validation to train the model with the learned parameters (note that the
> validation sets were not used, yielding only four green parts for each
> training set.)" … "The final CI score was reported as the average of these
> five results."

Ou seja: **5 modelos, cada um treinado em 4 dos 5 folds** (78.836 pares), e o
reportado é a **média dos 5** no mesmo teste de 19.709.
- **Nosso protocolo usa a mesma quantidade de dados** (78.836). Eu havia
  suspeitado de uma desvantagem de 20% no treino; **a suspeita estava errada**,
  o artigo confirma que eles também usam 4 folds.
- **Diferença remanescente:** eles treinam por época fixa e não usam o 5º fold;
  nós usamos o 5º para parada antecipada. Declarar no texto.
- **O que faltava era rodar as 5 rotações.** Em execução (`--cv`).

### Resultado de uma rotação (fold 4 como validação)

| Limite de épocas | Parou na época | MSE (teste) | CI (teste) |
|---|---|---|---|
| 100 (o do DeepDTA) | 92 (no limite) | 0,2460 | 0,8094 |
| 400 | **122** (parada antecipada; melhor em 112) | **0,2424** | **0,8080** |

**A hipótese de treino insuficiente está DESCARTADA.** Com 4× mais orçamento, o
modelo convergiu na época 122 e o MSE melhorou só 0,004; o CI até caiu 0,001. A
curva de validação mostra platô: 0,2408 (ép. 92) → 0,2391 (102) → 0,2387 (112).
**O resultado não era falta de treino.**

> Nota sobre o tempo relatado (1.789 min): é relógio de parede e inclui o
> período em que o notebook ficou suspenso. O custo real de computação é da
> ordem de 30–40 min, como na primeira rodada.

### Sanidade do modelo (conferida antes de interpretar)
| Verificação | Valor |
|---|---|
| MSE de prever sempre a média (baseline trivial) | 0,680 |
| MSE do modelo | **0,246** (2,8× menor) |
| Pearson previsto × real | 0,800 |
| Spearman previsto × real | 0,769 |
| Desvio das previsões (0 = colapso) | 0,688 |
| Faixa prevista × real | 7,5–16,4 × 6,1–16,1 |

O modelo **aprendeu**; o resultado é inferior, não quebrado.

### Posição atual (a confirmar com as 5 rotações)

| | MSE | CI |
|---|---|---|
| KronRLS (baseline clássico) | 0,411 | 0,782 |
| **Nosso (ChemBERTa+ProtBERT congelados)** | **~0,242** | **~0,808** |
| SimBoost | 0,222 | 0,836 |
| DeepDTA (CNN+CNN treinadas na tarefa) | 0,194 | 0,863 |

**Leitura honesta:** o método supera o KronRLS, fica **abaixo** do SimBoost e do
DeepDTA. A hipótese central do trabalho — de que transformers pré-treinados
melhorariam o DeepDTA — **não se confirma nesta configuração**.

### Explicações disponíveis, todas já medidas neste diário
1. **Embeddings congelados.** O DeepDTA treina os codificadores **na tarefa**;
   os nossos são agnósticos à tarefa e não podem se adaptar. Esta é a
   diferença mais provável, e é estrutural, não um defeito de implementação.
2. **Truncamento.** Em 10 das 229 proteínas o domínio quinase fica inteiro fora
   do trecho lido (entrada de 15/10). A CNN do DeepDTA sofre o mesmo corte, mas
   aprende a extrair o que é útil do que resta.
3. **Corpus do ChemBERTa.** 100 mil moléculas; medimos que um checkpoint com 10
   milhões gera representação melhor (Tanimoto 0,554 × 0,518).
4. **Agregação por média.** Comprime a sequência inteira num vetor; a CNN do
   DeepDTA preserva estrutura posicional até a camada densa.

### Encaminhamento
- [ ] **Em execução:** 5 rotações (`--cv`), para ter média ± desvio comparável.
- [ ] Testar **descongelar** (ajuste fino) ou usar o checkpoint PubChem10M — as
      duas atacam as explicações 1 e 3 e dariam experimento adicional.
- [ ] Conferir a Tabela 6 do artigo se for citar rm2 e AUPR.

---

## 20/11/2026 — Como o DeepDTA gera o valor de afinidade (arquitetura verificada)

Levantado para responder "como eles fizeram isso". Cada afirmação com a fonte:
**(A)** = artigo (PMC6129291), **(C)** = código
(`source/run_experiments.py`, `source/arguments.py`).

### O caminho de um par (fármaco, proteína) até o número

1. **Entrada: texto puro.** O SMILES e a sequência de aminoácidos, como
   strings. Nada de embedding pré-treinado. **(A)**
2. **Cada caractere vira um inteiro** por tabela fixa, e depois um **vetor de
   128 dimensões** aprendido do zero (camada `Embedding`). As matrizes de
   entrada são (100, 128) para o SMILES e (1000, 128) para a proteína, no
   KIBA. **(A)**
3. **Três convoluções 1D por ramo**, com **32, 64 e 96 filtros**, ReLU, sem
   padding. **(A)** — o artigo diz: *"in the final model, each CNN block
   consisted of three 1D convolutions of 32, 64, 96 filters"*.
   - Comprimento do filtro: a Tabela 2 lista candidatos — compostos [4, 6, 8],
     proteínas [4, 8, 12] — mas **o artigo não informa os escolhidos**. **(A)**
4. **`GlobalMaxPooling1D`** em cada ramo: de cada um dos 96 filtros sobra **um
   único número**, o valor máximo ao longo de toda a sequência. **(C)** — o
   artigo só diz "max-pooling layer", sem especificar que é global; quem
   confirma é o código.
   - Resultado: **96 dimensões por ramo**.
5. **Concatena** os dois ramos → **192 dimensões**. **(C)**
6. **Cabeça densa:** 1024 → dropout 0,1 → 1024 → dropout 0,1 → 512 → **1
   saída**. **(A e C)**
7. **Treino:** Adam, lr 0,001, perda MSE, lote 256, 100 épocas. **(A)**

A saída única é o valor de afinidade previsto. É **regressão**, não
classificação.

### ⚠ ACHADO NOVO E RELEVANTE: a entrada da cabeça densa é 9× maior no nosso
| | DeepDTA | Nosso |
|---|---|---|
| Entrada da cabeça densa | **192** dims (96 + 96) | **1.792** dims (768 + 1024) |
| Parâmetros da 1ª camada densa | 192 × 1024 ≈ **197 mil** | 1792 × 1024 ≈ **1,84 milhão** |
| Pares de treino | 78.836 | 78.836 |

**A cabeça 1024-1024-512 e o dropout de 0,1 foram escolhidos por busca de
hiperparâmetros para uma entrada de 192 dimensões.** Nós a reutilizamos
intacta, por comparabilidade, mas alimentada com 9,3× mais dimensões e a
**mesma** quantidade de dados. Isso multiplica por ~9 os parâmetros da
primeira camada, com risco de sobreajuste maior e com uma regularização que
não foi calibrada para esse regime.

**É uma explicação plausível e TESTÁVEL para o resultado inferior**, e não
estava na lista de hipóteses de 18/11. Formas de testar:
- (a) inserir uma projeção linear 1792 → 192 antes da cabeça, igualando a
  dimensionalidade de entrada e tornando a comparação mais justa;
- (b) aumentar o dropout / adicionar regularização e ver se melhora;
- (c) comparar erro de treino com erro de teste para confirmar sobreajuste —
  **esta é a mais barata e deve vir primeiro**, porque diagnostica antes de
  tentar corrigir.

### Diferença conceitual que deve ir para o texto
No DeepDTA, os codificadores são **treinados na tarefa**: os filtros aprendem
quais trechos de SMILES e de sequência predizem afinidade. O
`GlobalMaxPooling` guarda, por filtro, "o quanto o padrão mais forte daquele
filtro apareceu em algum lugar da sequência" — ou seja, uma detecção de motivo
posicionalmente invariante, **otimizada para a tarefa**.

No nosso, os codificadores são **congelados e agnósticos à tarefa**, e a
agregação é a **média de todos os tokens**, que não privilegia nada. São duas
estratégias de compressão bem diferentes, e a nossa descarta a informação de
"onde" o sinal estava.

### Pendência
- [ ] Rodar o diagnóstico (c): comparar MSE de treino e de teste do modelo já
      treinado, para saber se há sobreajuste. É barato e decide se (a) e (b)
      valem a pena.

---

## 2x/11/2026 — RESULTADO FINAL: 5 rotações nos dois conjuntos

**Protocolo:** igual ao do DeepDTA — 5 modelos, cada um treinado em 4 dos 5
folds, todos avaliados no mesmo conjunto de teste oficial. Reportado: média ±
desvio padrão dos 5.

### KIBA (118.254 pares, teste de 19.709)
| Fold de validação | MSE | CI | Parou na época |
|---|---|---|---|
| 0 | 0,2496 | 0,8069 | 77 |
| 1 | 0,2434 | 0,8093 | 87 |
| 2 | 0,2520 | 0,8061 | 88 |
| 3 | 0,2387 | 0,8150 | 102 |
| 4 | 0,2424 | 0,8080 | 112 |
| **média** | **0,2452 ± 0,0049** | **0,8091 ± 0,0032** | — |

### Davis (30.056 pares, teste de 5.010)
| Fold de validação | MSE | CI | Parou na época |
|---|---|---|---|
| 0 | 0,2824 | 0,8722 | 36 |
| 1 | 0,2674 | 0,8655 | 47 |
| 2 | 0,2717 | 0,8715 | 35 |
| 3 | 0,2617 | 0,8728 | 63 |
| 4 | 0,2735 | 0,8762 | 39 |
| **média** | **0,2713 ± 0,0069** | **0,8716 ± 0,0035** | — |

### Comparação com a literatura (valores conferidos nas Tabelas 3 e 4 do DeepDTA)

**KIBA**
| Modelo | MSE | CI |
|---|---|---|
| KronRLS | 0,411 | 0,782 (0,0009) |
| SimBoost | 0,222 | 0,836 (0,001) |
| **Este trabalho** | **0,2452 ± 0,0049** | **0,8091 ± 0,0032** |
| DeepDTA | **0,194** | **0,863 (0,002)** |

**Davis**
| Modelo | MSE | CI |
|---|---|---|
| KronRLS | 0,379 | 0,871 (0,0008) |
| SimBoost | 0,282 | 0,872 (0,002) |
| **Este trabalho** | **0,2713 ± 0,0069** | **0,8716 ± 0,0035** |
| DeepDTA | **0,261** | **0,878 (0,004)** |

### ⚠ ACHADO PRINCIPAL: o comportamento é DIFERENTE nos dois conjuntos
| | Distância do DeepDTA no MSE | Distância no CI |
|---|---|---|
| KIBA | **+0,051 (26% pior)** | **−0,054** |
| **Davis** | **+0,010 (4% pior)** | **−0,006** |

- **No Davis o método praticamente empata com o DeepDTA**: MSE 0,271 contra
  0,261, CI 0,8716 contra 0,878. As faixas de ± desvio quase se tocam
  (0,8751 contra 0,8740). **Não afirmar equivalência** — não houve teste de
  significância —, mas a diferença é pequena.
- **No Davis o método supera o SimBoost em MSE** (0,2713 contra 0,282) e
  **empata em CI** (0,8716 contra 0,872), além de superar o KronRLS com folga.
- **No KIBA fica claramente abaixo** do SimBoost e do DeepDTA, superando só o
  KronRLS.

### Hipótese para a diferença entre os conjuntos (defensável e coerente)
O Davis tem **68 fármacos**; o KIBA tem **2.111**.
- Com 68 fármacos, a CNN do DeepDTA tem pouca variedade para aprender
  representação química do zero — e a representação pré-treinada, que trouxe
  conhecimento de fora, vale relativamente mais.
- Com 2.111 fármacos, a CNN tem dados de sobra para aprender uma
  representação **específica da tarefa**, e a vantagem do pré-treino
  desaparece; passa a pesar a desvantagem da dimensionalidade (1.792 contra
  192 entrando na mesma cabeça densa, ver entrada de 20/11).

Isso é exatamente o que a teoria de transferência de aprendizado prevê:
**representações pré-treinadas ajudam mais quando há pouco dado da tarefa.**
É o enquadramento mais forte para a discussão, e explica os dois resultados
com um mecanismo só.
- **Teste possível (fora do escopo):** subamostrar o KIBA para 68 fármacos e
  ver se a vantagem relativa reaparece. Registrar como trabalho futuro.

### Ressalva obrigatória sobre o MSE do Davis
**69,6% dos rótulos do Davis são o teto censurado do ensaio** (pKd = 5,0; ver
entrada de 02/11). Parte do acerto no Davis é acertar esse piso constante. O
MSE do Davis, nosso e o publicado, carrega essa limitação. **Mencionar no
texto**, e considerar reportar a métrica também sem os pares censurados.

### Observações técnicas
- **Estabilidade:** os desvios são pequenos (0,005 no MSE do KIBA, 0,007 no do
  Davis), ou seja, o resultado não depende de quais dados caíram no treino.
- **Convergência:** o Davis para muito antes (épocas 35 a 63) que o KIBA
  (77 a 112) — consistente com ter 4× menos dados.
- **Tempo:** Davis 165 min; KIBA 3.826 min de relógio, inflado pelas suspensões
  do notebook. O custo real de processamento do KIBA é da ordem de 2,5 h.

### 21/11 — Métricas 3.9 fechadas + os dois CV5 concluídos
- **Resultados oficiais (5 rotações, divisões oficiais):** KIBA MSE 0,2452 ±
  0,0049 / CI 0,8091 ± 0,0032 (63,8 h); Davis MSE 0,2713 ± 0,0069 / CI 0,8716 ±
  0,0035 (2,8 h). JSONs: `resultados/treino_{kiba,davis}_cv5.json`.
- ⚠ **Tabela 5 da 3.7 está errada:** os CV5 rodaram com `epocas_max = 200`, não
  100. Corrigir a linha "Número máximo de épocas" para 200.
- [4] da 3.9, agora com o número do **teste** do Davis: 48,0% dos pares do
  conjunto de teste estão empatados e ficam fora do CI (no KIBA, 5,7%).
- RMSE da última rotação: Davis 0,5229; KIBA 0,4924.
- Detalhe da divergência: os JSONs registram 200, mas `treina_modelo.py:71`
  está em 100 agora — o arquivo foi alterado depois dos runs. Como a melhor
  época foi no máximo 112 e todas as rotações pararam por paciência, o teto não
  limitou nenhum resultado. Reportar **200** (o valor dos runs) e, se o arquivo
  ficar em 100, um rerun pode mudar só o KIBA (rotação 4, melhor época 112).

---

## 2x/11/2026 — ⚠ PENDÊNCIA 1 RESOLVIDA: o que é o MREDTA

Aberta desde **14/08/2026**, quando o Jack pediu "usar o MREDTA para gerar os
embeddings". Em 20/11 eu busquei e não encontrei; a referência apareceu agora
via o revisor, e **confirmei a existência do artigo**:

> SUN, X.; HUANG, J.; FANG, Y.; JIN, Y.; WU, J.; WANG, G.; JIA, J. **MREDTA: A
> BERT and transformer-based molecular representation encoder for predicting
> drug–target binding affinity.** The FASEB Journal, v. 38, n. 19, e70083, 2024.
> DOI 10.1096/fj.202401254R. PMID 39373982.

Metadados e resumo obtidos via API do Europe PMC (a lista completa dos sete
autores vem de lá). **O texto completo NÃO é de acesso aberto** (`isOpenAccess: N`,
sem PMCID); as tentativas diretas no Wiley (403) e no PubMed (cookie wall)
falharam.

### O que o resumo confirma
- Avalia nos conjuntos **KIBA e Davis** — os mesmos deste trabalho.
- Compara-se com **12 modelos** e afirma desempenho ótimo entre eles.
- Arquitetura: três módulos — **BERT-Trans Block**, **Multi-Trans Block** e
  **DTI Learning** —, com conexões de atalho e uso de BERT para generalização.
- Estudo de caso com 2.034 fármacos aprovados pela FDA para CPNPC, atuando em
  EGFR T790M mutante, com validação por docking molecular.

### ⚠ Implicação para o enquadramento do TCC (urgente, faltam ~7 dias)
**O MREDTA não é o que este trabalho fez.** O pedido do Jack era usar o
MREDTA; o trabalho usa **ChemBERTa + ProtBERT congelados** sobre a cabeça densa
do DeepDTA. São abordagens da **mesma família** (DTA com BERT), mas não a mesma.
**Levar ao Jack**: perguntar se o trabalho atende ao pedido como interpretação
razoável, ou se ele esperava a reprodução do MREDTA.

### Implicação para a DISCUSSÃO (aproveitável só com o resumo)
O MREDTA é **baseado em BERT** e afirma superar 12 modelos nos mesmos dois
conjuntos. Se um modelo baseado em BERT supera o DeepDTA, então o resultado
inferior obtido aqui **não autoriza a conclusão de que representações BERT são
inadequadas à tarefa**; indica, de forma mais precisa, que a limitação está
nesta configuração específica — codificadores **congelados**, agregação por
**média** e reaproveitamento da cabeça densa calibrada para outra
dimensionalidade. Esse é um argumento disponível **sem** os números exatos
dele, e deve entrar na discussão.

### O que falta e exige acesso ao texto completo
- [ ] Valores de MSE e CI que o MREDTA reporta em cada conjunto.
- [ ] Protocolo de particionamento (usa as dobras do repositório do DeepDTA?).
- [ ] Se reporta média de execuções e desvio.
- [ ] Se os codificadores são congelados ou ajustados na tarefa — **o ponto
      mais importante**, porque é exatamente o que distingue as duas abordagens.
- **Caminho:** acesso institucional (Portal de Periódicos CAPES).
- **Enquanto não houver:** não colocar o MREDTA lado a lado na tabela
  comparativa como se fosse equivalente. Citá-lo no texto, qualitativamente.

---

## 2x/11/2026 — ⚠ ACHADO NOVO E FORTE: 81 proteínas do Davis compartilham sequência

Descoberto ao levantar os dados da Seção 4.

**O Davis tem 442 proteínas, mas apenas 379 sequências distintas.** Os mutantes
e as formas fosforiladas recebem, no arquivo `proteins.txt`, **a sequência da
proteína selvagem**. Exemplos:

| Grupo | Nº | Entradas |
|---|---|---|
| ABL1 | **15** | ABL1, ABL1p, ABL1(T315I), ABL1(T315I)p, ABL1(E255K), ... |
| EGFR | 12 | EGFR, EGFR(T790M), EGFR(L858R), EGFR(L858R,T790M), ... |
| PIK3CA | 10 | PIK3CA, PIK3CA(E545K), PIK3CA(H1047L), ... |
| KIT | 8 | KIT, KIT(D816V), KIT(V559D), ... |
| FLT3 | 7 | FLT3, FLT3(ITD), FLT3(D835Y), ... |

**18 grupos, 81 proteínas (18% do conjunto).** Todas recebem **embedding
idêntico**, porque a entrada é idêntica.

### As afinidades delas NÃO são iguais
285 pares de proteínas com sequência idêntica:
- diferença **máxima** de pKd dentro do par: **mediana 1,77**, máximo **4,75**
- desvio padrão geral do pKd no Davis: **0,89**
- pares com afinidade exatamente igual: **0 de 285**

A diferença mediana dentro do par é **o dobro** do desvio padrão do conjunto.

### Piso de erro irredutível (quantificado)
Se a entrada é idêntica, a melhor predição possível é a média do grupo. O erro
residual é matematicamente inevitável para **qualquer** modelo baseado só na
sequência:

| Conjunto | Piso de MSE | MSE obtido | Fração do erro que é irredutível |
|---|---|---|---|
| **Davis** (mutantes) | **0,0322** | 0,2713 | **12%** |
| KIBA (estereoisômeros) | 0,0009 | 0,2452 | 0,4% |

**No Davis, 12% do erro observado não pode ser eliminado** por nenhum modelo
que receba apenas a sequência de aminoácidos.

### Por que isso é forte para o TCC
- **Afeta igualmente o DeepDTA e todos os baselines**, que usam o mesmo
  arquivo. Não é desvantagem do nosso método: é um **teto do próprio
  benchmark**, que a literatura comparada não reporta.
- Dá a medida certa para ler a diferença de 0,010 de MSE entre o nosso
  resultado e o do DeepDTA no Davis: ela é **menor que um terço** do piso
  irredutível de 0,0322.
- É o análogo proteico do achado dos estereoisômeros (15/10), mas com impacto
  **30× maior** em fração do erro.

**Usar em:** 4.2 (embeddings únicos: 379, não 442), 4.3 (leitura do resultado
no Davis), 4.6 (limitações) e 5.5 (trabalhos futuros — usar a sequência real
de cada mutante resolveria).

---

## 25/11/2026 — Diagnóstico de sobreajuste: CONFIRMADO nos dois conjuntos

Pedido pelo roteiro da Seção 4 ("existem sinais de sobreajuste?"). Exigiu
retreinar um modelo por conjunto, porque as execuções anteriores não salvavam
os pesos. `treina_modelo.py` passou a reportar `mse_treino` e `ci_treino`,
calculados em modo de avaliação (sem dropout) sobre as dobras de treinamento.

| Conjunto | MSE treino | MSE teste | Razão | CI treino | CI teste |
|---|---|---|---|---|---|
| Davis | **0,1133** | 0,2735 | **2,41×** | 0,9415 | 0,8762 |
| KIBA | **0,1093** | 0,2424 | **2,22×** | 0,8706 | 0,8080 |

**O erro de teste é mais que o dobro do erro de treino nos dois conjuntos.**
É sobreajuste, e de magnitude semelhante nos dois, apesar de o KIBA ter quase
4× mais pares de treinamento (78.836 contra 20.037).

### Leitura
1. **Dá respaldo à hipótese da dimensionalidade** levantada em 3.7: a cabeça
   densa recebe 1.792 dimensões, quando os hiperparâmetros de regularização
   (dropout 0,1) foram calibrados pelo DeepDTA para uma entrada de 192, com a
   mesma quantidade de dados. Mais capacidade, mesmos dados.
2. **A razão ser parecida nos dois conjuntos** (2,41 e 2,22) reforça que a
   causa está na arquitetura/regularização e não no volume de dados de um
   conjunto específico — se fosse escassez de dados, o Davis (4× menor)
   deveria sobreajustar bem mais.
3. **Não explica tudo.** Mesmo o erro de treino (0,109 a 0,113) é inferior ao
   erro de teste do DeepDTA (0,194 no KIBA), mas o modelo não generaliza. Ou
   seja: a representação **tem** informação suficiente para ajustar os dados
   vistos; o que falha é a generalização.
4. **No Davis, contextualizar com o piso irredutível** (0,0322, entrada de
   2x/11): o erro de treino de 0,1133 está a 3,5× do piso, logo o sobreajuste
   não é "memorização perfeita" — ainda há erro no próprio treino.

### Encaminhamento para 5.5 (trabalhos futuros), agora concreto
- aumentar a regularização (dropout acima de 0,1, *weight decay*);
- inserir uma projeção linear que reduza as 1.792 dimensões antes da cabeça,
  aproximando o regime do baseline;
- ajuste fino dos codificadores, que atacaria simultaneamente a generalização
  e a especialização das representações.

---

## 25/11/2026 — TEXTO PARA O ARTIGO: Seção 5 (Considerações finais)

Redigida a partir do roteiro fornecido pela orientação. Todos os números
citados vêm das medições registradas neste diário: validação cruzada de 5
rotações (24/11), diagnóstico de sobreajuste (25/11), piso irredutível do
Davis (24/11) e censura do ensaio (22/11).

**Onde entra:** substitui integralmente a Seção 5, hoje apenas com os
cabeçalhos 5.1 a 5.5.

**Decisão de enquadramento:** o roteiro oferecia duas conclusões possíveis
("desempenho comparável" ou "não alcançou"). Os resultados exigem as DUAS, uma
por conjunto: no Davis o desempenho é comparável (empate técnico com KronRLS e
SimBoost, 0,010 de MSE abaixo do DeepDTA); no KIBA é inferior (0,051 de MSE
abaixo do DeepDTA). Essa assimetria é o achado central do trabalho e a
conclusão foi escrita em torno dela, e não de um veredito único.

### 5.1 Síntese do trabalho

Este trabalho investigou a predição de afinidade fármaco-alvo a partir de
representações extraídas de modelos de linguagem pré-treinados, sem que esses
modelos fossem especializados para a tarefa. O problema tratado é o custo da
triagem experimental de candidatos a fármaco, que motiva o uso de métodos
computacionais capazes de estimar a afinidade de um par fármaco-proteína antes
do ensaio em laboratório.

A abordagem implementada representa cada fármaco pelo SMILES e cada proteína
pela sequência de aminoácidos, submete essas entradas ao ChemBERTa e ao
ProtBERT com os pesos congelados, agrega os estados da última camada por média
ponderada pela máscara de atenção e concatena os dois vetores resultantes,
produzindo uma entrada de 1.792 dimensões. Essa entrada alimenta uma rede
perceptron multicamadas de quatro camadas densas, cuja configuração reproduz a
cabeça de regressão do DeepDTA, de modo que a diferença entre as duas
abordagens fique restrita à origem das representações.

A avaliação empregou os conjuntos Davis e KIBA, nas partições originalmente
distribuídas pelos autores do DeepDTA, com validação cruzada de cinco
rotações. As métricas adotadas foram o erro quadrático médio, sua raiz e o
índice de concordância, as mesmas reportadas pelos trabalhos usados como
referência comparativa: KronRLS, SimBoost e DeepDTA.

### 5.2 Resposta à questão de pesquisa

Os resultados indicam que representações pré-treinadas por ChemBERTa e
ProtBERT, mantidas congeladas e combinadas por concatenação, permitem
construir uma abordagem funcional para a predição de afinidade fármaco-alvo,
mas o desempenho alcançado depende do conjunto de dados avaliado.

No conjunto Davis, o erro quadrático médio de 0,2713 e o índice de
concordância de 0,8716 situam a abordagem em patamar equivalente ao do
KronRLS e do SimBoost e a 0,010 de MSE do DeepDTA — diferença inferior a um
terço do piso de erro irredutível de 0,0322 que o próprio conjunto impõe, por
atribuir uma única sequência de aminoácidos a proteínas com afinidades
distintas. No conjunto KIBA, a diferença em relação ao DeepDTA é de 0,051 de
MSE, aproximadamente cinco vezes maior, e a abordagem supera apenas o
KronRLS.

A resposta à questão de pesquisa é, portanto, afirmativa com ressalva: as
representações pré-treinadas são suficientes para a tarefa, e dispensam o
treinamento de codificadores específicos, porém não substituem o aprendizado
de representações durante o treinamento quando o conjunto de dados é
suficientemente grande. A assimetria entre os dois conjuntos é coerente com
essa leitura. O Davis contém 68 fármacos e o KIBA, 2.111; quanto mais escassos
os dados da tarefa, maior a vantagem relativa de uma representação já
aprendida em outro corpus, e quanto mais abundantes, maior a vantagem de
aprender a representação sob supervisão da própria afinidade.

O diagnóstico de sobreajuste sustenta essa interpretação. O erro de
treinamento, de 0,1133 no Davis e 0,1093 no KIBA, é inferior ao erro de teste
publicado pelo DeepDTA, o que indica que as representações congeladas contêm
informação suficiente para ajustar os dados observados; o que não se obtém é a
generalização, com erro de teste 2,41 e 2,22 vezes maior que o de treinamento,
respectivamente. A proximidade entre essas razões, apesar de o KIBA dispor de
quase quatro vezes mais pares de treinamento, aponta a dimensionalidade da
entrada como fator mais determinante que o volume de dados: a cabeça densa
recebe 1.792 dimensões sob hiperparâmetros de regularização calibrados, no
trabalho de referência, para uma entrada de 192.

### 5.3 Contribuições

O trabalho oferece as seguintes contribuições.

Implementou um fluxo reproduzível de extração de representações moleculares e
proteicas, com versões dos modelos fixadas por identificador de revisão,
critério de agregação explicitado e limites de truncamento documentados, de
modo que os vetores possam ser regenerados de forma idêntica.

Integrou o ChemBERTa e o ProtBERT em uma tarefa de regressão de afinidade sob
um protocolo de avaliação idêntico ao da literatura comparada, isolando a
origem das representações como única variável em relação ao DeepDTA.

Avaliou a abordagem em dois conjuntos de dados consolidados, com
características contrastantes de escala e distribuição, e mostrou que a
conclusão sobre a utilidade de representações congeladas não é a mesma nos
dois — resultado que não apareceria em um estudo restrito a um único conjunto.

Documentou duas propriedades dos conjuntos de referência que limitam o
desempenho alcançável por qualquer modelo que receba apenas SMILES e sequência
de aminoácidos, e que os trabalhos comparados não reportam: a censura de 69,6%
das medições do Davis no limite de detecção do ensaio e a existência de 379
sequências distintas para 442 proteínas, que estabelece o piso de erro já
mencionado. Ambas afetam igualmente os métodos de referência, por utilizarem
os mesmos arquivos.

Produziu evidência empírica sobre o uso de codificadores congelados em DTA,
quantificando o custo dessa escolha em cada conjunto, e o diagnóstico de
sobreajuste que indica onde esse custo se origina.

### 5.4 Limitações

Os resultados devem ser lidos sob as limitações a seguir.

Apenas dois conjuntos de dados foram considerados, ambos restritos a quinases,
o que não permite estender as conclusões a outras famílias de proteínas.

Apenas uma estratégia de combinação das representações foi avaliada, a
concatenação, que não modela interação entre as duas modalidades.

Os modelos pré-treinados permaneceram congelados em todos os experimentos. A
alternativa — o ajuste fino — não foi avaliada, de modo que o trabalho mede o
desempenho das representações como são distribuídas, e não o potencial dos
modelos após especialização.

Os métodos de referência não foram reimplementados. A comparação utiliza os
valores publicados por seus autores sobre as mesmas partições, o que preserva
a comparabilidade do protocolo de divisão dos dados, mas impede verificar
diferenças de implementação. No caso do MREDTA, a comparação quantitativa foi
descartada por divergência de protocolo de particionamento, conforme exposto
na Seção 3.10.

As entradas foram truncadas em 512 tokens para os SMILES e em 1.000 e 1.200
posições para as sequências proteicas do KIBA e do Davis, respectivamente, de
forma que proteínas mais longas são representadas de maneira incompleta.

No conjunto Davis, os arquivos distribuídos pelos autores do DeepDTA contêm 68
dos 72 fármacos do estudo original. Mantiveram-se esses arquivos para
preservar a comparabilidade com a literatura, ao custo de avaliar um
subconjunto do material original.

O trabalho não inclui validação experimental em laboratório. As predições não
foram confrontadas com ensaios próprios, e nenhuma afirmação sobre atividade
biológica real deve ser derivada dos resultados apresentados.

### 5.5 Trabalhos futuros

Os resultados obtidos sugerem desdobramentos em quatro direções.

A primeira decorre diretamente do diagnóstico de sobreajuste: avaliar o ajuste
fino dos codificadores, que atacaria simultaneamente a generalização e a
especialização das representações para a tarefa, e alternativas de menor custo
no mesmo sentido, como o aumento da regularização ou a inserção de uma
projeção linear que reduza as 1.792 dimensões antes da cabeça densa,
aproximando o regime de entrada daquele para o qual os hiperparâmetros de
referência foram calibrados.

A segunda consiste em substituir a concatenação por mecanismos de atenção
cruzada entre os tokens do fármaco e os da proteína, capazes de representar a
interação entre as duas modalidades em lugar de apenas justapô-las.

A terceira envolve variar os codificadores, comparando outros modelos
moleculares e proteicos, e incorporar representações estruturais ou baseadas
em grafos, que descrevem a molécula por sua topologia em vez de por uma cadeia
de caracteres.

A quarta trata do protocolo de avaliação. Convém medir a generalização para
fármacos e proteínas não observados durante o treinamento, cenário mais
próximo do uso prático em triagem, e estender os experimentos a conjuntos
adicionais, sobretudo fora da família das quinases. No caso específico do
Davis, utilizar a sequência efetiva de cada mutante, em lugar da sequência da
proteína de referência, eliminaria o piso de erro irredutível identificado
neste trabalho e tornaria o conjunto mais informativo para comparações
futuras.

---

## 25/11/2026 — TEXTO PARA O ARTIGO: Resumo e Abstract

**Onde entra:** substitui o texto-modelo do resumo, na primeira página.

Escrito por último, de propósito: o resumo precisa citar os números finais, que
só fecharam com a validação cruzada de 5 rotações (24/11) e o diagnóstico de
sobreajuste (25/11).

**Critérios seguidos (NBR 6028):** parágrafo único, 231 palavras (a norma
admite 100 a 250 para artigo), verbo na terceira pessoa, sem citações, sem
siglas não explicadas, sem fórmulas. Estrutura: contexto, lacuna, objetivo,
método, resultados, conclusão.

**Decisão:** a conclusão do resumo foi escrita em duas partes, espelhando a
questão de pesquisa do sexto parágrafo da introdução — informação presente nas
representações (sim) e desempenho comparável (depende do conjunto). Um resumo
que afirmasse apenas "desempenho comparável" ou apenas "inferior" seria
impreciso em relação aos resultados.

### RESUMO

A predição computacional de afinidade fármaco-alvo apoia as etapas iniciais do
desenvolvimento de fármacos, reduzindo o número de candidatos submetidos a
ensaios experimentais. Um desafio central dessa tarefa é a representação de
fármacos e proteínas em formato adequado a modelos de aprendizado de máquina.
Este trabalho avaliou o desempenho de uma abordagem que combina representações
vetoriais geradas pelos modelos pré-treinados ChemBERTa e ProtBERT, utilizados
sem ajuste fino, como entrada de uma rede neural perceptron multicamadas. As
representações foram obtidas por média ponderada dos estados da última camada e
combinadas por concatenação, e a rede reproduziu a configuração da cabeça de
regressão do DeepDTA, de modo a isolar a origem das representações como única
variável. A avaliação empregou os conjuntos Davis e KIBA, nas partições
distribuídas pelos autores do DeepDTA, com validação cruzada de cinco rotações,
e as métricas de erro quadrático médio, sua raiz e índice de concordância.
Obteve-se erro quadrático médio de 0,2713 e índice de concordância de 0,8716 no
conjunto Davis, e de 0,2452 e 0,8091 no conjunto KIBA. No Davis, o desempenho é
equivalente ao de KronRLS e SimBoost e situa-se a 0,010 de erro quadrático médio
do DeepDTA; no KIBA, a diferença em relação ao DeepDTA é aproximadamente cinco
vezes maior. Conclui-se que as representações congeladas contêm informação
suficiente para a tarefa, uma vez que o erro de treinamento obtido é inferior ao
erro de teste publicado pelo método de referência, mas que a generalização
limita o desempenho, sobretudo no conjunto de maior volume de dados.

**Palavras-chave:** Predição de afinidade fármaco-alvo; Modelos de linguagem
pré-treinados; ChemBERTa; ProtBERT; Aprendizado profundo.

### ABSTRACT

Computational drug-target affinity prediction supports the early stages of drug
development by reducing the number of candidates submitted to experimental
assays. A central challenge of this task is representing drugs and proteins in a
format suitable for machine learning models. This work evaluated the performance
of an approach that combines vector representations generated by the pretrained
models ChemBERTa and ProtBERT, used without fine-tuning, as input to a
multilayer perceptron neural network. The representations were obtained by
weighted averaging of the last layer states and combined by concatenation, and
the network replicated the configuration of the DeepDTA regression head, so as
to isolate the origin of the representations as the only variable. The
evaluation used the Davis and KIBA datasets, in the partitions distributed by
the DeepDTA authors, with five-fold cross-validation, and the mean squared
error, its root and the concordance index as metrics. A mean squared error of
0.2713 and a concordance index of 0.8716 were obtained on the Davis dataset, and
of 0.2452 and 0.8091 on the KIBA dataset. On Davis, the performance is
equivalent to that of KronRLS and SimBoost and lies 0.010 of mean squared error
from DeepDTA; on KIBA, the difference with respect to DeepDTA is approximately
five times larger. It is concluded that the frozen representations contain
sufficient information for the task, since the training error obtained is lower
than the test error published by the reference method, but that generalization
limits performance, especially on the dataset with the larger volume of data.

**Keywords:** Drug-target affinity prediction; Pretrained language models;
ChemBERTa; ProtBERT; Deep learning.

---

## 25/11/2026 — Vitrine interativa do trabalho (site em React, pasta `web/`)

**Pedido da Nicole:** um "sisteminha em React" em pasta separada dentro do
próprio repositório, para fazer o front e publicar na Vercel, com animações que
demonstrem o que o trabalho é e o que ele faz (sugestão dela: uma árvore ou um
modelo arquitetural com cores e brilhos em movimento).

**Não é entregável do TCC.** É material de apresentação/divulgação. Nenhum
número novo foi produzido aqui: tudo vem das medições já registradas neste
diário e dos arquivos de `resultados/`.

### O que foi feito

Projeto Vite + React 19 + framer-motion em `web/`, isolado do código Python
(tem o próprio `package.json` e o próprio `.gitignore`; `node_modules/` e
`dist/` não entram no git). `web/README.md` explica como rodar, como publicar
e de onde vem cada dado.

Seções da página:
1. **Abertura** com as quatro métricas finais (MSE e CI dos dois conjuntos).
2. **Arquitetura animada** (`src/components/Pipeline.jsx`) — a peça central
   pedida: diagrama em SVG das seis etapas (entrada → codificar → agregar →
   concatenar → regressão → saída), com partículas de brilho percorrendo os
   conectores, camadas dos codificadores pulsando em sequência, onda de
   ativação atravessando a rede densa e varredura na barra de 1.792 dimensões.
   Percorre as etapas automaticamente e dá para fixar uma etapa clicando; cada
   etapa tem um painel com explicação. Abaixo, as fichas técnicas de
   ChemBERTa, ProtBERT e da cabeça de regressão.
3. **Resultados** — MSE em barras e CI em pontos, contra KronRLS, SimBoost e
   DeepDTA, com alternador Davis/KIBA; e o diagnóstico de sobreajuste
   (treino × teste, com a razão anotada).
4. **Predições** — previsto × observado no conjunto de teste, em `<canvas>`,
   com a diagonal da predição perfeita e, no Davis, a marcação do teto
   censurado do ensaio.
5. **Espaço dos embeddings** — projeção 2D colorida por propriedade
   (peso molecular, logP, anéis aromáticos; tamanho da sequência e grupo de
   quinase, este com realce de um grupo por vez).
6. **Achados** (os cinco resultados fortes) e **limitações + trabalhos
   futuros**, copiados da Seção 5 escrita hoje.

### Decisões

- **A projeção UMAP entra apenas como visualização**, com aviso explícito na
  legenda de que o modelo recebe os vetores completos (768d/1024d) e que
  nenhuma análise depende da redução. Isso segue a opção 1 registrada em
  02/11 (manter as figuras como visualização exploratória) e atende ao extra
  pedido pelo Jack em 14/08, **sem** reintroduzir a redução no pipeline.
  Se a conversa com o Jack mudar essa decisão, basta remover a seção.
- **Nenhum valor de predição inventado.** A saída do diagrama mostra `ŷ`, não
  um número fabricado para a molécula de exemplo. As entradas de exemplo são
  reais: o SMILES é o do fármaco 9926791 do Davis e o trecho de sequência é o
  da proteína O00141 do KIBA.
- **Números digitados em um arquivo só** (`src/conteudo.js`), com a fonte de
  cada bloco em comentário, para não haver número solto espalhado pelo código.
- **Tema escuro único** (o pedido era brilho/neon), com paleta validada por
  script para visão normal e para as três formas de daltonismo sobre fundo
  escuro. Par dos conjuntos: azul `#3987e5` (Davis) × âmbar `#c98500` (KIBA) —
  ΔE 30,7 em visão normal, 27,4 no pior caso. **A primeira escolha
  (azul × violeta) foi reprovada** (ΔE 1,9 em protanopia) e trocada.
- Cada gráfico tem **versão em tabela** e identidade por rótulo além da cor;
  as animações respeitam `prefers-reduced-motion`.
- Eixo do MSE começa em zero (barras); o CI, cuja faixa útil é estreita
  (0,78–0,88), é mostrado em **pontos**, não em barras com eixo truncado.

### Dados exportados para o site

Script de exportação: `web/scripts/exporta_dados.py` (roda com o `venv` do
projeto, de dentro da raiz: `venv/bin/python web/scripts/exporta_dados.py`).

| `web/src/data/` | Origem |
|---|---|
| `mapa_farmacos.json` (2.111 pontos) | `embeddings/reduced/drug_umap.npy` + `drug_properties.csv` |
| `mapa_proteinas.json` (229 pontos) | `embeddings/reduced/protein_umap.npy` + `protein_properties.csv` |
| `predicoes_{davis,kiba}.json` | amostra de 2.500 pares de `resultados/predicoes_*_cv5.npz` (semente 0) |
| `treino.json` | `resultados/treino_{davis,kiba}_{cv5,diag}.json` |

As coordenadas foram normalizadas para [−1, 1] (centro na média, escala pelo
maior desvio absoluto) só para caber na tela; não muda a estrutura.

### Dificuldades

- O `venv` do projeto **não tem pandas**; o script de exportação foi reescrito
  com o módulo `csv` da biblioteca padrão.
- **Não há navegador nesta máquina** (nem Chromium, nem Firefox, nem
  Playwright/Puppeteer), então não foi possível conferir a página renderizada.
  Verificações feitas no lugar disso: `vite build` sem erros e um teste de
  renderização no Node (`react-dom/server`), que percorreu a árvore inteira de
  componentes e confirmou a presença dos números (0,2713 / 0,8716 / 1.792).
  **Conferir no navegador ao rodar `npm run dev`** — animações, posição das
  dicas de passar o mouse e o layout em telas estreitas não foram vistos.
- O diagrama tem largura mínima de 880 px e rola na horizontal em telas
  pequenas; não foi feito um layout vertical alternativo para celular.

### Como rodar e publicar

```bash
cd web && npm install && npm run dev     # http://localhost:5173
```

Na Vercel, apontar **Root Directory** para `web` (preset Vite detectado
automaticamente). O pacote gerado tem ~632 kB (178 kB comprimido), dominado
pelos JSONs de dados e pelo framer-motion.

### 25/11 — Objetivos específicos passam a estruturar a vitrine

A Nicole passou a lista de objetivos específicos da introdução e pediu que
ficasse **bem estabelecida** no site. Foi criada a seção `#objetivos`, a
primeira depois da abertura e a primeira do menu, com:

1. **Objetivo geral**, em destaque. Texto usado: *"Avaliar o desempenho de uma
   abordagem que combina representações vetoriais geradas pelos modelos
   pré-treinados ChemBERTa e ProtBERT, utilizados sem ajuste fino, como entrada
   de uma rede neural perceptron multicamadas."* ⚠ Essa formulação foi
   **derivada do resumo** (escrito em 25/11), não copiada do campo "objetivo
   geral" da introdução. **Conferir com o texto do TCC** e, se divergir,
   substituir em `web/src/conteudo.js` (`objetivoGeral`).
2. **Os sete objetivos específicos**, na ordem e na redação da introdução, cada
   um com a evidência correspondente e um link para a seção da página que o
   demonstra:

| # | Objetivo | Onde aparece | Evidência mostrada |
|---|---|---|---|
| 1 | descrever o problema e os conjuntos | a própria seção | tabela Davis × KIBA |
| 2 | representações de fármacos (ChemBERTa) | arquitetura, etapas 1–3 | 768d, pesos congelados |
| 3 | representações de proteínas (ProtBERT) | arquitetura, etapas 1–3 | 1.024d, pesos congelados |
| 4 | combinar na entrada da MLP | arquitetura, etapas 4–5 | 1.792d + z-score |
| 5 | treinar e avaliar nos dois conjuntos | resultados e predições | 5 rotações, MSE/RMSE/CI |
| 6 | comparar com a literatura | resultados | KronRLS, SimBoost, DeepDTA |
| 7 | discutir limitações e potencialidades | achados e limites | 5 achados, 7 limitações |

3. **Tabela dos dois conjuntos**, que faltava na página e é o que sustenta o
   objetivo 1: fármacos, proteínas, pares medidos, partição de teste, grandeza
   e origem do rótulo, censura do ensaio, entradas distintas e truncamento.

**Conferência feita antes de publicar os números da tabela:** contei no próprio
dado (`protein_sequences.json` e `drug_smiles.json` dos dois conjuntos) —
KIBA 229 de 229 sequências distintas e 2.068 de 2.111 SMILES distintos; Davis
379 de 442 e 68 de 68. **Confere com a tabela da linha ~1267 deste diário**, que
já tinha esses valores. Nenhum número novo, só verificação.

**Observação útil para o texto do TCC:** ao amarrar cada objetivo à evidência,
ficou visível que os objetivos 2 e 3 são entregáveis de método (as
representações existem e são reprodutíveis), enquanto o 5 e o 6 são os que
carregam o resultado — e que o objetivo 7 é onde entram a assimetria entre os
conjuntos, o sobreajuste e o piso irredutível do Davis. A lista de objetivos,
nessa ordem, já é um roteiro da apresentação.

---

## 30/11/2026 — Parágrafo das variantes (3.3.1): números preenchidos e uma correção

Preenchidos os marcadores ⟨A⟩, ⟨B⟩, ⟨C⟩ do parágrafo rascunhado para a 3.3.1,
contando diretamente sobre `davis_raw/proteins.txt`.

### Números medidos

| Grandeza | Valor |
|---|---|
| Entradas no arquivo | 442 |
| Sequências distintas | **379** |
| Entradas com pelo menos uma gêmea (mesma sequência) | **81** |
| Grupos de sequência idêntica | **18** |
| Entradas excedentes (442 − 379) | 63 |
| Variantes mutantes/fosforiladas com a forma selvagem também presente | **55** |

Conferência: 442 − 81 + 18 = 379. ✓

### CORREÇÃO 1 — ⟨C⟩ estava ambíguo no rascunho

A tabela de marcadores definia ⟨C⟩ = 442 − ⟨B⟩ = **63**, rotulado "entradas
redundantes". Mas a frase do parágrafo diz "⟨C⟩ entradas apresentam sequência
idêntica à de outra entrada do conjunto", o que descreve uma grandeza
diferente: **81**, todas as entradas que têm ao menos uma gêmea. São 63 as
excedentes (as que sobram depois de guardar uma por grupo) e 81 as envolvidas.

Resolvido usando **81 entradas em 18 grupos**, que deixa a aritmética
verificável pelo leitor e não depende de interpretar "redundante".

### CORREÇÃO 2 — a mutação não explica toda a redundância

O rascunho atribuía a redundância apenas a "variantes mutantes ou formas
fosforiladas". A contagem mostra **duas causas distintas**:

| Causa | Grupos | Entradas |
|---|---|---|
| Mutantes e formas fosforiladas | 10 | **65** |
| Construtos distintos da mesma proteína | 8 | **16** |
| **Total** | **18** | **81** |

A segunda causa não é mutação. São entradas que designam **construtos
diferentes** da mesma proteína, aos quais o arquivo atribui a mesma sequência
completa:

- `RSK1(KinDom.1-N-terminal)` × `RSK1(KinDom.2-C-terminal)` — dois domínios
  quinase distintos da mesma proteína; idem RSK3, RSK4, RPS6KA4, RPS6KA5
  (5 grupos);
- `JAK1(JH1domain-catalytic)` × `JAK1(JH2domain-pseudokinase)` — domínio
  catalítico contra pseudoquinase; idem TYK2 (2 grupos);
- `CDK4-cyclinD1` × `CDK4-cyclinD3` — mesma CDK4 com parceiros diferentes; o
  parceiro não entra na sequência (1 grupo).

Escrever o parágrafo citando só a mutação cobriria 65 das 81 entradas. A
versão final cita as duas causas.

### Grupo maior (bom exemplo para o texto)
ABL1, com 15 entradas: a forma selvagem, oito mutantes e seis formas
fosforiladas, todas com sequência idêntica.

### TEXTO PARA O ARTIGO — parágrafo final da Seção 3.3.1

Registra-se, ainda, uma característica do conjunto que decorre de sua
composição. Entre as 442 proteínas, 55 entradas correspondem a variantes
mutantes ou a formas fosforiladas de proteínas também presentes em sua forma
selvagem, e outras entradas designam construtos distintos de uma mesma
proteína, como um domínio quinase isolado ou um complexo formado com um
parceiro diferente. O arquivo distribuído não reflete essas distinções na
cadeia de aminoácidos: 81 das 442 entradas apresentam sequência idêntica à de
pelo menos uma outra entrada, distribuídas em 18 grupos de sequência repetida,
de modo que as 442 entradas estão associadas a apenas 379 sequências
distintas. O maior desses grupos reúne 15 entradas da proteína ABL1 — a forma
selvagem, oito mutantes e seis formas fosforiladas — todas com a mesma
sequência. Em 10 desses grupos, a redundância decorre de mutações ou
fosforilações não refletidas na cadeia, e nos 8 restantes, da atribuição de
uma mesma sequência completa a construtos diferentes. Como as representações
proteicas são obtidas exclusivamente a partir da sequência, entradas que
compartilham a mesma cadeia recebem representações idênticas, ainda que os
pares em que participam apresentem valores de afinidade distintos. As
implicações desse fato são apresentadas na Seção 4.2.

---

## 30/11/2026 — O site vira a apresentação da defesa (estrutura do artigo)

O site da pasta `web/` já existia como vitrine (entrada de 25/11). Agora ele
passa a servir também de **apresentação para a banca**, com duas mudanças: as
seções foram reordenadas para seguir a organização do artigo, e o que o artigo
tem e a página não mostrava foi acrescentado.

### Seções novas (as quatro que faltavam)

| Seção | Artigo | O que mostra |
|---|---|---|
| **Problema** | §1 | Os 12–15 anos e US$ 1,8 bi; o que o método computacional faz (triagem, não substituição); por que regressão e não classificação; a lacuna (os dois codificadores nunca viram afinidade), com um diagrama; a **questão de pesquisa** enunciada em duas partes; a delimitação |
| **Fundamentação** | §2 | Oito conceitos (SMILES, sequência, embedding, transformer, pré-treino/congelamento, agregação, MLP, MSE/CI), cada um com "o que é" e "o que decide aqui"; e as quatro abordagens de referência separadas pela origem da representação |
| **Metodologia** | §3 | Caracterização (aplicada/experimental/quantitativa); protocolo em duas colunas — **herdado** × **acrescentado** (as três divergências: parada antecipada, 100→200 épocas, padronização); o isolamento do teste e o argumento de não-vazamento; as **decisões testadas** (média × token inicial com a Tabela 4, tokens especiais, truncamento, por que não ajuste fino); e as ressalvas das métricas |
| **Conclusão** | §5.2–5.3 | A questão repetida, e cada parte com o seu veredito: **"Sim"** para a informação, **"Depende do conjunto"** para o desempenho; a explicação da assimetria; o gargalo (generalização, não representação); as cinco contribuições |

A ordem ficou: abertura → problema → objetivos → fundamentação → arquitetura →
metodologia → resultados → predições → embeddings → achados → conclusão →
limites. Doze paradas.

### Modo apresentação

Dá para dirigir pelo teclado: `→`/`PageDown` avança, `←`/`PageUp` volta,
`Home`/`End` vão aos extremos. As setas de apresentador sem fio mandam
PageUp/PageDown, então o controle remoto funciona sem configurar nada. Barra de
progresso no topo, indicador `03/12` no canto, menu destacando a seção atual.

`R` abre o **roteiro**: para cada seção, o fio da fala e a **pergunta provável
da banca com a resposta curta**. Fica fechado por padrão — quem abre o site não
vê. `Ctrl+P` imprime uma seção por página, sem os controles.

As perguntas que deixei preparadas no roteiro são as que o próprio artigo já
responde e que a banca tende a puxar: por que regressão, por que não ajuste
fino, se a diferença para o DeepDTA é significativa (não dá para afirmar — não
há os resultados individuais das referências), por que tanto valor empilhado em
5,0 no Davis, se o resultado inferior prova que os codificadores são piores
(não prova — a troca altera três coisas ao mesmo tempo), e qual o próximo passo.

### ⚠ Decisão pendente para o artigo

O site usa como **comparação controlada** o baseline de representação fixa do
próprio DeepDTA (Smith-Waterman + Pubchem Sim na mesma cabeça densa: MSE 0,608
no Davis e 0,502 no KIBA, Tabelas 3 e 4). Contra ele, os embeddings cortam o
erro em 55% e 51%.

**Essa comparação não está no artigo**, que confronta só KronRLS, SimBoost e
DeepDTA completo. Ela é mais rigorosa que a do artigo — é a única em que de
fato só a representação muda — e mais favorável ao resultado. Se a banca abrir
o site e depois o texto, vai notar a diferença.

Duas saídas, escolher uma:
1. **Levar para o artigo**: acrescentar a linha na Tabela 11/12 (Seção 4.5) e
   usar o argumento na resposta à questão de pesquisa (5.2). É o caminho que
   fortalece o trabalho.
2. **Tirar do site**, deixando só a comparação que o artigo faz.

Recomendo a 1. O argumento "o próprio artigo de referência avalia
representações fixas na mesma cabeça, e contra elas a nossa corta o erro pela
metade" responde à questão de pesquisa de forma direta, que é justamente onde o
veredito hoje é mais fraco no KIBA.

### Arquivos

Novos: `web/src/components/{Problema,Fundamentos,Metodologia,Conclusao,Apresentacao}.jsx`.
Alterados: `web/src/conteudo.js` (blocos novos ao final, com a seção do artigo
em comentário), `web/src/App.jsx` (ordem e integração), `web/src/styles.css`
(estilos das seções novas, modo apresentação e impressão), `web/README.md`.

Todos os números vieram do artigo e dos arquivos de `resultados/` — nenhum
escrito de memória. Build e renderização verificados.
