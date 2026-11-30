/**
 * Todos os números e textos do site vêm das medições registradas em
 * NOTAS.md (diário do TCC) e dos JSONs em resultados/.
 * Fonte de cada bloco indicada no comentário.
 */

// ---------------------------------------------------------------- conjuntos
export const conjuntos = {
  davis: {
    nome: 'Davis',
    farmacos: 68,
    proteinas: 442,
    pares: 30056,
    teste: 5010,
    rotulo: 'pKd',
    escala: '−log₁₀(Kd / 10⁹)',
    limiteProteina: 1200,
  },
  kiba: {
    nome: 'KIBA',
    farmacos: 2111,
    proteinas: 229,
    pares: 118254,
    teste: 19709,
    rotulo: 'KIBA score',
    escala: 'combina Ki, Kd e IC50',
    limiteProteina: 1000,
  },
}

// ------------------------------------------------- resultados (CV 5 rotações)
// resultados/treino_{davis,kiba}_cv5.json
export const resultados = {
  davis: { mse: 0.2713, mseDesvio: 0.0069, ci: 0.8716, ciDesvio: 0.0035, horas: 2.8 },
  kiba: { mse: 0.2452, mseDesvio: 0.0049, ci: 0.8091, ciDesvio: 0.0032, horas: 63.8 },
}

/* Tabelas 3 e 4 de Öztürk et al. (2018), conferidas no texto do artigo
   (arXiv:1801.10193v2). Os valores entre parênteses no artigo são desvios
   padrão do CI sobre as cinco execuções.

   `classe` marca o que se pode comparar com o quê:
     'fixa'  → representação pré-calculada, congelada, entrando na cabeça
               densa do DeepDTA. É a classe deste trabalho, e a única
               comparação em que só a representação muda.
     'ponta' → representação aprendida de ponta a ponta sob supervisão da
               própria afinidade (as duas CNNs do DeepDTA).
     'outro' → algoritmo de família diferente (kernel, árvores). */
export const literatura = {
  davis: [
    { modelo: 'S-W + Pubchem Sim', classe: 'fixa', mse: 0.608, ci: 0.79, ciDesvio: 0.009 },
    { modelo: 'KronRLS', classe: 'outro', mse: 0.379, ci: 0.871, ciDesvio: 0.0008 },
    { modelo: 'SimBoost', classe: 'outro', mse: 0.282, ci: 0.872, ciDesvio: 0.002 },
    { modelo: 'Este trabalho', classe: 'fixa', mse: 0.2713, ci: 0.8716, ciDesvio: 0.0035, nosso: true },
    { modelo: 'DeepDTA (CNN+CNN)', classe: 'ponta', mse: 0.261, ci: 0.878, ciDesvio: 0.004 },
  ],
  kiba: [
    { modelo: 'S-W + Pubchem Sim', classe: 'fixa', mse: 0.502, ci: 0.71, ciDesvio: 0.002 },
    { modelo: 'KronRLS', classe: 'outro', mse: 0.411, ci: 0.782, ciDesvio: 0.0009 },
    { modelo: 'SimBoost', classe: 'outro', mse: 0.222, ci: 0.836, ciDesvio: 0.001 },
    { modelo: 'Este trabalho', classe: 'fixa', mse: 0.2452, ci: 0.8091, ciDesvio: 0.0032, nosso: true },
    { modelo: 'DeepDTA (CNN+CNN)', classe: 'ponta', mse: 0.194, ci: 0.863, ciDesvio: 0.002 },
  ],
}

/* A COMPARAÇÃO CONTROLADA.
   O próprio artigo do DeepDTA avalia uma variante em que representações
   pré-calculadas e fixas — similaridade Smith-Waterman para as proteínas e
   Pubchem Sim para os fármacos — alimentam a mesma cabeça densa
   (Tabelas 3 e 4, linha "DeepDTA / Smith-Waterman / Pubchem Sim"). É o
   baseline exato desta abordagem: mesma cabeça, mesmas partições, mesmas
   métricas. A única variável que muda é a origem da representação. */
export const comparacaoControlada = {
  titulo: 'Mesma cabeça densa, mesmas partições, mesmas métricas',
  subtitulo: 'Muda só de onde vem a representação do fármaco e da proteína.',
  linhas: [
    {
      rotulo: 'Similaridade Smith-Waterman + Pubchem Sim',
      detalhe: 'Öztürk et al. (2018), Tabelas 3 e 4',
      davis: { mse: 0.608, ci: 0.79 },
      kiba: { mse: 0.502, ci: 0.71 },
    },
    {
      rotulo: 'ChemBERTa + ProtBERT, congelados',
      detalhe: 'este trabalho · média de cinco rotações',
      davis: { mse: 0.2713, ci: 0.8716 },
      kiba: { mse: 0.2452, ci: 0.8091 },
      nosso: true,
    },
  ],
  /* diferenças calculadas a partir das duas linhas acima */
  ganho: {
    davis: { mseQueda: 0.554, ciAlta: 0.0816 },
    kiba: { mseQueda: 0.512, ciAlta: 0.0991 },
  },
  ressalva:
    'Contra o DeepDTA completo, que aprende as duas representações de ponta a ponta sob supervisão da afinidade, a abordagem fica 0,010 atrás em MSE no Davis e 0,051 atrás no KIBA. São classes de arquitetura diferentes: ali a representação se adapta à tarefa, aqui ela é fixa e agnóstica a ela.',
}

// resultados/treino_{davis,kiba}_diag.json — diagnóstico de sobreajuste
export const sobreajuste = {
  davis: { mseTreino: 0.1133, mseTeste: 0.2735, ciTreino: 0.9415, ciTeste: 0.8762, razao: 2.41 },
  kiba: { mseTreino: 0.1093, mseTeste: 0.2424, ciTreino: 0.8706, ciTeste: 0.808, razao: 2.22 },
}

// ------------------------------------------------------------------ modelos
export const codificadores = {
  farmaco: {
    nome: 'ChemBERTa',
    checkpoint: 'seyonec/ChemBERTa-zinc-base-v1',
    arquitetura: 'RoBERTa',
    camadas: 6,
    cabecas: 12,
    dim: 768,
    parametros: '44 M',
    vocabulario: 767,
    limite: '512 tokens',
    entrada: 'SMILES',
  },
  proteina: {
    nome: 'ProtBERT',
    checkpoint: 'Rostlab/prot_bert',
    arquitetura: 'BERT',
    camadas: 30,
    cabecas: 16,
    dim: 1024,
    parametros: '420 M',
    vocabulario: 30,
    limite: '1.000 / 1.200 resíduos',
    entrada: 'sequência de aminoácidos',
  },
}

export const cabeca = {
  entrada: 1792,
  camadas: [1024, 1024, 512, 1],
  dropout: 0.1,
  lr: 0.001,
  lote: 256,
  epocasMax: 200,
  paciencia: 10,
}

// ---------------------------------------------------------------- objetivos
/* Objetivo geral na formulação do resumo do trabalho; objetivos específicos
   conforme a lista da introdução. Cada um aponta para a seção da página que
   o demonstra e para a evidência correspondente. */
export const objetivoGeral =
  'Avaliar o desempenho de uma abordagem que combina representações vetoriais geradas pelos modelos pré-treinados ChemBERTa e ProtBERT, utilizados sem ajuste fino, como entrada de uma rede neural perceptron multicamadas.'

export const objetivos = [
  {
    texto:
      'Descrever o problema de predição de afinidade fármaco-alvo, bem como os conjuntos de dados Davis e KIBA.',
    secao: 'objetivos',
    rotuloSecao: 'os dois conjuntos, abaixo',
    evidencia: 'Davis: 30.056 pares · KIBA: 118.254 pares',
  },
  {
    texto: 'Extrair representações vetoriais de fármacos por meio do ChemBERTa.',
    secao: 'arquitetura',
    rotuloSecao: 'etapas 1 a 3',
    evidencia: '768 dimensões por fármaco, pesos congelados',
  },
  {
    texto: 'Extrair representações vetoriais de proteínas por meio do ProtBERT.',
    secao: 'arquitetura',
    rotuloSecao: 'etapas 1 a 3',
    evidencia: '1.024 dimensões por proteína, pesos congelados',
  },
  {
    texto:
      'Combinar as representações de fármacos e proteínas na entrada de uma rede neural perceptron multicamadas.',
    secao: 'arquitetura',
    rotuloSecao: 'etapas 4 e 5',
    evidencia: 'concatenação em 1.792 dimensões + padronização z-score',
  },
  {
    texto: 'Treinar e avaliar o modelo de regressão resultante nos conjuntos Davis e KIBA.',
    secao: 'resultados',
    rotuloSecao: 'resultados e predições',
    evidencia: '5 rotações nas partições oficiais · MSE, RMSE e CI',
  },
  {
    texto:
      'Comparar o desempenho obtido com resultados publicados por abordagens de referência para os mesmos conjuntos de dados.',
    secao: 'resultados',
    rotuloSecao: 'comparação controlada e literatura',
    evidencia:
      'baseline de representação fixa do DeepDTA, mais KronRLS, SimBoost e DeepDTA completo, nas mesmas partições',
  },
  {
    texto: 'Discutir as limitações e potencialidades da abordagem proposta.',
    secao: 'achados',
    rotuloSecao: 'achados e limites',
    evidencia: '5 achados medidos · 7 limitações declaradas',
  },
]

/* Fatos dos conjuntos que sustentam o primeiro objetivo específico. */
export const fichaConjuntos = [
  { rotulo: 'Fármacos', davis: '68', kiba: '2.111' },
  { rotulo: 'Proteínas', davis: '442', kiba: '229' },
  { rotulo: 'Pares com afinidade medida', davis: '30.056', kiba: '118.254' },
  { rotulo: 'Partição de teste', davis: '5.010', kiba: '19.709' },
  { rotulo: 'Grandeza do rótulo', davis: 'pKd = −log₁₀(Kd/10⁹)', kiba: 'KIBA score' },
  { rotulo: 'Origem do rótulo', davis: 'Kd medido', kiba: 'combina Ki, Kd e IC50' },
  { rotulo: 'Rótulos no teto do ensaio', davis: '69,6%', kiba: '—' },
  { rotulo: 'Sequências de proteína distintas', davis: '379 de 442', kiba: '229 de 229' },
  { rotulo: 'SMILES distintos', davis: '68 de 68', kiba: '2.068 de 2.111' },
  { rotulo: 'Truncamento da proteína', davis: '1.200 posições', kiba: '1.000 posições' },
]

// ------------------------------------------------------- etapas do pipeline
export const etapas = [
  {
    id: 'entrada',
    titulo: 'Entrada: só texto',
    resumo: 'Cada fármaco é um SMILES; cada proteína, uma cadeia de aminoácidos.',
    detalhe:
      'O SMILES escreve a molécula como texto (C = carbono, O = oxigênio, "=" = ligação dupla, parênteses = ramificação). A proteína é uma letra por aminoácido. Nenhuma estrutura 3D é usada — só o que os conjuntos Davis e KIBA distribuem.',
  },
  {
    id: 'codificar',
    titulo: 'Codificadores congelados',
    resumo: 'ChemBERTa lê o SMILES; ProtBERT lê a sequência. Pesos congelados, sem ajuste fino.',
    detalhe:
      'São dois Transformers pré-treinados por preenchimento de lacunas (masked language modeling). Eles já leram milhões de moléculas e proteínas; aqui entram como extratores de características, com os pesos fixos em revisões declaradas, de modo que os vetores possam ser regerados de forma idêntica.',
  },
  {
    id: 'pooling',
    titulo: 'Agregação por média',
    resumo: 'Média dos estados da última camada, ponderada pela máscara de atenção.',
    detalhe:
      'Cada token tem o seu vetor; a média ponderada pela máscara reduz a sequência inteira a um vetor de tamanho fixo — 768 para o fármaco, 1.024 para a proteína. Diferente do DeepDTA, que usa max-pooling global sobre filtros convolucionais treinados na tarefa: a média não privilegia nenhum trecho e descarta a informação de onde o sinal estava.',
  },
  {
    id: 'fusao',
    titulo: 'Concatenação: 1.792 dimensões',
    resumo: '768 + 1.024 = 1.792, padronizados por z-score com estatísticas só do treino.',
    detalhe:
      'Os dois vetores são justapostos, sem modelar interação entre as modalidades. A padronização por dimensão usa média e desvio estimados apenas nos pares de treinamento — sem vazamento para validação ou teste.',
  },
  {
    id: 'cabeca',
    titulo: 'Cabeça densa do DeepDTA',
    resumo: '1024 → 1024 → 512 → 1, ReLU, dropout 0,1, Adam, MSE.',
    detalhe:
      'A configuração reproduz a cabeça de regressão do DeepDTA de propósito: assim a única variável que muda em relação ao baseline é a origem das representações. Os dois acréscimos declarados são a padronização da entrada e a parada antecipada (paciência 10).',
  },
  {
    id: 'saida',
    titulo: 'Saída: um número',
    resumo: 'A afinidade prevista do par. É regressão, não classificação.',
    detalhe:
      'No Davis a escala é pKd; no KIBA, o KIBA score. Avaliação com erro quadrático médio, sua raiz e índice de concordância — as mesmas métricas dos trabalhos usados como referência.',
  },
]

// ----------------------------------------------------------------- achados
export const achados = [
  {
    titulo: 'Contra o baseline de representação fixa, a vantagem é grande',
    numero: '−55% e −51%',
    unidade: 'de MSE no Davis e no KIBA',
    texto:
      'O próprio artigo do DeepDTA avalia representações pré-calculadas e fixas — similaridade Smith-Waterman e Pubchem Sim — na mesma cabeça densa: MSE 0,608 no Davis e 0,502 no KIBA. Trocando-as pelos embeddings do ChemBERTa e do ProtBERT, e mantendo todo o resto igual, o MSE cai para 0,2713 e 0,2452, e o índice de concordância sobe 0,082 e 0,099. É a única comparação em que só a representação muda, e nela a abordagem vence nos dois conjuntos.',
    cor: 'saida',
  },
  {
    titulo: 'Contra o aprendizado de ponta a ponta, a conclusão depende do conjunto',
    numero: '0,010 × 0,051',
    unidade: 'de MSE até o DeepDTA completo',
    texto:
      'No Davis a abordagem praticamente empata com o DeepDTA e supera o SimBoost em MSE. No KIBA fica 0,051 atrás — cinco vezes mais. O Davis tem 68 fármacos e o KIBA, 2.111: quanto mais escassos os dados da tarefa, mais vale uma representação já aprendida em outro corpus; quanto mais abundantes, mais vale aprender a representação sob supervisão da própria afinidade.',
    cor: 'farmaco',
  },
  {
    titulo: 'Sobreajuste confirmado nos dois conjuntos',
    numero: '2,4× e 2,2×',
    unidade: 'erro de teste ÷ erro de treino',
    texto:
      'O erro de treinamento (0,1133 no Davis, 0,1093 no KIBA) é menor que o erro de teste publicado pelo DeepDTA: a informação está nas representações, o que falha é a generalização. As razões são quase iguais nos dois conjuntos, apesar de o KIBA ter quase 4× mais pares de treinamento — ou seja, o sobreajuste não se explica pela escassez de dados de um conjunto específico.',
    cor: 'alerta',
  },
  {
    titulo: 'A cabeça densa recebe 9,3× mais dimensões',
    numero: '1.792 × 192',
    unidade: 'entrada da cabeça densa',
    texto:
      'A cabeça 1024-1024-512 e o dropout de 0,1 foram escolhidos por busca de hiperparâmetros para uma entrada de 192 dimensões. Reutilizá-la intacta, por comparabilidade, multiplica por ~9 os parâmetros da primeira camada (1,84 milhão contra 197 mil) com a mesma quantidade de dados e uma regularização não calibrada para esse regime. É uma hipótese que estes experimentos não isolam, e há contra-evidência: a variante de representação fixa do próprio artigo entrega perfis de similaridade de dimensionalidade igual ou maior nessa mesma cabeça e tem desempenho muito pior. A dimensionalidade, isolada, não explica a diferença — a qualidade da representação pesa mais.',
    cor: 'fusao',
  },
  {
    titulo: 'O próprio benchmark tem um teto',
    numero: '0,0322',
    unidade: 'piso de MSE no Davis (12% do erro)',
    texto:
      'O Davis tem 442 proteínas, mas só 379 sequências distintas: mutantes e formas fosforiladas recebem a sequência da proteína selvagem. São 18 grupos e 81 entradas (18% do conjunto) com embedding idêntico e afinidades diferentes — diferença mediana de 1,77 de pKd dentro do par, contra desvio padrão de 0,89 no conjunto. Isso estabelece um erro irredutível para qualquer modelo que receba apenas a sequência, e afeta igualmente todos os baselines, que usam os mesmos arquivos.',
    cor: 'proteina',
  },
  {
    titulo: 'Dois terços dos rótulos do Davis estão no teto do ensaio',
    numero: '69,6%',
    unidade: 'das medições censuradas em pKd 5,0',
    texto:
      'Valor censurado: o ensaio não distingue abaixo daquele limite. Parte do acerto no Davis é acertar esse piso constante, no nosso resultado e nos publicados. No conjunto de teste, 48,0% dos pares estão empatados e ficam fora do índice de concordância, que só conta pares com afinidade observada distinta (no KIBA, 5,7%).',
    cor: 'saida',
  },
]

export const limitacoes = [
  'Dois conjuntos, ambos restritos a quinases — não se estende a outras famílias de proteínas.',
  'Uma única estratégia de combinação: concatenação, que não modela interação entre as modalidades.',
  'Codificadores sempre congelados; o ajuste fino não foi avaliado.',
  'Baselines não reimplementados — a comparação usa os valores publicados sobre as mesmas partições.',
  'Entradas truncadas em 512 tokens (SMILES) e 1.000 / 1.200 posições (proteínas do KIBA / Davis).',
  'No Davis, os arquivos distribuídos pelo DeepDTA trazem 68 dos 72 fármacos do estudo original.',
  'Nenhuma validação experimental em laboratório.',
]

export const futuros = [
  {
    titulo: 'Atacar o sobreajuste',
    texto:
      'Ajuste fino dos codificadores e, a menor custo, mais regularização ou uma projeção linear que reduza as 1.792 dimensões antes da cabeça densa.',
  },
  {
    titulo: 'Substituir a concatenação',
    texto:
      'Atenção cruzada entre os tokens do fármaco e os da proteína, capaz de representar a interação em vez de apenas justapor os vetores.',
  },
  {
    titulo: 'Variar os codificadores',
    texto:
      'ChemBERTa-2, MoLFormer, ProtT5, ESM-2 — e representações estruturais ou em grafo, que descrevem a molécula pela topologia.',
  },
  {
    titulo: 'Endurecer o protocolo',
    texto:
      'Medir a generalização para fármacos e proteínas não vistos no treino, cenário mais próximo da triagem real, e usar a sequência efetiva de cada mutante do Davis.',
  },
]

/* ========================================================================
   ACRÉSCIMOS PARA A DEFESA
   Blocos abaixo seguem a organização do artigo, para que a apresentação
   percorra as mesmas seções na mesma ordem. A fonte de cada número está
   indicada no comentário, com a seção do artigo entre parênteses.
   ======================================================================== */

// ------------------------------------------------------------ identificação
export const identificacao = {
  titulo: 'Uso de ChemBERTa e ProtBERT na predição de afinidade fármaco-alvo',
  subtitulo: 'um estudo com os conjuntos Davis e KIBA',
  autora: 'Nicole França Martins',
  orientadora: 'Profa. Esp. Fernanda Pereira Gomes',
  coorientador: 'Prof. Dr. Jackson Gomes de Souza',
  curso: 'Bacharelado em Engenharia de Software',
  instituicao: 'Centro Universitário Luterano de Palmas',
  ano: '2026',
}

// ----------------------------------------------------- problema (artigo §1)
export const problema = {
  contexto: [
    {
      numero: '12 a 15',
      unidade: 'anos',
      texto:
        'é o tempo que um fármaco leva da descoberta até a aprovação. O investimento total chega a cerca de US$ 1,8 bilhão.',
      fonte: 'Vefghi, Rahmati e Akbari (2025)',
      cor: 'alerta',
    },
    {
      numero: 'Triagem',
      unidade: 'o que o método computacional faz',
      texto:
        'Estimar a afinidade de pares ainda não testados reduz o número de candidatos que precisam ir ao laboratório. Não substitui o ensaio experimental: depende dele, porque é dele que vêm os rótulos.',
      fonte: 'Debnath, Rana e Ghosh (2025)',
      cor: 'saida',
    },
    {
      numero: 'Regressão',
      unidade: 'e não classificação binária',
      texto:
        'Dizer se um par interage exige um limiar arbitrário, trata ligação fraca e forte como iguais e supõe que pares sem registro sejam negativos. A intensidade é contínua, e é ela que se quer prever.',
      fonte: 'Pahikkala et al. (2015); He et al. (2017)',
      cor: 'fusao',
    },
  ],
  lacuna: {
    titulo: 'A lacuna que o trabalho investiga',
    paragrafos: [
      'Fármacos e proteínas não entram em um modelo na forma biológica: precisam virar vetores. O ChemBERTa e o ProtBERT produzem esses vetores, mas foram pré-treinados de forma independente, cada um sobre o seu tipo de sequência, e de maneira autossupervisionada — preenchendo lacunas em texto, sem rótulo algum.',
      'Nenhum dos dois recebeu qualquer informação de afinidade. A relação entre os dois lados só pode ser aprendida depois, pelo modelo que recebe as representações combinadas. Por isso não é evidente que vetores congelados, prontos, bastem para estimar a intensidade da interação.',
    ],
  },
  questao: {
    rotulo: 'Questão de pesquisa',
    texto:
      'As representações geradas pelo ChemBERTa e pelo ProtBERT, utilizadas sem ajuste fino, contêm informação suficiente para estimar a intensidade da interação fármaco-alvo com desempenho comparável ao de abordagens que aprendem suas representações durante o próprio treinamento para essa tarefa?',
    desdobramento: [
      'Contêm a informação?',
      'O desempenho é comparável?',
    ],
    nota: 'A resposta é dada na última seção, separadamente para cada uma das duas partes — e os vereditos são diferentes.',
  },
  foraDoEscopo: [
    'Não propõe novos modelos transformer.',
    'Não realiza ajuste fino dos modelos pré-treinados.',
    'Não compara experimentalmente diferentes formas de representação molecular e proteica.',
    'Não reimplementa as abordagens de referência: usa os valores publicados sobre as mesmas partições.',
  ],
}

// --------------------------------------------- fundamentação (artigo §2)
/* Conceitos mínimos para acompanhar a abordagem. Cada cartão traz o que é e
   por que importa neste trabalho — não um resumo da literatura. */
export const fundamentos = [
  {
    termo: 'SMILES',
    oQueE:
      'A molécula escrita como texto: cada átomo é o símbolo do seu elemento, "=" é ligação dupla, parênteses são ramificações, números marcam anéis.',
    aqui: 'É a forma em que os fármacos vêm nos conjuntos Davis e KIBA, e a entrada que o ChemBERTa lê.',
    exemplo: 'Aspirina · CC(=O)OC1=CC=CC=C1C(=O)O',
    cor: 'farmaco',
  },
  {
    termo: 'Sequência de aminoácidos',
    oQueE:
      'A estrutura primária da proteína: uma letra por aminoácido, lida do N-terminal ao C-terminal. Armazenada em formato FASTA.',
    aqui: 'É a entrada do ProtBERT. Como o SMILES, não descreve a estrutura tridimensional — só a ordem.',
    exemplo: 'M F V F L V L L P L V S S Q C V N L …',
    cor: 'proteina',
  },
  {
    termo: 'Embedding',
    oQueE:
      'Vetor contínuo que representa um símbolo ou uma sequência, aprendido a partir de padrões nos dados, de modo que entradas parecidas fiquem próximas no espaço.',
    aqui: 'Substitui a codificação one-hot, que é esparsa e não expressa relação nenhuma entre símbolos: dois seriam apenas iguais ou diferentes.',
    exemplo: '768 números por fármaco · 1.024 por proteína',
    cor: 'fusao',
  },
  {
    termo: 'Transformer e autoatenção',
    oQueE:
      'Arquitetura sem recorrência, em que cada elemento da sequência pondera a relevância de todos os outros. Produz representações contextuais: o vetor de um token depende dos vizinhos.',
    aqui: 'É o que permite que o mesmo C do SMILES receba vetores diferentes conforme esteja em cadeia aberta ou em anel, e que um mesmo aminoácido difira conforme a região.',
    exemplo: 'ChemBERTa: 6 camadas · ProtBERT: 30 camadas',
    cor: 'saida',
  },
  {
    termo: 'Pré-treino e congelamento',
    oQueE:
      'O modelo aprende primeiro sobre um volume grande de dados sem rótulo, recuperando tokens mascarados. Depois pode ser reaproveitado por ajuste fino ou como extrator de características, com os pesos fixos.',
    aqui: 'Aqui é a segunda forma. O ajuste fino especializaria as representações na tarefa, deslocando justamente o que se quer avaliar.',
    exemplo: 'ZINC (ChemBERTa) · UniRef100 (ProtBERT)',
    cor: 'alerta',
  },
  {
    termo: 'Agregação',
    oQueE:
      'O codificador devolve um vetor por token; a rede precisa de tamanho fixo. A agregação resume n vetores em um só — por média, pelo token inicial ou pelo máximo de cada dimensão.',
    aqui: 'Adotou-se a média ponderada pela máscara de atenção, escolha testada contra a alternativa e registrada na metodologia.',
    exemplo: 'e = g(h₁, h₂, …, hₙ), com e ∈ ℝᵈ',
    cor: 'farmaco',
  },
  {
    termo: 'Perceptron multicamadas',
    oQueE:
      'Rede feedforward de camadas densas com ativação não linear. A camada de saída tem um único neurônio sem ativação, porque a tarefa é de regressão.',
    aqui: 'É o único componente treinado com valores de afinidade. O gradiente não se estende aos codificadores.',
    exemplo: '1.792 → 1024 → 1024 → 512 → 1',
    cor: 'fusao',
  },
  {
    termo: 'MSE e índice de concordância',
    oQueE:
      'O MSE mede a magnitude do desvio e pune erros grandes; o CI mede a preservação da ordem entre pares. Um modelo pode errar a escala e ainda ordenar bem, e vice-versa.',
    aqui: 'São as duas métricas que os trabalhos de referência reportam — por isso são as da comparação. O CI não é diferenciável e só serve para avaliar.',
    exemplo: 'CI 0,5 = ordenação aleatória · 1,0 = perfeita',
    cor: 'saida',
  },
]

/* Abordagens de referência, descritas pelo que cada uma faz com a
   representação — o eixo que separa este trabalho delas (artigo §2.5). */
export const trabalhosRelacionados = [
  {
    nome: 'KronRLS',
    autores: 'Pahikkala et al. (2015)',
    representacao: 'Matrizes de similaridade entre fármacos e entre proteínas',
    predicao: 'Mínimos quadrados regularizados sobre o produto dos dois núcleos',
    contribuicao:
      'Mostrou que o desempenho reportado depende do cenário de divisão dos dados: no Davis, o CI do próprio KronRLS cai de 0,883 para 0,670 só mudando o que o teste pode conter.',
    classe: 'outro',
  },
  {
    nome: 'SimBoost',
    autores: 'He et al. (2017)',
    representacao: 'Atributos construídos à mão a partir das redes de similaridade e de interação',
    predicao: 'Árvores de regressão por gradient boosting',
    contribuicao:
      'Troca as matrizes de similaridade por engenharia de atributos explícita, incluindo vetores latentes de fatoração matricial.',
    classe: 'outro',
  },
  {
    nome: 'DeepDTA',
    autores: 'Öztürk, Özgür e Ozkirimli (2018)',
    representacao: 'Aprendida por blocos convolucionais, sob supervisão da própria afinidade',
    predicao: 'Concatenação + três camadas densas (1024-1024-512)',
    contribuicao:
      'Referência central deste trabalho: mesmas entradas, mesmos conjuntos, mesmas partições. A cabeça densa é reproduzida aqui para que a origem da representação seja a única variável.',
    classe: 'ponta',
    principal: true,
  },
  {
    nome: 'MREDTA',
    autores: 'Sun et al. (2024)',
    representacao: 'BERT + codificadores transformer em paralelo, com conexão residual',
    predicao: 'Camadas lineares com normalização, descarte e ReLU',
    contribuicao:
      'Fica fora da comparação quantitativa por adotar divisão própria (5:1), e não as seis partições. Entra qualitativamente: mostra que uma abordagem baseada em BERT pode superar o DeepDTA.',
    classe: 'ponta',
  },
]

// ---------------------------------------------- metodologia (artigo §3)
export const caracterizacao = [
  {
    termo: 'Aplicada',
    texto:
      'Produz conhecimento voltado a um problema específico: estimar computacionalmente a afinidade entre fármacos e proteínas-alvo.',
  },
  {
    termo: 'Experimental',
    texto:
      'Implementa a abordagem, treina a rede e observa o efeito da troca do conjunto de dados sobre as métricas obtidas.',
  },
  {
    termo: 'Quantitativa',
    texto:
      'O desempenho é medido por métricas numéricas — MSE, RMSE e índice de concordância — sobre conjuntos públicos.',
  },
]

/* Protocolo experimental (artigo §3.8). Tudo o que é herdado do trabalho de
   referência está marcado como tal; o que foi acrescentado está declarado. */
export const protocolo = {
  herdado: [
    {
      item: 'Partições',
      valor: 'arquivos oficiais do DeepDTA',
      detalhe:
        'Seis partes por conjunto: uma de teste independente, cinco de validação cruzada. Usados os próprios train_fold_setting1.txt e test_fold_setting1.txt, não uma divisão gerada aqui. Verificada a ausência de sobreposição.',
    },
    {
      item: 'Execuções',
      valor: '5 rotações',
      detalhe:
        'Em cada uma, uma dobra atua como validação e quatro como treinamento. Os cinco modelos são avaliados sobre o mesmo teste; reporta-se média e desvio padrão.',
    },
    {
      item: 'Hiperparâmetros',
      valor: 'sem busca',
      detalhe:
        'Adotados integralmente do trabalho de referência, inclusive a cabeça 1024-1024-512 e o dropout de 0,1, para que a comparação não misture ganho de ajuste com efeito da representação.',
    },
    {
      item: 'Semente',
      valor: 'fixa em 0',
      detalhe:
        'Inicialização dos pesos e embaralhamento dos lotes controlados. A variabilidade reportada vem só da composição das dobras — como no protocolo de referência.',
    },
  ],
  acrescentado: [
    {
      item: 'Parada antecipada',
      valor: 'paciência 10',
      detalhe:
        'O treino para quando o MSE de validação deixa de cair por dez épocas, e os pesos da melhor época são restaurados. Não consta do trabalho de referência; foi acrescentado para evitar épocas sem ganho.',
    },
    {
      item: 'Épocas máximas',
      valor: '100 → 200',
      detalhe:
        'Decorrência da parada antecipada, e necessária: em duas das cinco execuções do KIBA a melhor época foi a 102ª e a 112ª. No Davis o limite original não seria restritivo (melhores épocas entre a 35ª e a 63ª).',
    },
    {
      item: 'Padronização da entrada',
      valor: 'z-score por dimensão',
      detalhe:
        'Estimada só sobre as dobras de treinamento, excluindo validação e teste. Necessária porque os dois blocos vêm de modelos independentes: no KIBA, a norma média do bloco molecular é 16,58 contra 2,87 do proteico — sem padronizar, o fármaco dominaria a primeira camada.',
    },
  ],
  isolamento:
    'O conjunto de teste não participou de nenhuma etapa de definição da arquitetura, de parada do treinamento ou de estimação dos parâmetros de padronização. Quanto a vazamento pelos modelos pré-treinados: ambos foram pré-treinados apenas por modelagem de linguagem mascarada sobre sequências, sem qualquer supervisão por valores de afinidade, e nenhum dos checkpoints foi previamente ajustado para a tarefa nem treinado sobre Davis ou KIBA.',
}

/* Decisões de método que foram testadas em vez de assumidas (artigo §3.4 e
   §3.5). São as perguntas mais prováveis da banca sobre a metodologia. */
export const decisoes = [
  {
    pergunta: 'Por que média dos tokens, e não o vetor do token inicial?',
    resposta:
      'Porque a média venceu nas três medidas de validação externa. E a escolha não é cosmética: a similaridade de cosseno entre as duas formulações para a mesma molécula tem mediana de 0,663 — menor que a similaridade média entre fármacos distintos do conjunto, que é 0,894. Trocar a estratégia de agregação altera mais a representação de uma molécula do que trocar a própria molécula.',
    tabela: {
      colunas: ['Medida de validação externa', 'Média dos tokens', 'Token inicial'],
      linhas: [
        ['Similaridade estrutural do vizinho mais próximo (Tanimoto)', '0,518', '0,482'],
        ['Concordância entre proximidade e similaridade (ρ de Spearman)', '0,402', '0,189'],
        ['Similaridade entre perfis de afinidade de vizinhos', '0,698', '0,662'],
      ],
      nota: 'Conjunto KIBA, 2.111 moléculas. Em todas, valor maior indica melhor correspondência com informação externa ao modelo.',
    },
  },
  {
    pergunta: 'Os tokens especiais entram na média?',
    resposta:
      'Entram, e verificou-se que tanto faz. Excluí-los produz representações praticamente idênticas: cosseno com mediana de 0,9989 nas moléculas e 0,99999 nas proteínas. Nas proteínas eles são 0,32% dos tokens agregados; nas moléculas, 4,3%. Preservou-se a formulação mais simples, que dispensa recalcular os vetores.',
  },
  {
    pergunta: 'Quanto se perde no truncamento?',
    resposta:
      'Nas moléculas, nada: o limite de 512 tokens é o da arquitetura e a maior cadeia do KIBA ocupa 502 — nenhuma foi truncada. Nas proteínas, perde-se: 61 das 442 do Davis (14%) e 45 das 229 do KIBA (20%) excedem o limite. No pior caso, a representação cobre 47,0% da MTOR e 24,2% da DNA-PK. Os limites (1.200 e 1.000) são os do trabalho de referência, mantidos por comparabilidade.',
  },
  {
    pergunta: 'Por que não ajuste fino?',
    resposta:
      'Por delimitação, não por descuido. O objetivo é avaliar as representações tais como os modelos pré-treinados as produzem; o ajuste fino as especializaria na predição de afinidade e deslocaria o objeto de avaliação. A alternativa fica registrada como o primeiro trabalho futuro, e é a que ataca diretamente o sobreajuste diagnosticado.',
  },
]

/* Ressalvas das métricas (artigo §3.9). O que os números não dizem. */
export const ressalvasMetricas = [
  {
    metrica: 'MSE no Davis',
    ressalva:
      '69,2% das interações do teste valem exatamente 5,0 — o teto do ensaio, que indica ausência de ligação detectável, não uma medida de afinidade. O erro reflete em parte o ajuste a essa concentração.',
    contraponto:
      'Ainda assim não é trivialmente satisfeito: um preditor constante no limite de detecção obtém 1,005 e um constante na média, 0,802 — contra 0,2713 do modelo.',
  },
  {
    metrica: 'Índice de concordância',
    ressalva:
      'Só conta pares de afinidade observada distinta. No teste do Davis isso exclui 48,0% das comparações; no KIBA, 5,7%. O CI do Davis incide sobre pouco mais da metade dos pares.',
    contraponto:
      'Leia-se, no Davis, como a ordenação entre os pares que o ensaio efetivamente discriminou — e não entre o conjunto completo.',
  },
  {
    metrica: 'Entre conjuntos',
    ressalva:
      'Os valores de Davis e KIBA não são comparáveis entre si: pKd de um lado, escore KIBA pré-processado do outro, com unidades e significados distintos.',
    contraponto: 'Por isso toda comparação com a literatura é feita separadamente, conjunto a conjunto.',
  },
]

// ------------------------------------------------- conclusão (artigo §5.2)
export const conclusao = {
  partes: [
    {
      pergunta: 'A informação está nas representações congeladas?',
      veredito: 'Sim',
      tom: 'saida',
      argumento:
        'O MSE medido sobre as dobras de treinamento — 0,1133 no Davis e 0,1093 no KIBA — é inferior ao erro de teste publicado pelo DeepDTA para os mesmos conjuntos, de 0,261 e 0,194. Não é uma comparação de desempenho, já que erro de treino e erro de teste não são grandezas equivalentes, mas basta para o ponto: as representações congeladas permitem ajustar os dados de afinidade com erro da mesma ordem do que o método de referência alcança em dados novos. A informação necessária à tarefa está nos vetores, embora nenhuma afinidade tenha sido fornecida durante o pré-treinamento.',
    },
    {
      pergunta: 'O desempenho é comparável?',
      veredito: 'Depende do conjunto',
      tom: 'alerta',
      argumento:
        'No Davis, sim: MSE 0,2713 e CI 0,8716 situam a abordagem no patamar do KronRLS e do SimBoost, a 0,010 de MSE do DeepDTA — diferença inferior a um terço do piso de erro irredutível de 0,0322 que o próprio conjunto impõe. No KIBA, não: a diferença é de 0,051, cinco vezes maior, e a abordagem supera apenas o KronRLS.',
    },
  ],
  sintese: {
    titulo: 'Por que a assimetria entre os dois conjuntos',
    texto:
      'O Davis tem 68 fármacos; o KIBA, 2.111. Quanto mais escassos os dados da tarefa, maior a vantagem relativa de uma representação já aprendida em um corpus amplo; quanto mais abundantes, maior a vantagem de aprender a representação sob supervisão da própria afinidade. É o comportamento esperado de transferência de aprendizado.',
    fecho:
      'As representações pré-treinadas dispensam o treinamento de codificadores específicos e produzem uma abordagem funcional — mas não substituem o aprendizado de representações durante o treinamento quando o conjunto é suficientemente grande.',
  },
  gargalo: {
    titulo: 'E o que limita o desempenho não é a informação',
    texto:
      'É a generalização. O erro de teste é 2,41 e 2,22 vezes maior que o de treino no Davis e no KIBA. A proximidade entre essas duas razões, apesar de o KIBA ter quase quatro vezes mais pares de treinamento, aponta a dimensionalidade da entrada como fator mais determinante que o volume de dados: a cabeça densa recebe 1.792 dimensões sob hiperparâmetros de regularização calibrados, no trabalho de referência, para uma entrada de 192.',
  },
}

export const contribuicoes = [
  {
    titulo: 'Um fluxo reproduzível de extração',
    texto:
      'Versões dos modelos fixadas por identificador de revisão, critério de agregação explicitado e limites de truncamento documentados — de modo que os vetores possam ser regerados de forma idêntica.',
  },
  {
    titulo: 'Integração sob protocolo idêntico ao da literatura',
    texto:
      'ChemBERTa e ProtBERT em uma tarefa de regressão de afinidade, com a cabeça densa do DeepDTA reproduzida, isolando a origem das representações como única variável.',
  },
  {
    titulo: 'Avaliação em dois conjuntos contrastantes',
    texto:
      'Escala e distribuição diferentes, e a conclusão sobre a utilidade de representações congeladas não é a mesma nos dois — resultado que não apareceria em um estudo restrito a um único conjunto.',
  },
  {
    titulo: 'Duas propriedades dos benchmarks que a literatura comparada não reporta',
    texto:
      'A censura de 69,6% das medições do Davis no limite de detecção e as 379 sequências distintas para 442 proteínas, que estabelece um piso de erro. Ambas afetam igualmente os métodos de referência, que usam os mesmos arquivos.',
  },
  {
    titulo: 'Evidência empírica sobre codificadores congelados em DTA',
    texto:
      'Quantificando o custo dessa escolha em cada conjunto, com o diagnóstico de sobreajuste que indica onde esse custo se origina.',
  },
]

// ------------------------------------------------ roteiro da apresentação
/* Seções na ordem da defesa, espelhando a organização do artigo.
   `fala` é o fio condutor de cada parada; `pergunta` antecipa o que a banca
   costuma perguntar ali, com a resposta curta. Visível só no modo roteiro
   (tecla R) — não aparece para quem lê o site normalmente. */
export const secoes = [
  {
    id: 'abertura',
    nome: 'Abertura',
    etapa: 'Abertura',
    fala: 'Prever o quanto um fármaco se liga a uma proteína, a partir de texto. Dois modelos de linguagem congelados fazem a representação; só a rede densa é treinada.',
    pergunta: null,
  },
  {
    id: 'problema',
    nome: 'Problema',
    etapa: 'Introdução',
    fala: 'Desenvolver um fármaco leva 12 a 15 anos. O método computacional não substitui o ensaio: reduz quantos candidatos chegam até ele. E a lacuna é específica — os dois codificadores nunca viram um valor de afinidade.',
    pergunta: {
      q: 'Por que regressão e não classificação?',
      a: 'A classificação exige limiar arbitrário, trata ligação fraca e forte como iguais e supõe que par sem registro seja negativo. A intensidade é contínua.',
    },
  },
  {
    id: 'objetivos',
    nome: 'Objetivos',
    etapa: 'Introdução',
    fala: 'Objetivo geral e os sete específicos. Cada um aponta para a seção que o demonstra, com a evidência ao lado.',
    pergunta: {
      q: 'O trabalho propõe uma arquitetura nova?',
      a: 'Não, e isso está declarado. A organização codificador pré-treinado + módulo preditivo já existe na literatura (PLAPT). A contribuição é a avaliação dessa configuração sob protocolo idêntico ao da referência.',
    },
  },
  {
    id: 'fundamentos',
    nome: 'Fundamentação',
    etapa: 'Referencial teórico',
    fala: 'Os conceitos mínimos para acompanhar: o que é SMILES, o que é embedding, o que o transformer acrescenta, e o que significa usar um modelo congelado.',
    pergunta: {
      q: 'Molécula é linguagem?',
      a: 'Não. O termo é analogia. O que a sequência compartilha com a linguagem é a estrutura ordenada de símbolos, que modelos de atenção sabem explorar.',
    },
  },
  {
    id: 'arquitetura',
    nome: 'Arquitetura',
    etapa: 'Métodos',
    fala: 'O caminho de um par até a afinidade prevista, em seis etapas. Azul é fármaco, laranja é proteína, violeta é a combinação. A linha tracejada marca o que não recebe gradiente.',
    pergunta: {
      q: 'Por que concatenação simples?',
      a: 'Porque é a mesma combinação do trabalho de referência. Trocá-la quebraria o isolamento da variável. A atenção cruzada é o segundo trabalho futuro.',
    },
  },
  {
    id: 'metodologia',
    nome: 'Metodologia',
    etapa: 'Métodos',
    fala: 'O protocolo é o da referência, com três acréscimos declarados. E as decisões de agregação foram testadas, não assumidas.',
    pergunta: {
      q: 'Como garante que não houve vazamento?',
      a: 'Partições oficiais, padronização estimada só no treino, teste fora de toda decisão. E o pré-treino dos dois modelos é só modelagem de linguagem mascarada: nenhum valor de afinidade entrou neles.',
    },
  },
  {
    id: 'resultados',
    nome: 'Resultados',
    etapa: 'Resultados',
    fala: 'Primeiro a comparação controlada, a única em que só a representação muda: o erro cai pela metade. Depois o panorama contra todos os métodos publicados, e o diagnóstico de sobreajuste.',
    pergunta: {
      q: 'A diferença para o DeepDTA é significativa?',
      a: 'Não dá para afirmar. Não se dispõe dos resultados individuais de cada execução das referências, só das médias e desvios — então não há teste estatístico possível. Isso está registrado na metodologia.',
    },
  },
  {
    id: 'predicoes',
    nome: 'Predições',
    etapa: 'Resultados',
    fala: 'Previsto contra observado no conjunto de teste. No Davis, a faixa densa em 5,0 é a censura do ensaio aparecendo no gráfico.',
    pergunta: {
      q: 'Por que tanta coisa empilhada em 5,0 no Davis?',
      a: 'É o teto do ensaio: Kd acima de 10.000 nM. Não é medida de afinidade, é ausência de ligação detectável — 69,6% do conjunto.',
    },
  },
  {
    id: 'espaco',
    nome: 'Espaço dos embeddings',
    etapa: 'Resultados',
    fala: 'Antes de treinar, vale olhar para os vetores: moléculas e proteínas projetadas em 2D, coloridas por propriedade conhecida.',
    pergunta: {
      q: 'O modelo usa essa projeção?',
      a: 'Não. O modelo recebe os vetores completos, 768 e 1.024 dimensões. A projeção é só visualização.',
    },
  },
  {
    id: 'achados',
    nome: 'Achados',
    etapa: 'Discussão',
    fala: 'Seis resultados com número medido por trás. Os dois primeiros são os que respondem à questão; os quatro seguintes explicam o limite.',
    pergunta: {
      q: 'O resultado inferior prova que ChemBERTa e ProtBERT são piores?',
      a: 'Não. A troca de codificadores altera ao mesmo tempo arquitetura, regime de treinamento e dimensionalidade da entrada. Isso está registrado como ressalva, nos dois sentidos.',
    },
  },
  {
    id: 'conclusao',
    nome: 'Conclusão',
    etapa: 'Considerações finais',
    fala: 'A questão tem duas partes e os vereditos são diferentes: a informação está lá, o desempenho comparável depende do conjunto. E o gargalo é a generalização, não a representação.',
    pergunta: {
      q: 'Então a abordagem funciona ou não?',
      a: 'Funciona, com custo conhecido: dispensa treinar codificadores e empata no conjunto pequeno, mas não substitui o aprendizado sob supervisão quando há dado abundante.',
    },
  },
  {
    id: 'limites',
    nome: 'Limites e futuro',
    etapa: 'Considerações finais',
    fala: 'O que o trabalho não mostra, declarado, e os quatro desdobramentos que isso abre.',
    pergunta: {
      q: 'Qual o próximo passo mais importante?',
      a: 'Medir a generalização para fármacos e proteínas não vistos no treino. O cenário avaliado aqui é o mais permissivo, e Pahikkala et al. mostram que o CI pode cair de 0,883 para 0,670 só mudando isso.',
    },
  },
]
