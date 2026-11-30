# Apresentação do TCC — predição de afinidade fármaco-alvo

Site em React que serve a dois usos ao mesmo tempo: página pública do trabalho
e **apresentação da defesa**. As seções seguem a mesma ordem do artigo —
problema e questão de pesquisa, objetivos, fundamentação, arquitetura,
metodologia, resultados, discussão e conclusão — e podem ser percorridas pelo
teclado, uma de cada vez.

## Apresentar

| Tecla | Ação |
|---|---|
| `→` `↓` `PageDown` | próxima seção |
| `←` `↑` `PageUp` | seção anterior |
| `Home` / `End` | primeira / última |
| `R` | roteiro de fala — o que dizer ali e a pergunta provável da banca, com a resposta curta |
| `?` | lista de atalhos |
| `Esc` | fecha tudo |

As setas de um apresentador sem fio enviam `PageUp`/`PageDown`, então o
controle remoto funciona sem configuração. O roteiro começa fechado e só
aparece para quem aperta `R`: não vaza para quem abre o site.

A barra de progresso no topo e o indicador `03/12` no canto mostram onde a
apresentação está. O menu do topo destaca a seção corrente.

`Ctrl+P` imprime uma versão em papel, uma seção por página, sem os controles.

## Rodar

```bash
cd web
npm install
npm run dev      # http://localhost:5173
npm run build    # gera dist/
```

## Publicar na Vercel

A Vercel detecta Vite automaticamente. Em um repositório onde o site não está
na raiz, configurar no painel do projeto:

- **Root Directory:** `web`
- **Framework Preset:** Vite
- **Build Command:** `npm run build`
- **Output Directory:** `dist`

Ou, pela linha de comando, de dentro desta pasta:

```bash
npx vercel        # pré-visualização
npx vercel --prod # produção
```

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/conteudo.js` | **todos os números e textos**, com a fonte de cada bloco em comentário; inclui `secoes`, a lista canônica das seções e o roteiro de fala |
| `src/paleta.js` | cores em um lugar só (os gráficos em `<canvas>` não leem CSS) |
| `src/components/Apresentacao.jsx` | navegação por teclado, barra de progresso, piloto e roteiro |
| `src/components/Problema.jsx` | introdução (§1): contexto, a lacuna e a questão de pesquisa |
| `src/components/Fundamentos.jsx` | referencial teórico (§2): oito conceitos e as abordagens de referência |
| `src/components/Pipeline.jsx` | diagrama animado da arquitetura, com as seis etapas |
| `src/components/Metodologia.jsx` | métodos (§3): caracterização, protocolo herdado × acrescentado, decisões testadas, ressalvas das métricas |
| `src/components/Conclusao.jsx` | resposta à questão de pesquisa (§5.2) e contribuições (§5.3) |
| `src/components/ComparacaoControlada.jsx` | **a comparação em que só a representação muda** (ver abaixo) |
| `src/components/GraficoLiteratura.jsx` | MSE e CI contra KronRLS, SimBoost e DeepDTA, com a classe de cada método |
| `src/components/Sobreajuste.jsx` | erro de treino × erro de teste |
| `src/components/ScatterPredicoes.jsx` | previsto × observado no conjunto de teste |
| `src/components/MapaEmbeddings.jsx` | projeção 2D dos embeddings, colorida por propriedade |
| `src/data/*.json` | dados exportados do projeto (ver abaixo) |

## De onde vêm os dados

Os JSONs de `src/data/` são gerados por `scripts/exporta_dados.py`, a partir dos
arquivos do projeto (rodar da raiz do repositório):

```bash
venv/bin/python web/scripts/exporta_dados.py
```


| Arquivo | Origem |
|---|---|
| `mapa_farmacos.json`, `mapa_proteinas.json` | `embeddings/reduced/{drug,protein}_umap.npy` + `embeddings/{drug,protein}_properties.csv`, com as coordenadas normalizadas para [−1, 1] |
| `predicoes_davis.json`, `predicoes_kiba.json` | amostra de 2.500 pares de `resultados/predicoes_{davis,kiba}_cv5.npz` |
| `treino.json` | `resultados/treino_{davis,kiba}_{cv5,diag}.json` |

Os valores de MSE, CI, sobreajuste e os dos métodos de referência estão
digitados em `src/conteudo.js`, conferidos contra `NOTAS.md`.

## A comparação controlada

O site distingue duas comparações, porque elas não respondem à mesma pergunta:

1. **Representação fixa → mesma cabeça densa.** O próprio artigo do DeepDTA
   avalia uma variante em que representações pré-calculadas e congeladas
   (similaridade Smith-Waterman para as proteínas e Pubchem Sim para os
   fármacos) alimentam a mesma cabeça 1024-1024-512: **MSE 0,608 e CI 0,790 no
   Davis; MSE 0,502 e CI 0,710 no KIBA** (Tabelas 3 e 4, linha
   *DeepDTA / Smith-Waterman / Pubchem Sim*). É o baseline exato deste
   trabalho — mesma cabeça, mesmas partições, mesmas métricas, e a origem da
   representação como única variável. Contra ele, os embeddings do ChemBERTa e
   do ProtBERT reduzem o MSE em **55% no Davis e 51% no KIBA**.
2. **Ponta a ponta.** O DeepDTA completo (duas CNNs treinadas sob supervisão da
   afinidade) atinge MSE 0,261 / CI 0,878 no Davis e 0,194 / 0,863 no KIBA.
   É outra classe de arquitetura: ali a representação se adapta à tarefa.
   Serve para situar o resultado, não para isolar o efeito da representação.

As duas aparecem na seção **Resultados**: a primeira no quadro destacado, a
segunda no gráfico comparativo, onde cada método traz a sua classe no rótulo.

Valores conferidos no texto do artigo (arXiv:1801.10193v2), não de memória.

Esta comparação **não está no artigo do TCC**, que compara apenas contra
KronRLS, SimBoost e DeepDTA completo. Ela é mais favorável e mais rigorosa que
a do artigo, por isolar de fato a variável. Vale decidir se entra também no
texto — se entrar, a Seção 4.5 ganha uma linha, e a resposta à questão de
pesquisa (5.2) ganha um argumento direto.

A projeção UMAP aparece **apenas como visualização**: o modelo recebe os
embeddings completos (768d e 1024d), sem redução de dimensionalidade.

## Acessibilidade e cores

Tema escuro único. A paleta é a do método de visualização adotado, validada
para visão normal e para as três formas de daltonismo sobre a superfície
escura: azul `#3987e5` (Davis) × âmbar `#c98500` (KIBA), ΔE 30,7 em visão
normal e 27,4 no pior caso de daltonismo. Toda identidade por cor é
acompanhada de rótulo ou legenda, cada gráfico tem versão em tabela e as
animações respeitam `prefers-reduced-motion`.
