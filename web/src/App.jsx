/**
 * A página percorre as mesmas seções do artigo, na mesma ordem em que a
 * defesa as apresenta: problema e questão de pesquisa, objetivos,
 * fundamentação, arquitetura, metodologia, resultados, discussão e conclusão.
 *
 * A lista canônica das seções está em `secoes` (src/conteudo.js), e é usada
 * ao mesmo tempo pelo menu do topo e pela navegação por teclado.
 */
import { motion } from 'framer-motion'
import {
  achados,
  cabeca,
  codificadores,
  conjuntos,
  futuros,
  identificacao,
  limitacoes,
  resultados,
  secoes,
} from './conteudo'
import { cores, corConjunto } from './paleta'
import Apresentacao, { useSecaoAtual } from './components/Apresentacao'
import Problema from './components/Problema'
import Objetivos from './components/Objetivos'
import Fundamentos from './components/Fundamentos'
import Pipeline from './components/Pipeline'
import Metodologia from './components/Metodologia'
import ComparacaoControlada from './components/ComparacaoControlada'
import GraficoLiteratura from './components/GraficoLiteratura'
import Sobreajuste from './components/Sobreajuste'
import ScatterPredicoes from './components/ScatterPredicoes'
import MapaEmbeddings from './components/MapaEmbeddings'
import Conclusao from './components/Conclusao'
import { num } from './components/Dica'

const CORES_CONJUNTO = corConjunto

/* A abertura não entra no menu: é o topo da página. Alguns nomes aparecem
   encurtados ali, para que as onze entradas caibam em uma linha; o nome
   completo continua sendo o da seção, usado no roteiro. */
const MENU = secoes.filter((s) => s.id !== 'abertura')
const CURTO = {
  fundamentos: 'Teoria',
  metodologia: 'Método',
  espaco: 'Embeddings',
  limites: 'Limites',
}

export default function App() {
  const atual = useSecaoAtual()

  return (
    <>
      <header className="topo">
        <div className="envolve topo-interno">
          <a className="topo-marca" href="#abertura">
            <Glifo />
            Afinidade fármaco-alvo
          </a>
          <nav>
            {MENU.map((s) => (
              <a
                key={s.id}
                href={`#${s.id}`}
                aria-current={secoes[atual]?.id === s.id ? 'true' : undefined}
              >
                {CURTO[s.id] ?? s.nome}
              </a>
            ))}
          </nav>
        </div>
      </header>

      <main>
        <section className="hero" id="abertura">
          <div className="envolve">
            <motion.div
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.7, ease: 'easeOut' }}
            >
              <p className="etiqueta">
                Trabalho de conclusão de curso · {identificacao.curso} · {identificacao.ano}
              </p>
              <h1>
                Prever o quanto um fármaco <em>se liga</em> a uma proteína, a partir de texto.
              </h1>
              <p className="hero-sub">
                O fármaco entra como SMILES; a proteína, como cadeia de aminoácidos. Dois modelos
                de linguagem pré-treinados e <strong>congelados</strong> — ChemBERTa e ProtBERT —
                transformam esses textos em vetores, que alimentam uma rede densa idêntica à do
                DeepDTA. A pergunta: representações prontas, sem ajuste fino, bastam para a tarefa?
              </p>
              <p className="hero-sub hero-resposta">
                Na comparação em que <strong>só a representação muda</strong> — as mesmas partições
                e a mesma cabeça densa que o DeepDTA usa com similaridade Smith-Waterman e Pubchem
                Sim — os embeddings pré-treinados <strong>cortam o erro pela metade</strong> nos dois
                conjuntos. Contra o DeepDTA completo, que aprende a representação de ponta a ponta,
                ficam perto no Davis e atrás no KIBA.
              </p>
              <div className="hero-meta">
                <span className="pilula" style={{ color: cores.farmaco }}>
                  <i className="ponto" /> ChemBERTa · 768d
                </span>
                <span className="pilula" style={{ color: cores.proteina }}>
                  <i className="ponto" /> ProtBERT · 1024d
                </span>
                <span className="pilula" style={{ color: cores.fusao }}>
                  <i className="ponto" /> concatenação · 1.792d
                </span>
                <span className="pilula">Davis e KIBA · 5 rotações de validação cruzada</span>
              </div>

              <div className="creditos">
                <span>
                  <b>{identificacao.autora}</b>
                </span>
                <span>Orientação: {identificacao.orientadora}</span>
                <span>Coorientação: {identificacao.coorientador}</span>
              </div>
            </motion.div>

            <div className="metricas">
              {['davis', 'kiba'].map((k, i) => (
                <Metrica
                  key={`${k}-mse`}
                  atraso={i * 0.1}
                  rotulo={`MSE · ${conjuntos[k].nome}`}
                  valor={num(resultados[k].mse)}
                  rodape={`± ${num(resultados[k].mseDesvio)} · menor é melhor`}
                  acento={CORES_CONJUNTO[k]}
                />
              ))}
              {['davis', 'kiba'].map((k, i) => (
                <Metrica
                  key={`${k}-ci`}
                  atraso={0.2 + i * 0.1}
                  rotulo={`CI · ${conjuntos[k].nome}`}
                  valor={num(resultados[k].ci)}
                  rodape={`± ${num(resultados[k].ciDesvio)} · maior é melhor`}
                  acento={CORES_CONJUNTO[k]}
                />
              ))}
            </div>
          </div>
        </section>

        <Secao
          id="problema"
          etiqueta="Introdução · por que isso importa"
          titulo="Um gargalo caro, e uma pergunta que não se responde de véspera"
          texto="A afinidade entre um fármaco e seu alvo é um dos fatores que determinam a eficácia de um medicamento. Estimá-la por computador não substitui o laboratório — reduz quantos candidatos chegam até ele. O que não é óbvio é se modelos de linguagem que nunca viram um valor de afinidade servem para isso."
        >
          <Problema />
        </Secao>

        <Secao
          id="objetivos"
          etiqueta="O que o trabalho se propôs a fazer"
          titulo="Objetivos"
          texto="Os sete objetivos específicos, e onde cada um deles aparece demonstrado nesta página."
        >
          <Objetivos />
        </Secao>

        <Secao
          id="fundamentos"
          etiqueta="Referencial teórico"
          titulo="O vocabulário mínimo, e o que cada termo decide aqui"
          texto="Oito conceitos bastam para acompanhar a abordagem. Cada um aparece com o que é e com a escolha de método que ele determina neste trabalho — e, ao final, as abordagens cujos resultados servem de referência."
        >
          <Fundamentos />
        </Secao>

        <Secao
          id="arquitetura"
          etiqueta="Como funciona"
          titulo="Do texto ao número, em seis etapas"
          texto="Percorra o caminho de um par (fármaco, proteína) até a afinidade prevista. Tudo o que está em azul vem do fármaco; em laranja, da proteína; em violeta, o que já é a combinação dos dois. Só a rede densa é treinada."
        >
          <Pipeline />

          <div className="grade-2" style={{ marginTop: 20 }}>
            {[codificadores.farmaco, codificadores.proteina].map((m, i) => (
              <div
                className="cartao"
                key={m.nome}
                style={{ borderLeft: `2px solid ${i === 0 ? cores.farmaco : cores.proteina}` }}
              >
                <h3 style={{ fontSize: '1rem', marginBottom: 10 }}>{m.nome}</h3>
                <p className="mono nota" style={{ marginBottom: 12 }}>
                  {m.checkpoint}
                </p>
                <Linhas
                  itens={[
                    ['Lê', m.entrada],
                    ['Arquitetura', m.arquitetura],
                    ['Camadas / cabeças', `${m.camadas} / ${m.cabecas}`],
                    ['Dimensão do vetor', `${m.dim}`],
                    ['Parâmetros', m.parametros],
                    ['Vocabulário', `${m.vocabulario} itens`],
                    ['Truncamento', m.limite],
                  ]}
                />
              </div>
            ))}
            <div className="cartao" style={{ borderLeft: `2px solid ${cores.fusao}` }}>
              <h3 style={{ fontSize: '1rem', marginBottom: 10 }}>Cabeça de regressão</h3>
              <p className="mono nota" style={{ marginBottom: 12 }}>
                reprodução da cabeça do DeepDTA
              </p>
              <Linhas
                itens={[
                  ['Entrada', `${cabeca.entrada.toLocaleString('pt-BR')} dimensões`],
                  ['Camadas', cabeca.camadas.join(' → ')],
                  ['Dropout', String(cabeca.dropout).replace('.', ',')],
                  ['Otimizador', `Adam · lr ${String(cabeca.lr).replace('.', ',')}`],
                  ['Lote', String(cabeca.lote)],
                  ['Épocas (máx.)', String(cabeca.epocasMax)],
                  ['Parada antecipada', `paciência ${cabeca.paciencia}`],
                ]}
              />
            </div>
          </div>
        </Secao>

        <Secao
          id="metodologia"
          etiqueta="Métodos e procedimentos"
          titulo="O protocolo é o da referência — e o que diverge está declarado"
          texto="A comparabilidade com os valores publicados depende de usar as mesmas partições, as mesmas métricas e os mesmos hiperparâmetros. Três acréscimos foram feitos, e são estes. As decisões de agregação, por sua vez, foram testadas antes de serem adotadas."
        >
          <Metodologia />
        </Secao>

        <Secao
          id="resultados"
          etiqueta="Resultados"
          titulo="Metade do erro do baseline de representação fixa"
          texto="Cinco rotações de validação cruzada sobre as partições oficiais do DeepDTA, com as mesmas métricas dos trabalhos de referência. O primeiro quadro é a comparação controlada — a única em que apenas a representação muda. O segundo situa o resultado entre todos os métodos publicados para estes conjuntos."
        >
          <div className="comparacao">
            <ComparacaoControlada />
          </div>

          <GraficoLiteratura />
          <div style={{ marginTop: 16 }}>
            <Sobreajuste />
          </div>
        </Secao>

        <Secao
          id="predicoes"
          etiqueta="Predições"
          titulo="Cada ponto é um par que o modelo nunca viu"
          texto="Previsto contra observado, no conjunto de teste. Quanto mais colado na diagonal, melhor a predição. Passe o ponteiro para ver os valores de um par."
        >
          <ScatterPredicoes />
        </Secao>

        <Secao
          id="espaco"
          etiqueta="Exploração"
          titulo="O espaço que os codificadores produzem"
          texto="Antes de treinar qualquer coisa, vale olhar para os vetores. Cada ponto é uma molécula ou uma proteína, projetada em duas dimensões a partir do embedding original, e colorida por uma propriedade conhecida — uma forma de verificar se a estrutura do espaço é interpretável."
        >
          <MapaEmbeddings />
        </Secao>

        <Secao
          id="achados"
          etiqueta="Discussão"
          titulo="Seis resultados que o trabalho sustenta com números"
          texto="Cada número abaixo saiu de uma medição registrada no diário do projeto, não de estimativa."
        >
          <div className="achados">
            {achados.map((a, i) => (
              <motion.article
                key={a.titulo}
                className="achado"
                style={{ '--acento': cores[a.cor] }}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, margin: '-60px' }}
                transition={{ duration: 0.5, delay: (i % 3) * 0.08 }}
              >
                <div className="achado-numero">{a.numero}</div>
                <div className="achado-unidade">{a.unidade}</div>
                <h3>{a.titulo}</h3>
                <p>{a.texto}</p>
              </motion.article>
            ))}
          </div>
        </Secao>

        <Secao
          id="conclusao"
          etiqueta="Considerações finais"
          titulo="A resposta tem duas partes, e os vereditos são diferentes"
          texto="A questão de pesquisa enunciada no início perguntava duas coisas ao mesmo tempo: se a informação está nas representações congeladas e se o desempenho é comparável ao das abordagens que aprendem a representação na própria tarefa. Separadas, elas se respondem melhor."
        >
          <Conclusao />
        </Secao>

        <Secao
          id="limites"
          etiqueta="Honestidade"
          titulo="O que este trabalho não mostra"
          texto="Limitações declaradas e os desdobramentos que elas abrem."
        >
          <div className="grade-2">
            <div className="cartao">
              <h3 style={{ fontSize: '1rem', marginBottom: 14 }}>Limitações</h3>
              <ul className="lista">
                {limitacoes.map((l) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
            </div>
            <div className="cartao">
              <h3 style={{ fontSize: '1rem', marginBottom: 14 }}>Trabalhos futuros</h3>
              <ul className="lista" style={{ gap: 14 }}>
                {futuros.map((f) => (
                  <li key={f.titulo} style={{ flexDirection: 'column', gap: 2 }}>
                    <strong style={{ color: 'var(--tinta)' }}>{f.titulo}</strong>
                    <span>{f.texto}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </Secao>
      </main>

      <footer className="rodape">
        <div className="envolve">
          <p className="rodape-titulo">
            <strong>{identificacao.titulo}:</strong> {identificacao.subtitulo}
          </p>
          <p>
            {identificacao.autora} · Orientação: {identificacao.orientadora} · Coorientação:{' '}
            {identificacao.coorientador} · {identificacao.instituicao} · {identificacao.ano}
          </p>
          <p style={{ marginTop: 14 }}>
            Conjuntos Davis e KIBA nas partições distribuídas por Öztürk et al. (2018). Modelos:
            ChemBERTa (<span className="mono">seyonec/ChemBERTa-zinc-base-v1</span>) e ProtBERT (
            <span className="mono">Rostlab/prot_bert</span>), usados sem ajuste fino.
          </p>
          <p style={{ marginTop: 10 }}>
            Todos os números desta página vêm das execuções registradas no diário do projeto
            (<span className="mono">NOTAS.md</span>) e dos arquivos em{' '}
            <span className="mono">resultados/</span>.
          </p>
        </div>
      </footer>

      <Apresentacao atual={atual} />
    </>
  )
}

function Secao({ id, etiqueta, titulo, texto, children }) {
  return (
    <section className="secao" id={id}>
      <div className="envolve">
        <motion.div
          className="secao-cabeca"
          initial={{ opacity: 0, y: 14 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: '-80px' }}
          transition={{ duration: 0.5 }}
        >
          <p className="etiqueta">{etiqueta}</p>
          <h2>{titulo}</h2>
          <p>{texto}</p>
        </motion.div>
        {children}
      </div>
    </section>
  )
}

function Metrica({ rotulo, valor, rodape, acento, atraso }) {
  return (
    <motion.div
      className="metrica"
      style={{ '--acento': acento }}
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.25 + atraso }}
    >
      <div className="metrica-rotulo">{rotulo}</div>
      <div className="metrica-valor">{valor}</div>
      <div className="metrica-rodape">{rodape}</div>
    </motion.div>
  )
}

function Linhas({ itens }) {
  return (
    <table className="tabela-alt" style={{ marginTop: 0 }}>
      <tbody>
        {itens.map(([k, v]) => (
          <tr key={k}>
            <td style={{ color: 'var(--tinta-3)' }}>{k}</td>
            <td>{v}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Glifo() {
  return (
    <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true">
      <circle cx="6" cy="6" r="3.2" fill={cores.farmaco} />
      <circle cx="16" cy="6" r="3.2" fill={cores.proteina} />
      <circle cx="11" cy="16" r="3.2" fill={cores.fusao} />
      <path
        d="M6 6 L11 16 L16 6"
        fill="none"
        stroke={cores.tinta3}
        strokeWidth="1.2"
        opacity="0.7"
      />
    </svg>
  )
}
