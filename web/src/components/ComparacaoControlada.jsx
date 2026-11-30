/**
 * A comparação controlada do trabalho.
 *
 * O artigo do DeepDTA avalia uma variante em que representações
 * pré-calculadas e fixas (similaridade Smith-Waterman para proteínas e
 * Pubchem Sim para fármacos) alimentam a mesma cabeça densa — Tabelas 3 e 4,
 * linha "DeepDTA / Smith-Waterman / Pubchem Sim". É o baseline exato desta
 * abordagem: mesma cabeça, mesmas partições, mesmas métricas, e a única
 * variável que muda é a origem da representação.
 *
 * O painel mostra, por conjunto, o MSE das duas representações em barras
 * comparáveis e a variação do CI. Números em src/conteudo.js.
 */
import { motion } from 'framer-motion'
import { comparacaoControlada as cc, conjuntos } from '../conteudo'
import { cores, corConjunto } from '../paleta'
import { num } from './Dica'

const [REF, NOSSO] = cc.linhas
const W = 440
/* a barra mais longa ocupa 1/1,3 da largura, deixando espaço para o rótulo
   do valor à direita dela sem estourar o viewBox */
const FOLGA = 1.3
const ALT_BARRA = 20
const BLOCO = 62 // altura de um par (rótulo + barra)

/* Valores publicados são escritos na precisão da fonte: 0,608 fica "0,608",
   e não "0,6080", que sugeriria um dígito que o artigo não informa. */
const fmt = (v) => String(v).replace('.', ',')

export default function ComparacaoControlada() {
  return (
    <div>
      <div className="comparacao-cabeca">
        <h3>{cc.titulo}</h3>
        <p>{cc.subtitulo}</p>
      </div>

      <div className="graficos">
        {Object.keys(conjuntos).map((k) => (
          <Painel key={k} conj={k} />
        ))}
      </div>

      <p className="nota comparacao-ressalva">
        <strong>Ressalva.</strong> {cc.ressalva}
      </p>
    </div>
  )
}

function Painel({ conj }) {
  const acento = corConjunto[conj]
  const dominio = REF[conj].mse * FOLGA
  const larg = (v) => Math.max(2, (v / dominio) * W)
  const quedaMse = cc.ganho[conj].mseQueda
  const altaCi = cc.ganho[conj].ciAlta
  const H = BLOCO * 2

  return (
    <div className="grafico">
      <h3>
        {conjuntos[conj].nome}
        <span className="comparacao-metrica"> · erro quadrático médio</span>
      </h3>
      <p className="grafico-sub">menor é melhor · as duas barras na mesma escala</p>

      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={legenda(conj)}>
        {[REF, NOSSO].map((linha, i) => {
          const d = linha[conj]
          const y = i * BLOCO
          const cor = linha.nosso ? acento : cores.tinta3
          return (
            <g key={linha.rotulo}>
              <text x={0} y={y + 12} className="svg-rotulo" fill={linha.nosso ? cores.tinta : cores.tinta2}>
                {linha.rotulo}
              </text>
              <text x={0} y={y + 27} className="svg-nota">
                {linha.detalhe}
              </text>
              <motion.rect
                x={0}
                y={y + 36}
                height={ALT_BARRA}
                rx={4}
                fill={cor}
                initial={{ width: 0 }}
                whileInView={{ width: larg(d.mse) }}
                viewport={{ once: true }}
                transition={{ duration: 0.85, delay: i * 0.12, ease: 'easeOut' }}
              />
              <text
                x={larg(d.mse) + 10}
                y={y + 51}
                className="svg-valor"
                fill={linha.nosso ? cores.tinta : cores.tinta2}
              >
                {fmt(d.mse)}
              </text>
            </g>
          )
        })}
      </svg>

      <div className="comparacao-ganhos">
        <div className="comparacao-ganho" style={{ '--acento': acento }}>
          <span className="comparacao-ganho-valor">−{Math.round(quedaMse * 100)}%</span>
          <span className="comparacao-ganho-rotulo">de MSE</span>
        </div>
        <div className="comparacao-ganho" style={{ '--acento': acento }}>
          <span className="comparacao-ganho-valor">+{num(altaCi, 3)}</span>
          <span className="comparacao-ganho-rotulo">
            de CI · {fmt(REF[conj].ci)} → {fmt(NOSSO[conj].ci)}
          </span>
        </div>
      </div>

      <details className="tabela">
        <summary>Ver como tabela</summary>
        <table className="tabela-alt">
          <thead>
            <tr>
              <th>Representação (fixa, na mesma cabeça densa)</th>
              <th>MSE</th>
              <th>CI</th>
            </tr>
          </thead>
          <tbody>
            {[REF, NOSSO].map((linha) => (
              <tr key={linha.rotulo} className={linha.nosso ? 'destaque' : undefined}>
                <td>{linha.rotulo}</td>
                <td>{fmt(linha[conj].mse)}</td>
                <td>{fmt(linha[conj].ci)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="nota" style={{ marginTop: 8 }}>
          Conjunto {conjuntos[conj].nome}. Linha de referência: Öztürk et al. (2018), Tabelas 3 e 4.
        </p>
      </details>
    </div>
  )
}

function legenda(conj) {
  const n = conjuntos[conj].nome
  return (
    `${n}: erro quadrático médio de ${fmt(REF[conj].mse)} com as representações de similaridade ` +
    `Smith-Waterman e Pubchem Sim, contra ${fmt(NOSSO[conj].mse)} com os embeddings do ChemBERTa ` +
    `e do ProtBERT, na mesma cabeça densa.`
  )
}
