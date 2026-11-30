/**
 * Métodos e procedimentos (§3): caracterização da pesquisa, protocolo
 * experimental separando o que é herdado do trabalho de referência do que foi
 * acrescentado, as decisões de método que foram testadas em vez de assumidas,
 * e as ressalvas de leitura das métricas.
 *
 * A separação herdado × acrescentado é o que sustenta a comparabilidade: tudo
 * o que diverge da referência está declarado, e nada mais diverge.
 */
import { useState } from 'react'
import { motion } from 'framer-motion'
import { caracterizacao, decisoes, protocolo, ressalvasMetricas } from '../conteudo'
import { cores } from '../paleta'

export default function Metodologia() {
  return (
    <div>
      <div className="caracterizacao">
        {caracterizacao.map((c, i) => (
          <motion.div
            key={c.termo}
            className="caracterizacao-item"
            initial={{ opacity: 0, y: 12 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: '-50px' }}
            transition={{ duration: 0.45, delay: i * 0.07 }}
          >
            <span className="caracterizacao-termo">{c.termo}</span>
            <p>{c.texto}</p>
          </motion.div>
        ))}
      </div>

      <div className="grade-2 protocolo">
        <Coluna
          titulo="Herdado do trabalho de referência"
          nota="Mantido intacto para que a comparação não misture ganho de ajuste com efeito da representação."
          cor={cores.tinta3}
          itens={protocolo.herdado}
        />
        <Coluna
          titulo="Acrescentado, e declarado"
          nota="Três divergências em relação ao protocolo original. Nenhuma outra."
          cor={cores.saida}
          itens={protocolo.acrescentado}
        />
      </div>

      <div className="cartao isolamento">
        <p className="etiqueta" style={{ marginBottom: 8 }}>
          Isolamento do conjunto de teste
        </p>
        <p>{protocolo.isolamento}</p>
      </div>

      <h3 className="objetivos-titulo">Decisões que foram testadas, não assumidas</h3>
      <div className="decisoes">
        {decisoes.map((d, i) => (
          <Decisao key={d.pergunta} d={d} inicial={i === 0} />
        ))}
      </div>

      <h3 className="objetivos-titulo">O que as métricas não dizem</h3>
      <div className="grade-2">
        {ressalvasMetricas.map((r) => (
          <motion.div
            key={r.metrica}
            className="cartao ressalva"
            initial={{ opacity: 0, y: 12 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: '-50px' }}
            transition={{ duration: 0.45 }}
          >
            <h4>{r.metrica}</h4>
            <p className="ressalva-corpo">{r.ressalva}</p>
            <p className="ressalva-contra">
              <span>Mas</span> {r.contraponto}
            </p>
          </motion.div>
        ))}
      </div>
    </div>
  )
}

function Coluna({ titulo, nota, cor, itens }) {
  return (
    <div className="cartao" style={{ borderLeft: `2px solid ${cor}` }}>
      <h3 style={{ fontSize: '1rem', marginBottom: 4 }}>{titulo}</h3>
      <p className="nota" style={{ marginBottom: 14 }}>
        {nota}
      </p>
      <ul className="protocolo-lista">
        {itens.map((it) => (
          <li key={it.item}>
            <div className="protocolo-cabeca">
              <strong>{it.item}</strong>
              <span className="mono" style={{ color: cor }}>
                {it.valor}
              </span>
            </div>
            <p>{it.detalhe}</p>
          </li>
        ))}
      </ul>
    </div>
  )
}

/** Pergunta de método; a resposta abre ao clicar. A primeira já vem aberta. */
function Decisao({ d, inicial }) {
  const [aberta, setAberta] = useState(inicial)
  return (
    <motion.div
      className="decisao"
      initial={{ opacity: 0, y: 12 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: '-50px' }}
      transition={{ duration: 0.45 }}
    >
      <button
        type="button"
        className="decisao-pergunta"
        aria-expanded={aberta}
        onClick={() => setAberta((v) => !v)}
      >
        <span className="decisao-sinal" aria-hidden="true">
          {aberta ? '−' : '+'}
        </span>
        {d.pergunta}
      </button>

      {aberta ? (
        <div className="decisao-corpo">
          <p>{d.resposta}</p>
          {d.tabela ? (
            <table className="tabela-alt" style={{ marginTop: 14 }}>
              <thead>
                <tr>
                  {d.tabela.colunas.map((c, i) => (
                    <th key={c} style={i === 1 ? { color: cores.saida } : undefined}>
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {d.tabela.linhas.map((l) => (
                  <tr key={l[0]}>
                    {l.map((v, i) => (
                      <td key={i} style={i === 0 ? { color: 'var(--tinta-3)' } : undefined}>
                        {v}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
          {d.tabela?.nota ? (
            <p className="nota" style={{ marginTop: 8 }}>
              {d.tabela.nota}
            </p>
          ) : null}
        </div>
      ) : null}
    </motion.div>
  )
}
