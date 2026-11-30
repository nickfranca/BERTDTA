import { motion } from 'framer-motion'
import { fichaConjuntos, objetivoGeral, objetivos } from '../conteudo'
import { cores, corConjunto } from '../paleta'

export default function Objetivos() {
  return (
    <div>
      <motion.div
        className="cartao objetivo-geral"
        initial={{ opacity: 0, y: 14 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: '-60px' }}
        transition={{ duration: 0.5 }}
      >
        <p className="etiqueta" style={{ marginBottom: 8 }}>
          Objetivo geral
        </p>
        <p className="objetivo-geral-texto">{objetivoGeral}</p>
      </motion.div>

      <h3 className="objetivos-titulo">Objetivos específicos</h3>
      <ol className="objetivos">
        {objetivos.map((o, i) => (
          <motion.li
            key={o.texto}
            initial={{ opacity: 0, x: -10 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true, margin: '-40px' }}
            transition={{ duration: 0.45, delay: i * 0.06 }}
          >
            <Marca indice={i} />
            <div className="objetivo-corpo">
              <p className="objetivo-texto">{o.texto}</p>
              <p className="objetivo-meta">
                <span className="objetivo-evidencia">{o.evidencia}</span>
                <a href={`#${o.secao}`}>ver {o.rotuloSecao} →</a>
              </p>
            </div>
          </motion.li>
        ))}
      </ol>

      <div className="cartao" style={{ marginTop: 28 }}>
        <h3 style={{ fontSize: '1rem', marginBottom: 4 }}>Os dois conjuntos de dados</h3>
        <p className="nota" style={{ marginBottom: 12 }}>
          Nas versões distribuídas pelos autores do DeepDTA, as mesmas usadas pelos trabalhos de
          referência — o que torna a comparação possível.
        </p>
        <table className="tabela-alt">
          <thead>
            <tr>
              <th>&nbsp;</th>
              <th style={{ color: corConjunto.davis }}>Davis</th>
              <th style={{ color: corConjunto.kiba }}>KIBA</th>
            </tr>
          </thead>
          <tbody>
            {fichaConjuntos.map((f) => (
              <tr key={f.rotulo}>
                <td style={{ color: 'var(--tinta-3)' }}>{f.rotulo}</td>
                <td>{f.davis}</td>
                <td>{f.kiba}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

/** Número do objetivo dentro de um anel que se desenha ao entrar na tela. */
function Marca({ indice }) {
  return (
    <svg className="objetivo-marca" viewBox="0 0 34 34" aria-hidden="true">
      <circle cx="17" cy="17" r="15" fill="none" stroke={cores.grade} strokeWidth="1.5" />
      <motion.circle
        cx="17"
        cy="17"
        r="15"
        fill="none"
        stroke={cores.farmaco}
        strokeWidth="1.5"
        strokeLinecap="round"
        transform="rotate(-90 17 17)"
        initial={{ pathLength: 0 }}
        whileInView={{ pathLength: 1 }}
        viewport={{ once: true, margin: '-40px' }}
        transition={{ duration: 0.8, delay: 0.2 + indice * 0.06, ease: 'easeOut' }}
      />
      <text x="17" y="22" textAnchor="middle" className="objetivo-numero">
        {indice + 1}
      </text>
    </svg>
  )
}
