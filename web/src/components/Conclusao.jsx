/**
 * Resposta à questão de pesquisa (§5.2) e contribuições (§5.3).
 *
 * A questão foi enunciada na seção "Problema" em duas partes; aqui cada uma
 * recebe o seu veredito, e eles são diferentes. É o fecho da apresentação.
 */
import { motion } from 'framer-motion'
import { conclusao, contribuicoes, problema } from '../conteudo'
import { cores } from '../paleta'

export default function Conclusao() {
  return (
    <div>
      <motion.p
        className="questao-eco"
        initial={{ opacity: 0 }}
        whileInView={{ opacity: 1 }}
        viewport={{ once: true }}
        transition={{ duration: 0.5 }}
      >
        <span className="questao-eco-rotulo">A pergunta era</span>
        {problema.questao.texto}
      </motion.p>

      <div className="vereditos">
        {conclusao.partes.map((p, i) => (
          <motion.article
            key={p.pergunta}
            className="veredito"
            style={{ '--acento': cores[p.tom] }}
            initial={{ opacity: 0, y: 18 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: '-60px' }}
            transition={{ duration: 0.5, delay: i * 0.12 }}
          >
            <div className="veredito-indice">{i + 1}</div>
            <h3>{p.pergunta}</h3>
            <div className="veredito-selo">{p.veredito}</div>
            <p>{p.argumento}</p>
          </motion.article>
        ))}
      </div>

      <div className="grade-2" style={{ marginTop: 18 }}>
        <motion.div
          className="cartao sintese"
          initial={{ opacity: 0, y: 14 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: '-50px' }}
          transition={{ duration: 0.5 }}
        >
          <h3>{conclusao.sintese.titulo}</h3>
          <p>{conclusao.sintese.texto}</p>
          <p className="sintese-fecho">{conclusao.sintese.fecho}</p>
        </motion.div>

        <motion.div
          className="cartao gargalo"
          initial={{ opacity: 0, y: 14 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: '-50px' }}
          transition={{ duration: 0.5, delay: 0.08 }}
        >
          <h3>{conclusao.gargalo.titulo}</h3>
          <p>{conclusao.gargalo.texto}</p>
          <p className="nota" style={{ marginTop: 12 }}>
            É também o que define o primeiro trabalho futuro. <a href="#limites">ver adiante →</a>
          </p>
        </motion.div>
      </div>

      <h3 className="objetivos-titulo">Contribuições</h3>
      <ol className="contribuicoes">
        {contribuicoes.map((c, i) => (
          <motion.li
            key={c.titulo}
            initial={{ opacity: 0, x: -10 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true, margin: '-40px' }}
            transition={{ duration: 0.45, delay: i * 0.06 }}
          >
            <span className="contribuicao-num">{String(i + 1).padStart(2, '0')}</span>
            <div>
              <strong>{c.titulo}</strong>
              <p>{c.texto}</p>
            </div>
          </motion.li>
        ))}
      </ol>
    </div>
  )
}
