/**
 * Referencial teórico (§2) reduzido ao que é preciso para acompanhar a
 * abordagem: cada cartão diz o que o conceito é e o que ele decide neste
 * trabalho. Abaixo, as abordagens de referência, separadas pelo eixo que
 * importa — de onde vem a representação.
 */
import { motion } from 'framer-motion'
import { fundamentos, trabalhosRelacionados } from '../conteudo'
import { cores } from '../paleta'

const CLASSES = {
  fixa: { rotulo: 'representação fixa', cor: cores.saida },
  ponta: { rotulo: 'aprendida na tarefa', cor: cores.fusao },
  outro: { rotulo: 'similaridade / atributos', cor: cores.tinta3 },
}

export default function Fundamentos() {
  return (
    <div>
      <div className="conceitos">
        {fundamentos.map((f, i) => (
          <motion.article
            key={f.termo}
            className="conceito"
            style={{ '--acento': cores[f.cor] }}
            initial={{ opacity: 0, y: 16 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: '-50px' }}
            transition={{ duration: 0.45, delay: (i % 4) * 0.06 }}
          >
            <h3>{f.termo}</h3>
            <p className="conceito-def">{f.oQueE}</p>
            <p className="conceito-aqui">
              <span>Neste trabalho</span> {f.aqui}
            </p>
            <p className="conceito-exemplo mono">{f.exemplo}</p>
          </motion.article>
        ))}
      </div>

      <h3 className="objetivos-titulo">Abordagens de referência</h3>
      <p className="nota" style={{ maxWidth: '72ch', marginBottom: 16 }}>
        Nenhuma foi reimplementada. A finalidade é descrever como cada uma representa fármacos e
        proteínas — o eixo em que este trabalho se distingue — para que a comparação dos resultados
        seja lida com as ressalvas adequadas.
      </p>

      <div className="relacionados">
        {trabalhosRelacionados.map((t, i) => {
          const c = CLASSES[t.classe]
          return (
            <motion.article
              key={t.nome}
              className={`relacionado${t.principal ? ' relacionado-principal' : ''}`}
              style={{ '--acento': c.cor }}
              initial={{ opacity: 0, y: 14 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, margin: '-50px' }}
              transition={{ duration: 0.45, delay: (i % 2) * 0.07 }}
            >
              <header>
                <h4>
                  {t.nome}
                  {t.principal ? <span className="selo">referência central</span> : null}
                </h4>
                <span className="relacionado-autores">{t.autores}</span>
              </header>
              <table className="tabela-alt">
                <tbody>
                  <tr>
                    <td style={{ color: 'var(--tinta-3)' }}>Representação</td>
                    <td>{t.representacao}</td>
                  </tr>
                  <tr>
                    <td style={{ color: 'var(--tinta-3)' }}>Predição</td>
                    <td>{t.predicao}</td>
                  </tr>
                </tbody>
              </table>
              <p className="relacionado-nota">{t.contribuicao}</p>
              <span className="relacionado-classe">{c.rotulo}</span>
            </motion.article>
          )
        })}
      </div>
    </div>
  )
}
