/**
 * Introdução do artigo (§1) como seção da apresentação: o custo que motiva a
 * tarefa, o que o método computacional de fato faz, a lacuna específica que o
 * trabalho investiga e a questão de pesquisa, enunciada em duas partes.
 *
 * As duas partes da questão voltam na seção de conclusão, cada uma com o seu
 * veredito — é o fio que amarra a apresentação do começo ao fim.
 */
import { motion } from 'framer-motion'
import { problema } from '../conteudo'
import { cores } from '../paleta'

export default function Problema() {
  return (
    <div>
      <div className="contexto">
        {problema.contexto.map((c, i) => (
          <motion.article
            key={c.numero}
            className="contexto-item"
            style={{ '--acento': cores[c.cor] }}
            initial={{ opacity: 0, y: 18 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: '-60px' }}
            transition={{ duration: 0.5, delay: i * 0.1 }}
          >
            <div className="contexto-numero">{c.numero}</div>
            <div className="contexto-unidade">{c.unidade}</div>
            <p>{c.texto}</p>
            <p className="contexto-fonte">{c.fonte}</p>
          </motion.article>
        ))}
      </div>

      <motion.div
        className="cartao lacuna"
        initial={{ opacity: 0, y: 18 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: '-60px' }}
        transition={{ duration: 0.5 }}
      >
        <p className="etiqueta" style={{ marginBottom: 10 }}>
          {problema.lacuna.titulo}
        </p>
        {problema.lacuna.paragrafos.map((p) => (
          <p key={p.slice(0, 24)} className="lacuna-texto">
            {p}
          </p>
        ))}

        <DiagramaLacuna />
      </motion.div>

      <motion.div
        className="questao"
        initial={{ opacity: 0, y: 18 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: '-60px' }}
        transition={{ duration: 0.5, delay: 0.08 }}
      >
        <p className="etiqueta questao-etiqueta">{problema.questao.rotulo}</p>
        <p className="questao-texto">{problema.questao.texto}</p>
        <div className="questao-partes">
          {problema.questao.desdobramento.map((d, i) => (
            <span key={d} className="questao-parte">
              <i>{i + 1}</i>
              {d}
            </span>
          ))}
        </div>
        <p className="nota questao-nota">
          {problema.questao.nota} <a href="#conclusao">ir para a resposta →</a>
        </p>
      </motion.div>

      <div className="cartao" style={{ marginTop: 20 }}>
        <h3 style={{ fontSize: '1rem', marginBottom: 4 }}>Delimitação: o que está fora do escopo</h3>
        <p className="nota" style={{ marginBottom: 12 }}>
          Declarado na introdução, para que a leitura dos resultados não lhes atribua mais do que
          foi medido.
        </p>
        <ul className="lista">
          {problema.foraDoEscopo.map((f) => (
            <li key={f}>{f}</li>
          ))}
        </ul>
      </div>
    </div>
  )
}

/**
 * Por que a lacuna existe: os dois pré-treinos acontecem separados e sem
 * rótulo; a afinidade só entra depois, do lado direito. A seta pontilhada
 * marca justamente o que nunca foi informado aos codificadores.
 */
/* Medidas do diagrama, em unidades do viewBox. Os textos são monoespaçados
   em 10,5px (≈6,3 por caractere), por isso as caixas têm largura folgada o
   bastante para o rótulo mais longo de cada uma. */
const D = {
  largura: 600,
  altura: 186,
  caixa: { w: 200, h: 46 },       // codificadores
  vetores: { x: 256, w: 124 },
  afinidade: { x: 436, w: 160 },
  yCentro: 110,                    // eixo das caixas da direita
  yTopo: [58, 116],                // topo de cada caixa de codificador
  yRetorno: 28,                    // altura da linha tracejada de retorno
}

function DiagramaLacuna() {
  const meio = (topo) => topo + D.caixa.h / 2
  const yCaixaDireita = D.yCentro - D.caixa.h / 2

  return (
    <svg
      className="lacuna-svg"
      viewBox={`0 0 ${D.largura} ${D.altura}`}
      role="img"
      aria-label={LEGENDA}
    >
      {/* caminho que a informação de afinidade nunca faz: sai da caixa da
          direita, corre acima de tudo e aponta de volta para os codificadores */}
      <path
        d={`M 500 ${yCaixaDireita} L 500 ${D.yRetorno} L 110 ${D.yRetorno} L 110 ${D.yTopo[0] - 14}`}
        stroke={cores.tinta3}
        strokeWidth="1.1"
        strokeDasharray="4 5"
        fill="none"
        opacity="0.75"
      />
      <path
        d={`M 104 ${D.yTopo[0] - 15} L 116 ${D.yTopo[0] - 15} L 110 ${D.yTopo[0] - 6} Z`}
        fill={cores.tinta3}
        opacity="0.75"
      />
      <text x="305" y={D.yRetorno - 10} textAnchor="middle" className="svg-nota">
        nenhum valor de afinidade percorre este caminho
      </text>

      {/* codificadores, um sobre o outro à esquerda */}
      {CODIFICADORES.map((m, i) => (
        <g key={m.modelo}>
          <rect
            x="1"
            y={D.yTopo[i]}
            width={D.caixa.w}
            height={D.caixa.h}
            rx="8"
            fill="none"
            stroke={m.cor}
            strokeWidth="1.2"
          />
          <text x="16" y={D.yTopo[i] + 21} className="svg-rotulo" fill={m.cor}>
            {m.modelo}
          </text>
          <text x="16" y={D.yTopo[i] + 37} className="svg-nota">
            {m.corpus}
          </text>
          {/* converge para o centro da caixa de vetores */}
          <path
            d={`M ${D.caixa.w + 1} ${meio(D.yTopo[i])} L ${D.vetores.x - 4} ${D.yCentro}`}
            stroke={m.cor}
            strokeWidth="1.2"
            fill="none"
            opacity="0.55"
          />
        </g>
      ))}

      <text x="2" y={D.altura - 8} className="svg-nota">
        pré-treino autossupervisionado, sem rótulo
      </text>

      <rect
        x={D.vetores.x}
        y={yCaixaDireita}
        width={D.vetores.w}
        height={D.caixa.h}
        rx="8"
        fill="none"
        stroke={cores.fusao}
        strokeWidth="1.2"
      />
      <text x={D.vetores.x + 15} y={D.yCentro - 4} className="svg-rotulo" fill={cores.fusao}>
        vetores
      </text>
      <text x={D.vetores.x + 15} y={D.yCentro + 12} className="svg-nota">
        congelados
      </text>

      <path
        d={`M ${D.vetores.x + D.vetores.w} ${D.yCentro} L ${D.afinidade.x} ${D.yCentro}`}
        stroke={cores.fusao}
        strokeWidth="1.2"
        opacity="0.55"
      />

      <rect
        x={D.afinidade.x}
        y={yCaixaDireita}
        width={D.afinidade.w}
        height={D.caixa.h}
        rx="8"
        fill="none"
        stroke={cores.saida}
        strokeWidth="1.2"
      />
      <text x={D.afinidade.x + 15} y={D.yCentro - 4} className="svg-rotulo" fill={cores.saida}>
        afinidade
      </text>
      <text x={D.afinidade.x + 15} y={D.yCentro + 12} className="svg-nota">
        entra só aqui
      </text>
    </svg>
  )
}

const CODIFICADORES = [
  { cor: cores.farmaco, modelo: 'ChemBERTa', corpus: '≈100 mil SMILES · ZINC' },
  { cor: cores.proteina, modelo: 'ProtBERT', corpus: 'UniRef100 · proteínas' },
]

const LEGENDA =
  'ChemBERTa e ProtBERT são pré-treinados separadamente e sem rótulo; produzem vetores congelados; ' +
  'o valor de afinidade só entra na etapa final. Nenhuma informação de afinidade chega aos codificadores.'
