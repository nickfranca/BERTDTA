import { useRef, useState } from 'react'
import { motion } from 'framer-motion'
import { conjuntos, literatura } from '../conteudo'
import { cores, corConjunto } from '../paleta'
import Dica, { num } from './Dica'

const REF = cores.tinta3 // baselines, em tinta neutra
/* o destaque usa a cor do conjunto (Davis azul, KIBA âmbar), a mesma
   correspondência das outras seções da página */
const NOSSO = corConjunto
/* a variante de representação fixa do próprio artigo é o baseline direto
   desta abordagem, e recebe cor própria para que a comparação salte à vista */
const FIXA = cores.saida

/* Cada linha diz em que classe de arquitetura o método está, porque só a
   classe 'fixa' é diretamente comparável com este trabalho. */
const CLASSE = {
  fixa: { rotulo: 'representação fixa', cor: FIXA },
  ponta: { rotulo: 'ponta a ponta', cor: REF },
  outro: { rotulo: 'outro algoritmo', cor: REF },
}

/* geometria comum aos dois painéis */
const L = 162 // coluna dos nomes (duas linhas: método e classe)
const R = 30
const TOPO = 14
const ALTURA_LINHA = 52
const W = 512

export default function GraficoLiteratura() {
  const [conj, setConj] = useState('davis')
  const dados = literatura[conj]
  const c = conjuntos[conj]

  return (
    <div>
      <div className="controles" style={{ marginTop: 0, marginBottom: 18 }}>
        <div className="alternador" role="group" aria-label="Conjunto de dados">
          {Object.keys(conjuntos).map((k) => (
            <button
              key={k}
              className="botao"
              aria-pressed={conj === k}
              onClick={() => setConj(k)}
            >
              {conjuntos[k].nome}
            </button>
          ))}
        </div>
        <span className="nota">
          {c.pares.toLocaleString('pt-BR')} pares · teste de {c.teste.toLocaleString('pt-BR')} ·
          {' '}
          {c.farmacos} fármacos e {c.proteinas} proteínas
        </span>
      </div>

      <div className="legenda" style={{ marginBottom: 14 }}>
        <span>
          <i className="chave" style={{ background: NOSSO[conj] }} /> este trabalho
        </span>
        <span>
          <i className="chave" style={{ background: FIXA }} /> representação fixa na mesma cabeça
          densa — o baseline direto
        </span>
        <span>
          <i className="chave" style={{ background: REF }} /> demais métodos publicados
        </span>
      </div>

      <div className="graficos">
        <Painel
          titulo="Erro quadrático médio (MSE)"
          sub="menor é melhor · eixo a partir de zero"
          dados={dados}
          valor={(d) => d.mse}
          dominio={[0, Math.max(...dados.map((d) => d.mse)) * 1.18]}
          forma="barra"
          conj={conj}
        />
        <Painel
          titulo="Índice de concordância (CI)"
          sub="maior é melhor · faixa ampliada, por isso pontos e não barras"
          dados={dados}
          valor={(d) => d.ci}
          dominio={[
            Math.min(...dados.map((d) => d.ci)) - 0.02,
            Math.max(...dados.map((d) => d.ci)) + 0.03,
          ]}
          forma="ponto"
          conj={conj}
        />
      </div>

      <p className="nota" style={{ marginTop: 14 }}>
        Valores dos métodos de referência conforme as Tabelas 3 e 4 de Öztürk et al. (2018), sobre
        as mesmas partições. Este trabalho: média de cinco rotações de validação cruzada.{' '}
        <strong style={{ color: cores.tinta2 }}>
          Só a classe “representação fixa” é diretamente comparável
        </strong>{' '}
        com esta abordagem: é a mesma cabeça densa recebendo vetores pré-calculados e congelados,
        com a origem da representação como única variável. As linhas “ponta a ponta” e “outro
        algoritmo” mudam a arquitetura junto, e por isso situam o resultado em vez de isolar o
        efeito da representação.
      </p>
    </div>
  )
}

function Painel({ titulo, sub, dados, valor, dominio, forma, conj }) {
  const [dica, setDica] = useState(null)
  const caixa = useRef(null)
  const H = TOPO + dados.length * ALTURA_LINHA + 44
  const escala = (v) => L + ((v - dominio[0]) / (dominio[1] - dominio[0])) * (W - L - R)
  const marcas = ticks(dominio, 4)

  /* a dica é posicionada em pixels; o SVG usa coordenadas do viewBox,
     então a posição vem do próprio ponteiro, relativa ao contêiner. */
  function posicionar(e) {
    const r = caixa.current.getBoundingClientRect()
    return { x: e.clientX - r.left, y: e.clientY - r.top - 6 }
  }

  return (
    <div className="grafico" ref={caixa}>
      <h3>{titulo}</h3>
      <p className="grafico-sub">{sub}</p>
      <Dica dica={dica} />
      <svg viewBox={`0 0 ${W} ${H}`} onMouseLeave={() => setDica(null)}>
        {/* grade recessiva */}
        {marcas.map((m) => (
          <g key={m}>
            <line
              x1={escala(m)}
              y1={TOPO}
              x2={escala(m)}
              y2={TOPO + dados.length * ALTURA_LINHA}
              stroke={cores.grade}
              strokeWidth="1"
              opacity="0.45"
            />
            <text
              x={escala(m)}
              y={TOPO + dados.length * ALTURA_LINHA + 18}
              textAnchor="middle"
              className="svg-nota"
            >
              {num(m, forma === 'ponto' ? 2 : 2)}
            </text>
          </g>
        ))}

        {dados.map((d, i) => {
          const y = TOPO + i * ALTURA_LINHA + ALTURA_LINHA / 2
          const classe = CLASSE[d.classe]
          const cor = d.nosso ? NOSSO[conj] : classe.cor
          const v = valor(d)
          return (
            <g
              key={d.modelo}
              onMouseMove={(e) =>
                setDica({
                  ...posicionar(e),
                  linhas: [
                    { valor: d.modelo, cor },
                    { rotulo: 'classe', valor: classe.rotulo },
                    { rotulo: 'MSE', valor: num(d.mse) },
                    { rotulo: 'CI', valor: num(d.ci) },
                  ],
                })
              }
            >
              {/* área de captura, maior que a marca */}
              <rect
                x={0}
                y={y - ALTURA_LINHA / 2}
                width={W}
                height={ALTURA_LINHA}
                fill="transparent"
              />
              <text
                x={L - 12}
                y={y - 2}
                textAnchor="end"
                className="svg-rotulo"
                fill={d.nosso ? cores.tinta : cores.tinta2}
                style={d.nosso ? { fontWeight: 700 } : undefined}
              >
                {d.modelo}
              </text>
              <text
                x={L - 12}
                y={y + 12}
                textAnchor="end"
                className="svg-nota"
                fill={d.classe === 'fixa' ? FIXA : cores.tinta3}
              >
                {classe.rotulo}
              </text>

              {forma === 'barra' ? (
                <motion.rect
                  x={L}
                  y={y - 9}
                  height={18}
                  rx={4}
                  fill={cor}
                  initial={{ width: 0 }}
                  whileInView={{ width: Math.max(2, escala(v) - L) }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.85, delay: i * 0.08, ease: 'easeOut' }}
                />
              ) : (
                <>
                  <line
                    x1={L}
                    y1={y}
                    x2={escala(v)}
                    y2={y}
                    stroke={cor}
                    strokeWidth="2"
                    opacity="0.35"
                  />
                  <motion.circle
                    cy={y}
                    r={d.nosso ? 7.5 : 6}
                    fill={cor}
                    stroke={cores.superficie}
                    strokeWidth="2"
                    initial={{ cx: L, opacity: 0 }}
                    whileInView={{ cx: escala(v), opacity: 1 }}
                    viewport={{ once: true }}
                    transition={{ duration: 0.8, delay: i * 0.08, ease: 'easeOut' }}
                  />
                </>
              )}

              <text
                x={escala(v) + 14}
                y={y + 4}
                className="svg-nota"
                fill={d.nosso ? cores.tinta : cores.tinta2}
                style={{ fontSize: 11.5 }}
              >
                {num(v, 4)}
              </text>
            </g>
          )
        })}
      </svg>

      <details className="tabela">
        <summary>Ver como tabela</summary>
        <table className="tabela-alt">
          <thead>
            <tr>
              <th>Modelo</th>
              <th>Classe</th>
              <th>MSE</th>
              <th>CI</th>
            </tr>
          </thead>
          <tbody>
            {dados.map((d) => (
              <tr key={d.modelo} className={d.nosso ? 'destaque' : undefined}>
                <td>{d.modelo}</td>
                <td>{CLASSE[d.classe].rotulo}</td>
                <td>{num(d.mse)}</td>
                <td>{num(d.ci)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="nota" style={{ marginTop: 8 }}>
          Conjunto {conjuntos[conj].nome}.
        </p>
      </details>
    </div>
  )
}

function ticks([a, b], n) {
  const passo = (b - a) / n
  const mag = Math.pow(10, Math.floor(Math.log10(passo)))
  const bonito = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((m) => m >= passo) || mag * 10
  const inicio = Math.ceil(a / bonito) * bonito
  const saida = []
  for (let v = inicio; v <= b + 1e-9; v += bonito) saida.push(Number(v.toFixed(6)))
  return saida
}
