import { useRef, useState } from 'react'
import { motion } from 'framer-motion'
import { conjuntos, sobreajuste } from '../conteudo'
import { cores } from '../paleta'
import Dica, { num } from './Dica'

const COR_TREINO = cores.saida // aqua — slot 3
const COR_TESTE = cores.vermelho // vermelho — slot 8

const W = 520
const H = 280
const BASE = 212
const TOPO = 22

export default function Sobreajuste() {
  const [dica, setDica] = useState(null)
  const caixa = useRef(null)

  const grupos = ['davis', 'kiba'].map((k) => ({
    chave: k,
    nome: conjuntos[k].nome,
    ...sobreajuste[k],
  }))

  const maxV = 0.3
  const alturaDe = (v) => ((v / maxV) * (BASE - TOPO))
  const marcas = [0, 0.1, 0.2, 0.3]

  const larguraGrupo = 150
  const xGrupo = (i) => 96 + i * (larguraGrupo + 76)
  const larguraBarra = 54

  function posicionar(e) {
    const r = caixa.current.getBoundingClientRect()
    return { x: e.clientX - r.left, y: e.clientY - r.top - 6 }
  }

  return (
    <div className="grafico" ref={caixa}>
      <h3>Erro de treino × erro de teste</h3>
      <p className="grafico-sub">
        Um modelo por conjunto, com os mesmos hiperparâmetros. O erro de treino foi medido em modo
        de avaliação (sem dropout) sobre as dobras de treinamento.
      </p>

      <div className="legenda">
        <span>
          <i className="chave" style={{ background: COR_TREINO }} /> treino
        </span>
        <span>
          <i className="chave" style={{ background: COR_TESTE }} /> teste
        </span>
      </div>

      <Dica dica={dica} />
      <svg viewBox={`0 0 ${W} ${H}`} onMouseLeave={() => setDica(null)}>
        {marcas.map((m) => (
          <g key={m}>
            <line
              x1={72}
              y1={BASE - alturaDe(m)}
              x2={W - 16}
              y2={BASE - alturaDe(m)}
              stroke={cores.grade}
              strokeWidth="1"
              opacity={m === 0 ? 0.9 : 0.4}
            />
            <text x={62} y={BASE - alturaDe(m) + 4} textAnchor="end" className="svg-nota">
              {num(m, 1)}
            </text>
          </g>
        ))}
        <text
          x={16}
          y={(BASE + TOPO) / 2}
          className="svg-nota"
          transform={`rotate(-90 16 ${(BASE + TOPO) / 2})`}
          textAnchor="middle"
        >
          MSE
        </text>

        {grupos.map((g, i) => {
          const x0 = xGrupo(i)
          const barras = [
            { rotulo: 'treino', v: g.mseTreino, ci: g.ciTreino, cor: COR_TREINO },
            { rotulo: 'teste', v: g.mseTeste, ci: g.ciTeste, cor: COR_TESTE },
          ]
          return (
            <g key={g.chave}>
              {barras.map((b, j) => {
                /* 2 unidades de folga entre barras vizinhas */
                const x = x0 + j * (larguraBarra + 2)
                const h = alturaDe(b.v)
                return (
                  <g
                    key={b.rotulo}
                    onMouseMove={(e) =>
                      setDica({
                        ...posicionar(e),
                        linhas: [
                          { valor: `${g.nome} · ${b.rotulo}`, cor: b.cor },
                          { rotulo: 'MSE', valor: num(b.v) },
                          { rotulo: 'CI', valor: num(b.ci) },
                        ],
                      })
                    }
                  >
                    <rect
                      x={x}
                      y={TOPO}
                      width={larguraBarra}
                      height={BASE - TOPO}
                      fill="transparent"
                    />
                    <motion.rect
                      x={x}
                      width={larguraBarra}
                      rx={4}
                      fill={b.cor}
                      initial={{ y: BASE, height: 0 }}
                      whileInView={{ y: BASE - h, height: h }}
                      viewport={{ once: true }}
                      transition={{ duration: 0.8, delay: 0.1 * (i * 2 + j), ease: 'easeOut' }}
                    />
                    <text
                      x={x + larguraBarra / 2}
                      y={BASE - h - 9}
                      textAnchor="middle"
                      className="svg-nota"
                      fill={cores.tinta2}
                      style={{ fontSize: 11.5 }}
                    >
                      {num(b.v)}
                    </text>
                    <text
                      x={x + larguraBarra / 2}
                      y={BASE + 17}
                      textAnchor="middle"
                      className="svg-nota"
                    >
                      {b.rotulo}
                    </text>
                  </g>
                )
              })}

              {/* razão entre os dois erros */}
              <g>
                <line
                  x1={x0 + larguraBarra + 56}
                  y1={BASE - alturaDe(g.mseTreino)}
                  x2={x0 + larguraBarra + 56}
                  y2={BASE - alturaDe(g.mseTeste)}
                  stroke={cores.tinta3}
                  strokeWidth="1"
                />
                <text
                  x={x0 + larguraBarra + 62}
                  y={BASE - alturaDe((g.mseTreino + g.mseTeste) / 2) + 4}
                  className="svg-nota"
                  fill={cores.tinta2}
                >
                  {String(g.razao).replace('.', ',')}×
                </text>
              </g>

              <text
                x={x0 + larguraBarra + 1}
                y={BASE + 40}
                textAnchor="middle"
                className="svg-rotulo"
              >
                {g.nome}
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
              <th>Conjunto</th>
              <th>MSE treino</th>
              <th>MSE teste</th>
              <th>Razão</th>
              <th>CI treino</th>
              <th>CI teste</th>
            </tr>
          </thead>
          <tbody>
            {grupos.map((g) => (
              <tr key={g.chave}>
                <td>{g.nome}</td>
                <td>{num(g.mseTreino)}</td>
                <td>{num(g.mseTeste)}</td>
                <td>{String(g.razao).replace('.', ',')}×</td>
                <td>{num(g.ciTreino)}</td>
                <td>{num(g.ciTeste)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  )
}
