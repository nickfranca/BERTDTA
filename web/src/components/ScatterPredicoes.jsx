import { useEffect, useMemo, useRef, useState } from 'react'
import { useReducedMotion } from 'framer-motion'
import { conjuntos, resultados } from '../conteudo'
import { cores, corConjunto } from '../paleta'
import Dica, { num } from './Dica'
import predDavis from '../data/predicoes_davis.json'
import predKiba from '../data/predicoes_kiba.json'

const FONTES = { davis: predDavis, kiba: predKiba }
const MARGEM = { esq: 54, dir: 16, topo: 16, base: 44 }

export default function ScatterPredicoes() {
  const semMovimento = useReducedMotion()
  const [conj, setConj] = useState('davis')
  const [dica, setDica] = useState(null)
  const [tamanho, setTamanho] = useState({ w: 640, h: 440 })
  const [progresso, setProgresso] = useState(1)

  const caixa = useRef(null)
  const tela = useRef(null)

  const fonte = FONTES[conj]
  const pontos = fonte.amostra
  const c = conjuntos[conj]
  const r = resultados[conj]

  const dominio = useMemo(() => {
    const vs = pontos.flat()
    const lo = Math.floor(Math.min(...vs) * 10) / 10
    const hi = Math.ceil(Math.max(...vs) * 10) / 10
    return [lo, hi]
  }, [pontos])

  /* acompanha a largura disponível */
  useEffect(() => {
    const el = caixa.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => {
      const w = e.contentRect.width
      setTamanho({ w, h: Math.max(320, Math.min(520, w * 0.72)) })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  /* entrada animada dos pontos ao trocar de conjunto */
  useEffect(() => {
    if (semMovimento) {
      setProgresso(1)
      return
    }
    setProgresso(0)
    let bruto
    const inicio = performance.now()
    const passo = (t) => {
      const p = Math.min(1, (t - inicio) / 900)
      setProgresso(p)
      if (p < 1) bruto = requestAnimationFrame(passo)
    }
    bruto = requestAnimationFrame(passo)
    return () => cancelAnimationFrame(bruto)
  }, [conj, semMovimento])

  const paraTela = (v, eixo) => {
    const { w, h } = tamanho
    const t = (v - dominio[0]) / (dominio[1] - dominio[0])
    return eixo === 'x'
      ? MARGEM.esq + t * (w - MARGEM.esq - MARGEM.dir)
      : h - MARGEM.base - t * (h - MARGEM.base - MARGEM.topo)
  }

  /* desenho */
  useEffect(() => {
    const cv = tela.current
    if (!cv) return
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    const { w, h } = tamanho
    cv.width = w * dpr
    cv.height = h * dpr
    cv.style.height = `${h}px`
    const ctx = cv.getContext('2d')
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)

    const marcas = ticks(dominio, 5)

    // grade
    ctx.strokeStyle = cores.grade
    ctx.lineWidth = 1
    ctx.globalAlpha = 0.4
    ctx.font = '11px "JetBrains Mono", monospace'
    marcas.forEach((m) => {
      const x = paraTela(m, 'x')
      const y = paraTela(m, 'y')
      ctx.beginPath()
      ctx.moveTo(x, MARGEM.topo)
      ctx.lineTo(x, h - MARGEM.base)
      ctx.moveTo(MARGEM.esq, y)
      ctx.lineTo(w - MARGEM.dir, y)
      ctx.stroke()
    })
    ctx.globalAlpha = 1
    ctx.fillStyle = cores.tinta3
    marcas.forEach((m) => {
      ctx.textAlign = 'center'
      ctx.fillText(num(m, 1), paraTela(m, 'x'), h - MARGEM.base + 18)
      ctx.textAlign = 'right'
      ctx.fillText(num(m, 1), MARGEM.esq - 8, paraTela(m, 'y') + 4)
    })

    // reta identidade (previsto = observado)
    ctx.strokeStyle = cores.tinta3
    ctx.setLineDash([5, 5])
    ctx.globalAlpha = 0.8
    ctx.beginPath()
    ctx.moveTo(paraTela(dominio[0], 'x'), paraTela(dominio[0], 'y'))
    ctx.lineTo(paraTela(dominio[1], 'x'), paraTela(dominio[1], 'y'))
    ctx.stroke()
    ctx.setLineDash([])
    ctx.globalAlpha = 1

    // anotação: teto censurado do ensaio, no Davis (em tinta, não em cor de série)
    if (conj === 'davis') {
      const x = paraTela(5, 'x')
      ctx.strokeStyle = cores.tinta2
      ctx.setLineDash([2, 4])
      ctx.globalAlpha = 0.75
      ctx.beginPath()
      ctx.moveTo(x, MARGEM.topo)
      ctx.lineTo(x, h - MARGEM.base)
      ctx.stroke()
      ctx.setLineDash([])
      ctx.fillStyle = cores.tinta2
      ctx.textAlign = 'left'
      ctx.fillText('teto do ensaio', x + 6, MARGEM.topo + 12)
      ctx.globalAlpha = 1
    }

    // pontos
    const total = Math.floor(pontos.length * progresso)
    ctx.fillStyle = corConjunto[conj] // Davis azul, KIBA âmbar
    ctx.globalAlpha = 0.33
    for (let i = 0; i < total; i++) {
      const [yt, yp] = pontos[i]
      ctx.beginPath()
      ctx.arc(paraTela(yt, 'x'), paraTela(yp, 'y'), 2.6, 0, Math.PI * 2)
      ctx.fill()
    }
    ctx.globalAlpha = 1

    // ponto sob o ponteiro
    if (dica?.ponto) {
      const [yt, yp] = dica.ponto
      ctx.strokeStyle = cores.tinta
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.arc(paraTela(yt, 'x'), paraTela(yp, 'y'), 6.5, 0, Math.PI * 2)
      ctx.stroke()
    }
  }, [tamanho, pontos, progresso, dominio, conj, dica])

  function mover(e) {
    const r2 = tela.current.getBoundingClientRect()
    const mx = e.clientX - r2.left
    const my = e.clientY - r2.top
    let melhor = null
    let dist = 14 * 14
    for (const p of pontos) {
      const dx = paraTela(p[0], 'x') - mx
      const dy = paraTela(p[1], 'y') - my
      const d = dx * dx + dy * dy
      if (d < dist) {
        dist = d
        melhor = p
      }
    }
    if (!melhor) {
      setDica(null)
      return
    }
    setDica({
      x: mx,
      y: my - 6,
      ponto: melhor,
      linhas: [
        { rotulo: 'observado', valor: num(melhor[0], 3) },
        { rotulo: 'previsto', valor: num(melhor[1], 3) },
        {
          rotulo: 'erro',
          valor: num(melhor[1] - melhor[0], 3),
          cor: Math.abs(melhor[1] - melhor[0]) > 1 ? cores.alerta : undefined,
        },
      ],
    })
  }

  return (
    <div className="grafico" ref={caixa} style={{ position: 'relative' }}>
      <div className="controles" style={{ marginTop: 0, marginBottom: 14 }}>
        <div className="alternador" role="group" aria-label="Conjunto de dados">
          {Object.keys(conjuntos).map((k) => (
            <button key={k} className="botao" aria-pressed={conj === k} onClick={() => setConj(k)}>
              {conjuntos[k].nome}
            </button>
          ))}
        </div>
        <span className="nota">
          amostra de {pontos.length.toLocaleString('pt-BR')} dos{' '}
          {fonte.n_total.toLocaleString('pt-BR')} pares de teste · MSE {num(r.mse)} · CI{' '}
          {num(r.ci)}
        </span>
      </div>

      <Dica dica={dica} />
      <canvas
        className="tela"
        ref={tela}
        onMouseMove={mover}
        onMouseLeave={() => setDica(null)}
        style={{ width: '100%', cursor: 'crosshair' }}
      />
      <p className="nota" style={{ marginTop: 10 }}>
        Eixo horizontal: afinidade observada ({c.rotulo}). Eixo vertical: prevista. A diagonal
        tracejada é a predição perfeita. Predições de uma das cinco rotações, sobre a partição
        oficial de teste.
        {conj === 'davis'
          ? ' A linha vertical em 5,0 marca o teto censurado do ensaio, onde estão 69,6% dos rótulos do conjunto.'
          : ''}
      </p>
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
