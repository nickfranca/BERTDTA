import { useEffect, useMemo, useRef, useState } from 'react'
import { useReducedMotion } from 'framer-motion'
import { cores, corSequencial } from '../paleta'
import Dica, { num } from './Dica'
import mapaFarmacos from '../data/mapa_farmacos.json'
import mapaProteinas from '../data/mapa_proteinas.json'

const ENTIDADES = {
  farmaco: {
    nome: 'Fármacos',
    pontos: mapaFarmacos,
    cor: cores.farmaco,
    descricao: '2.111 fármacos do KIBA, um ponto por molécula',
    propriedades: [
      { chave: 'peso', nome: 'Peso molecular', unidade: 'g/mol', casas: 0 },
      { chave: 'logp', nome: 'logP', unidade: '', casas: 1 },
      { chave: 'aneis', nome: 'Anéis aromáticos', unidade: '', casas: 0 },
    ],
  },
  proteina: {
    nome: 'Proteínas',
    pontos: mapaProteinas,
    cor: cores.proteina,
    descricao: '229 proteínas quinase do KIBA, um ponto por proteína',
    propriedades: [
      { chave: 'tamanho', nome: 'Tamanho da sequência', unidade: 'resíduos', casas: 0 },
      { chave: 'grupo', nome: 'Grupo de quinase', categorico: true },
    ],
  },
}

export default function MapaEmbeddings() {
  const semMovimento = useReducedMotion()
  const [ent, setEnt] = useState('farmaco')
  const [prop, setProp] = useState('peso')
  const [grupo, setGrupo] = useState(null)
  const [dica, setDica] = useState(null)
  const [tamanho, setTamanho] = useState({ w: 640, h: 440 })
  const [progresso, setProgresso] = useState(1)

  const caixa = useRef(null)
  const tela = useRef(null)

  const e = ENTIDADES[ent]
  const propAtual = e.propriedades.find((p) => p.chave === prop) || e.propriedades[0]
  const pontos = e.pontos

  const grupos = useMemo(() => {
    if (ent !== 'proteina') return []
    const conta = new Map()
    pontos.forEach((p) => conta.set(p.grupo, (conta.get(p.grupo) || 0) + 1))
    return [...conta.entries()].sort((a, b) => b[1] - a[1])
  }, [ent, pontos])

  const faixa = useMemo(() => {
    if (propAtual.categorico) return null
    const vs = pontos.map((p) => p[propAtual.chave]).filter((v) => typeof v === 'number')
    return [Math.min(...vs), Math.max(...vs)]
  }, [pontos, propAtual])

  useEffect(() => {
    const el = caixa.current
    if (!el) return
    const ro = new ResizeObserver(([x]) => {
      const w = x.contentRect.width
      setTamanho({ w, h: Math.max(320, Math.min(500, w * 0.66)) })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    if (semMovimento) {
      setProgresso(1)
      return
    }
    setProgresso(0)
    let id
    const inicio = performance.now()
    const passo = (t) => {
      const p = Math.min(1, (t - inicio) / 1100)
      setProgresso(p)
      if (p < 1) id = requestAnimationFrame(passo)
    }
    id = requestAnimationFrame(passo)
    return () => cancelAnimationFrame(id)
  }, [ent, semMovimento])

  const pad = 26
  const paraTela = (p) => ({
    x: pad + ((p.x + 1) / 2) * (tamanho.w - pad * 2),
    y: pad + ((p.y + 1) / 2) * (tamanho.h - pad * 2),
  })

  const corDoPonto = (p) => {
    if (propAtual.categorico) {
      if (!grupo) return e.cor
      return p.grupo === grupo ? e.cor : cores.tinta3
    }
    const v = p[propAtual.chave]
    if (typeof v !== 'number' || !faixa) return cores.tinta3
    const t = faixa[1] === faixa[0] ? 0.5 : (v - faixa[0]) / (faixa[1] - faixa[0])
    return corSequencial(0.25 + t * 0.75)
  }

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

    const destacando = propAtual.categorico && grupo
    const ordenados = destacando
      ? [...pontos].sort((a, b) => (a.grupo === grupo ? 1 : 0) - (b.grupo === grupo ? 1 : 0))
      : pontos

    const total = Math.floor(ordenados.length * progresso)
    for (let i = 0; i < total; i++) {
      const p = ordenados[i]
      const { x, y } = paraTela(p)
      const realce = destacando && p.grupo === grupo
      ctx.globalAlpha = destacando ? (realce ? 0.95 : 0.16) : 0.6
      ctx.fillStyle = corDoPonto(p)
      ctx.beginPath()
      ctx.arc(x, y, realce ? 5 : ent === 'proteina' ? 4.2 : 2.9, 0, Math.PI * 2)
      ctx.fill()
    }
    ctx.globalAlpha = 1

    if (dica?.ponto) {
      const { x, y } = paraTela(dica.ponto)
      ctx.strokeStyle = cores.tinta
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.arc(x, y, 7.5, 0, Math.PI * 2)
      ctx.stroke()
    }
  }, [tamanho, pontos, progresso, propAtual, grupo, dica, ent, faixa])

  function mover(ev) {
    const r = tela.current.getBoundingClientRect()
    const mx = ev.clientX - r.left
    const my = ev.clientY - r.top
    let melhor = null
    let dist = 16 * 16
    for (const p of pontos) {
      const { x, y } = paraTela(p)
      const d = (x - mx) ** 2 + (y - my) ** 2
      if (d < dist) {
        dist = d
        melhor = p
      }
    }
    if (!melhor) {
      setDica(null)
      return
    }
    const linhas = [{ valor: melhor.id, cor: e.cor }]
    e.propriedades.forEach((pr) => {
      const v = melhor[pr.chave]
      if (v === undefined) return
      linhas.push({
        rotulo: pr.nome,
        valor:
          typeof v === 'number'
            ? `${num(v, pr.casas ?? 1)}${pr.unidade ? ' ' + pr.unidade : ''}`
            : String(v),
      })
    })
    setDica({ x: mx, y: my - 6, ponto: melhor, linhas })
  }

  function trocarEntidade(k) {
    setEnt(k)
    setProp(ENTIDADES[k].propriedades[0].chave)
    setGrupo(null)
    setDica(null)
  }

  return (
    <div className="grafico" ref={caixa} style={{ position: 'relative' }}>
      <div className="controles" style={{ marginTop: 0, marginBottom: 12 }}>
        <div className="alternador" role="group" aria-label="Entidade">
          {Object.keys(ENTIDADES).map((k) => (
            <button
              key={k}
              className="botao"
              aria-pressed={ent === k}
              onClick={() => trocarEntidade(k)}
            >
              {ENTIDADES[k].nome}
            </button>
          ))}
        </div>
        <div className="alternador" role="group" aria-label="Propriedade">
          {e.propriedades.map((p) => (
            <button
              key={p.chave}
              className="botao"
              aria-pressed={propAtual.chave === p.chave}
              onClick={() => {
                setProp(p.chave)
                setGrupo(null)
              }}
            >
              {p.nome}
            </button>
          ))}
        </div>
      </div>

      {propAtual.categorico ? (
        <div className="legenda">
          <span className="nota" style={{ marginRight: 2 }}>
            destacar:
          </span>
          {grupos.map(([g, n]) => (
            <button
              key={g}
              className="botao"
              style={{ fontSize: 12, padding: '3px 9px' }}
              aria-pressed={grupo === g}
              onClick={() => setGrupo(grupo === g ? null : g)}
            >
              {g} <span style={{ opacity: 0.6 }}>{n}</span>
            </button>
          ))}
        </div>
      ) : (
        faixa && (
          <div className="legenda">
            <span>
              {propAtual.nome}
              {propAtual.unidade ? ` (${propAtual.unidade})` : ''}
            </span>
            <span style={{ gap: 8 }}>
              <span className="nota">{num(faixa[0], propAtual.casas ?? 1)}</span>
              <i
                style={{
                  width: 140,
                  height: 10,
                  borderRadius: 3,
                  background: `linear-gradient(90deg, ${corSequencial(0.25)}, ${corSequencial(
                    0.6
                  )}, ${corSequencial(1)})`,
                }}
              />
              <span className="nota">{num(faixa[1], propAtual.casas ?? 1)}</span>
            </span>
          </div>
        )
      )}

      <Dica dica={dica} />
      <canvas
        className="tela"
        ref={tela}
        onMouseMove={mover}
        onMouseLeave={() => setDica(null)}
        style={{ width: '100%', cursor: 'crosshair' }}
      />
      <p className="nota" style={{ marginTop: 10 }}>
        {e.descricao}. Projeção UMAP sobre os embeddings originais (768d / 1024d), apenas para
        visualização: os eixos não têm unidade e nenhuma análise do trabalho depende dela — o
        modelo recebe os vetores completos, sem redução.
      </p>
    </div>
  )
}
