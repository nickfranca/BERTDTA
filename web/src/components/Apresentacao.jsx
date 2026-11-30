/**
 * Modo apresentação: o mesmo site, dirigível pelo teclado durante a defesa.
 *
 *   ← ↑ PageUp      seção anterior
 *   → ↓ PageDown    próxima seção
 *   Home / End      primeira / última
 *   R               roteiro de fala (só para quem apresenta)
 *   ?               atalhos
 *
 * Nada disso altera a leitura normal da página: a barra de progresso e o
 * indicador são discretos, e o roteiro começa fechado. O componente devolve
 * também a seção corrente, para que o menu do topo a destaque.
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { secoes } from '../conteudo'

/** Observa qual seção ocupa a faixa superior da tela. */
export function useSecaoAtual() {
  const [atual, setAtual] = useState(0)

  useEffect(() => {
    const alvos = secoes
      .map((s) => document.getElementById(s.id))
      .filter(Boolean)
    if (!alvos.length) return

    const observador = new IntersectionObserver(
      (entradas) => {
        const visiveis = entradas
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)
        if (!visiveis.length) return
        const i = secoes.findIndex((s) => s.id === visiveis[0].target.id)
        if (i >= 0) setAtual(i)
      },
      { rootMargin: '-10% 0px -70% 0px', threshold: 0 },
    )

    alvos.forEach((a) => observador.observe(a))
    return () => observador.disconnect()
  }, [])

  return atual
}

export default function Apresentacao({ atual }) {
  const [roteiro, setRoteiro] = useState(false)
  const [ajuda, setAjuda] = useState(false)
  const [progresso, setProgresso] = useState(0)
  const atualRef = useRef(atual)
  atualRef.current = atual

  const ir = useCallback((indice) => {
    const i = Math.max(0, Math.min(secoes.length - 1, indice))
    const alvo = document.getElementById(secoes[i].id)
    if (!alvo) return
    alvo.scrollIntoView({
      behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches
        ? 'auto'
        : 'smooth',
      block: 'start',
    })
  }, [])

  useEffect(() => {
    function barra() {
      const alcance = document.body.scrollHeight - window.innerHeight
      setProgresso(alcance > 0 ? window.scrollY / alcance : 0)
    }
    barra()
    window.addEventListener('scroll', barra, { passive: true })
    window.addEventListener('resize', barra)
    return () => {
      window.removeEventListener('scroll', barra)
      window.removeEventListener('resize', barra)
    }
  }, [])

  useEffect(() => {
    function tecla(e) {
      if (e.metaKey || e.ctrlKey || e.altKey) return
      // não sequestrar teclas de quem está interagindo com um controle
      const alvo = e.target
      const interativo =
        alvo instanceof HTMLElement &&
        alvo.closest('button, a, input, textarea, select, summary, [contenteditable]')

      switch (e.key) {
        case 'ArrowRight':
        case 'ArrowDown':
        case 'PageDown':
          e.preventDefault()
          ir(atualRef.current + 1)
          break
        case 'ArrowLeft':
        case 'ArrowUp':
        case 'PageUp':
          e.preventDefault()
          ir(atualRef.current - 1)
          break
        case 'Home':
          e.preventDefault()
          ir(0)
          break
        case 'End':
          e.preventDefault()
          ir(secoes.length - 1)
          break
        case 'r':
        case 'R':
          if (interativo) return
          setRoteiro((v) => !v)
          break
        case '?':
          setAjuda((v) => !v)
          break
        case 'Escape':
          setAjuda(false)
          setRoteiro(false)
          break
        default:
      }
    }
    window.addEventListener('keydown', tecla)
    return () => window.removeEventListener('keydown', tecla)
  }, [ir])

  const s = secoes[atual] ?? secoes[0]

  return (
    <>
      <div className="progresso" aria-hidden="true">
        <div className="progresso-barra" style={{ transform: `scaleX(${progresso})` }} />
      </div>

      <div className="piloto">
        <button
          type="button"
          className="piloto-seta"
          onClick={() => ir(atual - 1)}
          disabled={atual === 0}
          aria-label="Seção anterior"
        >
          ←
        </button>

        <span className="piloto-posicao">
          <b>{String(atual + 1).padStart(2, '0')}</b>
          <i>/{String(secoes.length).padStart(2, '0')}</i>
          <em>{s.etapa}</em>
        </span>

        <button
          type="button"
          className="piloto-seta"
          onClick={() => ir(atual + 1)}
          disabled={atual === secoes.length - 1}
          aria-label="Próxima seção"
        >
          →
        </button>

        <button
          type="button"
          className={`piloto-alterna${roteiro ? ' ativo' : ''}`}
          onClick={() => setRoteiro((v) => !v)}
          aria-pressed={roteiro}
          title="Roteiro de fala (R)"
        >
          roteiro
        </button>

        <button
          type="button"
          className="piloto-alterna"
          onClick={() => setAjuda((v) => !v)}
          aria-pressed={ajuda}
          title="Atalhos (?)"
        >
          ?
        </button>
      </div>

      <AnimatePresence>
        {roteiro ? (
          <motion.aside
            key="roteiro"
            className="roteiro"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 20 }}
            transition={{ duration: 0.25 }}
          >
            <header>
              <span className="etiqueta" style={{ margin: 0 }}>
                Roteiro · {s.nome}
              </span>
              <button type="button" onClick={() => setRoteiro(false)} aria-label="Fechar roteiro">
                ×
              </button>
            </header>
            <p className="roteiro-fala">{s.fala}</p>
            {s.pergunta ? (
              <div className="roteiro-pergunta">
                <p className="roteiro-q">{s.pergunta.q}</p>
                <p className="roteiro-a">{s.pergunta.a}</p>
              </div>
            ) : null}
          </motion.aside>
        ) : null}
      </AnimatePresence>

      <AnimatePresence>
        {ajuda ? (
          <motion.div
            key="ajuda"
            className="ajuda"
            initial={{ opacity: 0, scale: 0.97 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.97 }}
            transition={{ duration: 0.18 }}
            onClick={() => setAjuda(false)}
          >
            <div className="ajuda-caixa" onClick={(e) => e.stopPropagation()}>
              <h3>Atalhos da apresentação</h3>
              <dl>
                <div>
                  <dt>
                    <kbd>→</kbd> <kbd>↓</kbd> <kbd>PgDn</kbd>
                  </dt>
                  <dd>próxima seção</dd>
                </div>
                <div>
                  <dt>
                    <kbd>←</kbd> <kbd>↑</kbd> <kbd>PgUp</kbd>
                  </dt>
                  <dd>seção anterior</dd>
                </div>
                <div>
                  <dt>
                    <kbd>Home</kbd> <kbd>End</kbd>
                  </dt>
                  <dd>primeira / última</dd>
                </div>
                <div>
                  <dt>
                    <kbd>R</kbd>
                  </dt>
                  <dd>roteiro de fala</dd>
                </div>
                <div>
                  <dt>
                    <kbd>Esc</kbd>
                  </dt>
                  <dd>fechar tudo</dd>
                </div>
              </dl>
              <p className="nota">
                As setas de um apresentador sem fio enviam as mesmas teclas de PageUp e PageDown.
              </p>
            </div>
          </motion.div>
        ) : null}
      </AnimatePresence>
    </>
  )
}
