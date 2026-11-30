import { useEffect, useState } from 'react'
import { motion, useReducedMotion } from 'framer-motion'
import { cabeca, codificadores, etapas } from '../conteudo'
import { cores } from '../paleta'

/* Exemplos reais dos conjuntos, usados só como ilustração da entrada. */
const SMILES = 'CC1CCN(CC1N(C)C2=NC=NC3=C2C=CN3)C(=O)CC#N'
const SEQ = 'MTVKTEAAKGTLTYSRMRGMVAILIAFMKQRRMGLNDFIQKIA'

const yA = 120 // trilha do fármaco
const yB = 360 // trilha da proteína
const yC = 240 // trilha combinada

/* Conectores: cada um carrega partículas de brilho. */
const conectores = [
  { d: 'M196 120 H236', cor: cores.farmaco, etapas: ['entrada', 'codificar'] },
  { d: 'M416 120 H456', cor: cores.farmaco, etapas: ['codificar', 'pooling'] },
  { d: 'M616 120 C 650 120, 650 182, 684 182', cor: cores.farmaco, etapas: ['pooling', 'fusao'] },
  { d: 'M196 360 H236', cor: cores.proteina, etapas: ['entrada', 'codificar'] },
  { d: 'M416 360 H456', cor: cores.proteina, etapas: ['codificar', 'pooling'] },
  { d: 'M616 360 C 650 360, 650 290, 684 290', cor: cores.proteina, etapas: ['pooling', 'fusao'] },
  { d: 'M716 240 H780', cor: cores.fusao, etapas: ['fusao', 'cabeca'] },
  { d: 'M1040 240 H1080', cor: cores.saida, etapas: ['cabeca', 'saida'] },
]

const colunasMlp = [
  { x: 812, n: 8, rotulo: '1024' },
  { x: 876, n: 8, rotulo: '1024' },
  { x: 940, n: 5, rotulo: '512' },
  { x: 1004, n: 1, rotulo: '1' },
]

function nosDaColuna({ x, n }) {
  const passo = 26
  const alto = (n - 1) * passo
  return Array.from({ length: n }, (_, i) => ({ x, y: yC - alto / 2 + i * passo }))
}

export default function Pipeline() {
  const semMovimento = useReducedMotion()
  const [ativa, setAtiva] = useState(0)
  const [tocando, setTocando] = useState(true)

  useEffect(() => {
    if (!tocando || semMovimento) return
    const t = setInterval(() => setAtiva((a) => (a + 1) % etapas.length), 4600)
    return () => clearInterval(t)
  }, [tocando, semMovimento])

  const etapaAtiva = etapas[ativa]
  const foco = (id) => (etapaAtiva.id === id ? 1 : 0.3)
  const ativo = (id) => etapaAtiva.id === id

  function escolher(i) {
    setAtiva(i)
    setTocando(false)
  }

  return (
    <div>
      <div className="palco" style={{ overflowX: 'auto' }}>
        <svg viewBox="0 0 1180 500" role="img" style={{ minWidth: 880 }}>
          <title>
            Arquitetura: SMILES e sequência de aminoácidos passam por ChemBERTa e ProtBERT
            congelados, são agregados por média, concatenados em 1.792 dimensões e alimentam uma
            rede densa que devolve a afinidade prevista.
          </title>

          <defs>
            <filter id="brilho" x="-120%" y="-120%" width="340%" height="340%">
              <feGaussianBlur stdDeviation="3.2" result="b" />
              <feMerge>
                <feMergeNode in="b" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
            <filter id="brilhoForte" x="-60%" y="-60%" width="220%" height="220%">
              <feGaussianBlur stdDeviation="7" result="b" />
              <feMerge>
                <feMergeNode in="b" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
            <linearGradient id="gradFarmaco" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={cores.farmaco} stopOpacity="0.95" />
              <stop offset="100%" stopColor={cores.farmaco} stopOpacity="0.45" />
            </linearGradient>
            <linearGradient id="gradProteina" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={cores.proteina} stopOpacity="0.9" />
              <stop offset="100%" stopColor={cores.proteina} stopOpacity="0.4" />
            </linearGradient>
            <linearGradient id="varredura" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#ffffff" stopOpacity="0" />
              <stop offset="50%" stopColor="#ffffff" stopOpacity="0.5" />
              <stop offset="100%" stopColor="#ffffff" stopOpacity="0" />
            </linearGradient>
          </defs>

          {/* trilhos de fundo */}
          <g stroke={cores.grade} strokeWidth="1" opacity="0.35">
            <line x1="24" y1={yA} x2="616" y2={yA} strokeDasharray="2 6" />
            <line x1="24" y1={yB} x2="616" y2={yB} strokeDasharray="2 6" />
          </g>

          {/* conectores + partículas */}
          {conectores.map((c, i) => {
            const aceso = c.etapas.includes(etapaAtiva.id)
            return (
              <g key={i} opacity={aceso ? 1 : 0.35}>
                <path d={c.d} fill="none" stroke={c.cor} strokeWidth="1.6" opacity="0.5" />
                <path
                  className={semMovimento ? undefined : 'fluxo'}
                  d={c.d}
                  fill="none"
                  stroke={c.cor}
                  strokeWidth="2"
                  strokeDasharray="7 11"
                  opacity="0.9"
                />
                {!semMovimento &&
                  [0, 0.75, 1.5].map((atraso) => (
                    <circle key={atraso} r="3.4" fill={c.cor} filter="url(#brilho)">
                      <animateMotion
                        dur="2.25s"
                        begin={`${atraso}s`}
                        repeatCount="indefinite"
                        path={c.d}
                      />
                      <animate
                        attributeName="opacity"
                        dur="2.25s"
                        begin={`${atraso}s`}
                        repeatCount="indefinite"
                        values="0;1;1;0"
                        keyTimes="0;0.2;0.8;1"
                      />
                    </circle>
                  ))}
              </g>
            )
          })}

          {/* ---------------------------------------------------- entradas */}
          <Cartao
            x={24}
            y={yA - 48}
            w={172}
            h={96}
            cor={cores.farmaco}
            opacidade={foco('entrada')}
            aceso={ativo('entrada')}
            titulo="Fármaco"
            subtitulo="SMILES"
          >
            <Tokens y={yA + 6} x={38} cor={cores.farmaco} texto={SMILES} semMovimento={semMovimento} />
          </Cartao>

          <Cartao
            x={24}
            y={yB - 48}
            w={172}
            h={96}
            cor={cores.proteina}
            opacidade={foco('entrada')}
            aceso={ativo('entrada')}
            titulo="Proteína"
            subtitulo="aminoácidos"
          >
            <Tokens y={yB + 6} x={38} cor={cores.proteina} texto={SEQ} semMovimento={semMovimento} />
          </Cartao>

          {/* ------------------------------------------------ codificadores */}
          <Codificador
            x={236}
            y={yA - 70}
            cor={cores.farmaco}
            opacidade={foco('codificar')}
            aceso={ativo('codificar')}
            info={codificadores.farmaco}
            camadasDesenhadas={6}
            semMovimento={semMovimento}
          />
          <Codificador
            x={236}
            y={yB - 70}
            cor={cores.proteina}
            opacidade={foco('codificar')}
            aceso={ativo('codificar')}
            info={codificadores.proteina}
            camadasDesenhadas={8}
            semMovimento={semMovimento}
          />

          {/* ---------------------------------------------------- agregação */}
          <Agregacao
            x={456}
            y={yA - 55}
            cor={cores.farmaco}
            grad="url(#gradFarmaco)"
            dim={768}
            opacidade={foco('pooling')}
            aceso={ativo('pooling')}
            semMovimento={semMovimento}
          />
          <Agregacao
            x={456}
            y={yB - 55}
            cor={cores.proteina}
            grad="url(#gradProteina)"
            dim={1024}
            opacidade={foco('pooling')}
            aceso={ativo('pooling')}
            semMovimento={semMovimento}
          />

          {/* ------------------------------------------------------- fusão */}
          <motion.g animate={{ opacity: foco('fusao') }} transition={{ duration: 0.5 }}>
            <rect
              x={680}
              y={132}
              width={36}
              height={220}
              rx={8}
              fill="none"
              stroke={ativo('fusao') ? cores.fusao : cores.borda || cores.grade}
              strokeWidth={ativo('fusao') ? 1.6 : 1}
              opacity="0.8"
            />
            <rect x={684} y={138} width={28} height={86} rx={5} fill="url(#gradFarmaco)" />
            <rect x={684} y={227} width={28} height={119} rx={5} fill="url(#gradProteina)" />
            {!semMovimento && (
              <motion.rect
                x={684}
                width={28}
                height={40}
                fill="url(#varredura)"
                initial={{ y: 138 }}
                animate={{ y: [138, 306, 138] }}
                transition={{ duration: 4.2, repeat: Infinity, ease: 'easeInOut' }}
                opacity="0.5"
              />
            )}
            <text x={698} y={122} textAnchor="middle" className="svg-rotulo">
              concatenar
            </text>
            <text x={698} y={370} textAnchor="middle" className="svg-valor" fill={cores.fusao}>
              1.792
            </text>
            <text x={698} y={386} textAnchor="middle" className="svg-nota">
              dimensões
            </text>
            <text x={670} y={185} textAnchor="end" className="svg-nota" fill={cores.farmaco}>
              768
            </text>
            <text x={670} y={292} textAnchor="end" className="svg-nota" fill={cores.proteina}>
              1024
            </text>
          </motion.g>

          {/* --------------------------------------------------- cabeça MLP */}
          <motion.g animate={{ opacity: foco('cabeca') }} transition={{ duration: 0.5 }}>
            <rect
              x={786}
              y={132}
              width={248}
              height={220}
              rx={12}
              fill={cores.superficie2}
              stroke={ativo('cabeca') ? cores.fusao : cores.grade}
              strokeWidth={ativo('cabeca') ? 1.6 : 1}
              opacity="0.9"
            />
            <text x={910} y={122} textAnchor="middle" className="svg-rotulo">
              rede densa · cabeça do DeepDTA
            </text>

            {/* arestas */}
            <g stroke={cores.fusao} strokeWidth="0.6" opacity="0.22">
              {colunasMlp.slice(0, -1).map((col, ci) =>
                nosDaColuna(col).map((a, ai) =>
                  nosDaColuna(colunasMlp[ci + 1]).map((b, bi) => (
                    <line key={`${ci}-${ai}-${bi}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} />
                  ))
                )
              )}
            </g>

            {/* nós, com onda de ativação da esquerda para a direita */}
            {colunasMlp.map((col, ci) => (
              <g key={col.x}>
                {nosDaColuna(col).map((no, ni) =>
                  semMovimento ? (
                    <circle key={ni} cx={no.x} cy={no.y} r="6.5" fill={cores.fusao} opacity="0.7" />
                  ) : (
                    <motion.circle
                      key={ni}
                      cx={no.x}
                      cy={no.y}
                      r="6.5"
                      fill={cores.fusao}
                      animate={{ opacity: [0.3, 1, 0.3], r: [6, 7.6, 6] }}
                      transition={{
                        duration: 2.4,
                        repeat: Infinity,
                        ease: 'easeInOut',
                        delay: ci * 0.3 + ni * 0.05,
                      }}
                    />
                  )
                )}
                <text x={col.x} y={366} textAnchor="middle" className="svg-nota">
                  {col.rotulo}
                </text>
              </g>
            ))}
            <text x={910} y={386} textAnchor="middle" className="svg-nota">
              ReLU · dropout {String(cabeca.dropout).replace('.', ',')} · Adam · MSE
            </text>
          </motion.g>

          {/* -------------------------------------------------------- saída */}
          <motion.g animate={{ opacity: foco('saida') }} transition={{ duration: 0.5 }}>
            <rect
              x={1080}
              y={200}
              width={76}
              height={80}
              rx={12}
              fill={cores.superficie2}
              stroke={ativo('saida') ? cores.saida : cores.grade}
              strokeWidth={ativo('saida') ? 1.8 : 1}
            />
            {!semMovimento && (
              <motion.rect
                x={1080}
                y={200}
                width={76}
                height={80}
                rx={12}
                fill="none"
                stroke={cores.saida}
                strokeWidth="1.4"
                animate={{ opacity: [0.7, 0] }}
                transition={{ duration: 2.6, repeat: Infinity, ease: 'easeOut' }}
              />
            )}
            <text
              x={1118}
              y={248}
              textAnchor="middle"
              fill={cores.saida}
              style={{ font: '600 26px var(--fonte)' }}
              filter={semMovimento ? undefined : 'url(#brilhoForte)'}
            >
              ŷ
            </text>
            <text x={1118} y={296} textAnchor="middle" className="svg-rotulo">
              afinidade
            </text>
            <text x={1118} y={312} textAnchor="middle" className="svg-nota">
              prevista
            </text>
          </motion.g>

          {/* faixa de rótulos das colunas */}
          <g className="svg-nota" fill={cores.tinta3}>
            <text x={110} y={444} textAnchor="middle">
              1 · entrada
            </text>
            <text x={326} y={444} textAnchor="middle">
              2 · codificar
            </text>
            <text x={536} y={444} textAnchor="middle">
              3 · agregar
            </text>
            <text x={698} y={444} textAnchor="middle">
              4 · concatenar
            </text>
            <text x={910} y={444} textAnchor="middle">
              5 · regressão
            </text>
            <text x={1118} y={444} textAnchor="middle">
              6 · saída
            </text>
          </g>
          <line
            x1="24"
            y1="462"
            x2="1156"
            y2="462"
            stroke={cores.grade}
            strokeWidth="1"
            opacity="0.5"
          />
          <text x={24} y={482} className="svg-nota" fill={cores.tinta3}>
            pesos congelados (sem ajuste fino)
          </text>
          <text x={1156} y={482} textAnchor="end" className="svg-nota" fill={cores.tinta3}>
            único componente treinado: a rede densa
          </text>
        </svg>
      </div>

      <div className="passos">
        {etapas.map((e, i) => (
          <button
            key={e.id}
            className="passo"
            aria-pressed={i === ativa}
            onClick={() => escolher(i)}
          >
            <span className="passo-num">{i + 1}</span>
            {e.titulo}
          </button>
        ))}
      </div>

      <div className="controles">
        <button
          className="botao"
          aria-pressed={tocando}
          onClick={() => setTocando((t) => !t)}
          disabled={semMovimento}
        >
          {tocando ? 'Pausar percurso' : 'Percorrer automaticamente'}
        </button>
        <span className="nota">
          {semMovimento
            ? 'Animações reduzidas conforme a preferência do sistema.'
            : 'Clique em uma etapa para fixá-la.'}
        </span>
      </div>

      <motion.div
        className="painel-passo"
        key={etapaAtiva.id}
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
      >
        <h3>
          {ativa + 1}. {etapaAtiva.titulo}
        </h3>
        <p className="resumo">{etapaAtiva.resumo}</p>
        <p className="detalhe">{etapaAtiva.detalhe}</p>
      </motion.div>
    </div>
  )
}

/* ------------------------------------------------------------ auxiliares */

function Cartao({ x, y, w, h, cor, opacidade, aceso, titulo, subtitulo, children }) {
  return (
    <motion.g animate={{ opacity: opacidade }} transition={{ duration: 0.5 }}>
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={12}
        fill={cores.superficie2}
        stroke={aceso ? cor : cores.grade}
        strokeWidth={aceso ? 1.6 : 1}
      />
      <text x={x + 14} y={y + 24} className="svg-rotulo" fill={cor}>
        {titulo}
      </text>
      <text x={x + w - 14} y={y + 24} textAnchor="end" className="svg-nota">
        {subtitulo}
      </text>
      {children}
    </motion.g>
  )
}

/** Caracteres da entrada, acendendo em sequência (ideia de tokenização). */
function Tokens({ x, y, cor, texto, semMovimento }) {
  const itens = texto.slice(0, 22).split('')
  return (
    <g>
      {itens.map((ch, i) =>
        semMovimento ? (
          <text key={i} x={x + i * 6.4} y={y} className="svg-token" fill={cores.tinta2}>
            {ch}
          </text>
        ) : (
          <motion.text
            key={i}
            x={x + i * 6.4} /* largura aproximada do monoespaçado em 11px */
            y={y}
            className="svg-token"
            fill={cor}
            animate={{ opacity: [0.35, 1, 0.35] }}
            transition={{ duration: 2.4, repeat: Infinity, delay: i * 0.07, ease: 'easeInOut' }}
          >
            {ch}
          </motion.text>
        )
      )}
      <text x={x} y={y + 22} className="svg-nota">
        …{texto.length} caracteres
      </text>
    </g>
  )
}

function Codificador({ x, y, cor, opacidade, aceso, info, camadasDesenhadas, semMovimento }) {
  const w = 180
  const h = 140
  const alturaBarra = 9
  const espaco = (h - 46 - camadasDesenhadas * alturaBarra) / (camadasDesenhadas - 1)
  return (
    <motion.g animate={{ opacity: opacidade }} transition={{ duration: 0.5 }}>
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={12}
        fill={cores.superficie2}
        stroke={aceso ? cor : cores.grade}
        strokeWidth={aceso ? 1.6 : 1}
      />
      <text x={x + 14} y={y + 24} className="svg-rotulo" fill={cor}>
        {info.nome}
      </text>
      <text x={x + w - 14} y={y + 24} textAnchor="end" className="svg-nota">
        {info.camadas} camadas
      </text>
      {Array.from({ length: camadasDesenhadas }, (_, i) => {
        const by = y + 36 + i * (alturaBarra + espaco)
        const largura = w - 28 - (i % 2) * 16
        return semMovimento ? (
          <rect
            key={i}
            x={x + 14}
            y={by}
            width={largura}
            height={alturaBarra}
            rx={4}
            fill={cor}
            opacity={0.45}
          />
        ) : (
          <motion.rect
            key={i}
            x={x + 14}
            y={by}
            width={largura}
            height={alturaBarra}
            rx={4}
            fill={cor}
            animate={{ opacity: [0.2, 0.9, 0.2] }}
            transition={{
              duration: 2.2,
              repeat: Infinity,
              delay: i * 0.16,
              ease: 'easeInOut',
            }}
          />
        )
      })}
      <text x={x + 14} y={y + h + 20} className="svg-nota">
        {info.parametros} parâmetros · {info.dim}d
      </text>
    </motion.g>
  )
}

/** Tokens virando um vetor único: a média ponderada pela máscara. */
function Agregacao({ x, y, cor, grad, dim, opacidade, aceso, semMovimento }) {
  const w = 160
  const h = 110
  const quadrados = 6
  return (
    <motion.g animate={{ opacity: opacidade }} transition={{ duration: 0.5 }}>
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={12}
        fill={cores.superficie2}
        stroke={aceso ? cor : cores.grade}
        strokeWidth={aceso ? 1.6 : 1}
      />
      <text x={x + 14} y={y + 24} className="svg-rotulo" fill={cor}>
        média
      </text>
      <text x={x + w - 14} y={y + 24} textAnchor="end" className="svg-nota">
        pela máscara
      </text>

      {Array.from({ length: quadrados }, (_, i) => {
        const inicio = x + 16
        const fim = x + w - 44
        return semMovimento ? (
          <rect
            key={i}
            x={inicio + (i * (fim - inicio)) / quadrados}
            y={y + 52}
            width={9}
            height={9}
            rx={2.5}
            fill={cor}
            opacity={0.5}
          />
        ) : (
          <motion.rect
            key={i}
            y={y + 52}
            width={9}
            height={9}
            rx={2.5}
            fill={cor}
            initial={{ x: inicio, opacity: 0 }}
            animate={{ x: [inicio, fim], opacity: [0, 0.95, 0] }}
            transition={{
              duration: 2.1,
              repeat: Infinity,
              delay: i * 0.3,
              ease: 'easeIn',
            }}
          />
        )
      })}

      <rect x={x + w - 34} y={y + 30} width={20} height={h - 44} rx={5} fill={grad} />
      <text x={x + w / 2} y={y + h + 20} textAnchor="middle" className="svg-nota">
        1 vetor de {dim} números
      </text>
    </motion.g>
  )
}
