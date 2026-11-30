/**
 * Paleta única do site (modo escuro), nos mesmos valores usados no CSS.
 * Os componentes que desenham em <canvas> não leem CSS, por isso as cores
 * ficam aqui em um lugar só.
 */
export const cores = {
  superficie: '#1a1a19',
  superficie2: '#232322',
  grade: '#3a3a37',
  tinta: '#f0efec',
  tinta2: '#c3c2b7',
  tinta3: '#8f8e84',

  farmaco: '#3987e5', // azul — slot categórico 1
  proteina: '#d95926', // laranja — slot 2
  fusao: '#9085e9', // violeta — slot 7
  saida: '#199e70', // aqua — slot 3
  alerta: '#c98500', // amarelo — slot 4
  vermelho: '#e66767', // slot 8

  // rampa sequencial azul (clara → escura), para magnitude contínua
  rampa: ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'],
}

/**
 * Cor por conjunto de dados, usada em todos os gráficos.
 * Azul × âmbar: par validado para visão normal (ΔE 30,7) e para as três
 * formas de daltonismo (pior caso ΔE 27,4) sobre a superfície escura.
 */
export const corConjunto = { davis: cores.farmaco, kiba: cores.alerta }

/** Interpola a rampa sequencial em t ∈ [0, 1]. */
export function corSequencial(t) {
  const r = cores.rampa
  const x = Math.max(0, Math.min(1, t)) * (r.length - 1)
  const i = Math.floor(x)
  const f = x - i
  if (i >= r.length - 1) return r[r.length - 1]
  return mistura(r[i], r[i + 1], f)
}

function mistura(a, b, f) {
  const pa = hexParaRgb(a)
  const pb = hexParaRgb(b)
  const c = pa.map((v, i) => Math.round(v + (pb[i] - v) * f))
  return `rgb(${c[0]}, ${c[1]}, ${c[2]})`
}

function hexParaRgb(hex) {
  const h = hex.replace('#', '')
  return [
    parseInt(h.slice(0, 2), 16),
    parseInt(h.slice(2, 4), 16),
    parseInt(h.slice(4, 6), 16),
  ]
}
