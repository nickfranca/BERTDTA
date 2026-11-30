/**
 * Balão de informação dos gráficos. Posicionado em pixels dentro do
 * contêiner do gráfico (que precisa ter position: relative).
 */
export default function Dica({ dica }) {
  if (!dica) return null
  return (
    <div className="dica" style={{ left: dica.x, top: dica.y }}>
      {dica.linhas.map((l, i) => (
        <div key={i}>
          {l.rotulo ? <span style={{ color: 'var(--tinta-2)' }}>{l.rotulo} </span> : null}
          <b style={l.cor ? { color: l.cor } : undefined}>{l.valor}</b>
        </div>
      ))}
    </div>
  )
}

export function num(v, casas = 4) {
  return v.toFixed(casas).replace('.', ',')
}
