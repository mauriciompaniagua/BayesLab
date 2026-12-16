import { useState } from 'react';
import { explainError, solveHmm } from '../api/client.js';

// Los ejemplos son copias de data/test_hmm/*.json.
const EJEMPLOS = {
  'Clima y paraguas (decodificación)': {
    tipo: 'decodificacion',
    modelo: { estados: ['Lluvioso', 'Soleado'], observaciones: ['Paraguas', 'Sin'], pi: [0.6, 0.4], A: [[0.7, 0.3], [0.4, 0.6]], B: [[0.9, 0.1], [0.2, 0.8]] },
    secuencias: [['Paraguas', 'Paraguas', 'Sin', 'Sin', 'Paraguas']],
  },
  '3 estados (evaluación)': {
    tipo: 'evaluacion',
    modelo: { estados: ['a', 'b', 'c'], observaciones: ['x', 'y', 'z'], pi: [0.5, 0.3, 0.2], A: [[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6]], B: [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]] },
    secuencias: [['x', 'y', 'z', 'x'], ['z', 'z', 'y', 'x', 'y']],
  },
  'Clima (aprendizaje)': {
    tipo: 'aprendizaje',
    modelo: { estados: ['Lluvioso', 'Soleado'], observaciones: ['Paraguas', 'Sin'], pi: [0.5, 0.5], A: [[0.6, 0.4], [0.5, 0.5]], B: [[0.6, 0.4], [0.4, 0.6]] },
    secuencias: [['Paraguas', 'Paraguas', 'Sin', 'Sin', 'Sin', 'Paraguas', 'Paraguas', 'Sin'], ['Sin', 'Sin', 'Paraguas', 'Paraguas', 'Paraguas', 'Sin']],
  },
};

const TIPOS = [
  ['evaluacion', 'Evaluación (Forward)'],
  ['decodificacion', 'Decodificación (Viterbi)'],
  ['aprendizaje', 'Aprendizaje (Baum-Welch)'],
];

const fmt = (x) => (typeof x === 'number' ? x.toPrecision(6) : String(x));
const matriz = (m) => m.map((fila) => fila.map((v) => Number(v.toFixed(6)).toString()).join('  ')).join('\n');

export default function HmmPanel() {
  const primero = Object.keys(EJEMPLOS)[0];
  const [tipo, setTipo] = useState(EJEMPLOS[primero].tipo);
  const [modeloTxt, setModeloTxt] = useState(JSON.stringify(EJEMPLOS[primero].modelo, null, 2));
  const [seqTxt, setSeqTxt] = useState(EJEMPLOS[primero].secuencias.map((s) => s.join(' ')).join('\n'));
  const [resultado, setResultado] = useState(null);
  const [error, setError] = useState(null);
  const [pendiente, setPendiente] = useState(false);
  const [semilla, setSemilla] = useState('');

  const cargar = (nombre) => {
    const e = EJEMPLOS[nombre];
    if (!e) return;
    setTipo(e.tipo);
    setModeloTxt(JSON.stringify(e.modelo, null, 2));
    setSeqTxt(e.secuencias.map((s) => s.join(' ')).join('\n'));
    setResultado(null);
    setError(null);
    setSemilla('');
  };

  const resolver = async () => {
    setError(null);
    setResultado(null);
    let modelo;
    try {
      modelo = JSON.parse(modeloTxt);
    } catch (e) {
      setError(`El JSON del modelo no es válido: ${e.message}`);
      return;
    }
    const secuencias = seqTxt.split('\n').map((l) => l.trim().split(/\s+/).filter(Boolean)).filter((s) => s.length);
    const cuerpo = { tipo, modelo, secuencias };
    const texto = semilla.trim();
    if (tipo === 'aprendizaje' && texto !== '') {
      if (!/^\d+$/.test(texto) || Number(texto) > 2 ** 32 - 1) {
        setError('La semilla debe ser un entero entre 0 y 4294967295.');
        return;
      }
      cuerpo.semilla = Number(texto);
    }
    setPendiente(true);
    try {
      setResultado(await solveHmm(cuerpo));
    } catch (e) {
      setError(explainError(e));
    } finally {
      setPendiente(false);
    }
  };

  return (
    <div className="mx-auto flex h-full max-w-5xl min-h-0 gap-4 overflow-y-auto p-4">
      <section className="flex w-1/2 min-w-0 flex-col gap-3">
        <div className="flex gap-2">
          <select aria-label="Tipo de problema HMM" className="h-7 flex-1 rounded-md border border-zinc-200 bg-white px-1.5 text-xs" value={tipo} onChange={(e) => setTipo(e.target.value)}>
            {TIPOS.map(([v, l]) => (<option key={v} value={v}>{l}</option>))}
          </select>
          <select aria-label="Cargar ejemplo" className="h-7 flex-1 rounded-md border border-zinc-200 bg-white px-1.5 text-xs" value="" onChange={(e) => cargar(e.target.value)}>
            <option value="">Cargar ejemplo…</option>
            {Object.keys(EJEMPLOS).map((n) => (<option key={n} value={n}>{n}</option>))}
          </select>
        </div>
        <label className="text-xs font-medium text-zinc-500">Modelo (JSON: estados, observaciones, pi, A, B)</label>
        <textarea aria-label="Modelo HMM" className="h-64 rounded-md border border-zinc-200 p-2 font-mono text-xs" value={modeloTxt} onChange={(e) => setModeloTxt(e.target.value)} spellCheck={false} />
        <label className="text-xs font-medium text-zinc-500">Secuencia(s): una por línea, símbolos separados por espacios</label>
        <textarea aria-label="Secuencias" className="h-24 rounded-md border border-zinc-200 p-2 font-mono text-xs" value={seqTxt} onChange={(e) => setSeqTxt(e.target.value)} spellCheck={false} />
        {tipo === 'aprendizaje' && (
          <label className="flex items-center gap-2 text-xs font-medium text-zinc-500">
            Semilla (opcional)
            <input aria-label="Semilla" inputMode="numeric" placeholder="entero, p. ej. 7" className="h-7 w-40 rounded-md border border-zinc-200 px-1.5 font-mono text-xs font-normal text-zinc-700" value={semilla} onChange={(e) => setSemilla(e.target.value)} />
          </label>
        )}
        <button type="button" className="btn btn-accent" onClick={resolver} disabled={pendiente}>
          {pendiente ? 'Resolviendo…' : 'Resolver'}
        </button>
      </section>

      <section className="w-1/2 min-w-0 space-y-3 text-sm">
        {error && <p role="alert" className="rounded-md border border-red-200 bg-red-50 p-2 text-xs text-red-800">{error}</p>}
        {!error && !resultado && <p className="text-xs text-zinc-500">Elige el tipo de problema y pulsa Resolver.</p>}
        {resultado && (
          <>
            <div className="rounded-md border border-emerald-200 bg-emerald-50 p-2 text-xs text-emerald-900">
              <p><strong>Algoritmo:</strong> {resultado.algoritmo}</p>
              <p className="mt-1">{resultado.explicacion}</p>
            </div>
            {resultado.aviso && (
              <p role="status" className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-800">{resultado.aviso}</p>
            )}
            {resultado.tipo === 'evaluacion' && resultado.resultados.map((r, i) => (
              <div key={i} className="rounded-md border border-zinc-200 p-2 font-mono text-xs">
                <p className="text-zinc-500">{r.secuencia.join(' ')}</p>
                <p>log P(O|λ) = {r.log_verosimilitud === null ? '−∞' : fmt(r.log_verosimilitud)}</p>
                <p>P(O|λ) = {r.probabilidad === 0 ? '0' : fmt(r.probabilidad)}</p>
              </div>
            ))}
            {resultado.tipo === 'decodificacion' && resultado.resultados.map((r, i) => (
              <div key={i} className="rounded-md border border-zinc-200 p-2 font-mono text-xs">
                <p className="text-zinc-500">{r.secuencia.join(' ')}</p>
                {r.estados === null ? (
                  <p>Probabilidad cero: no existe ninguna trayectoria de estados que produzca esta secuencia.</p>
                ) : (
                  <>
                    <p>{r.estados.join(' → ')}</p>
                    <p>log P = {r.log_probabilidad === null ? '−∞' : fmt(r.log_probabilidad)}</p>
                  </>
                )}
              </div>
            ))}
            {resultado.tipo === 'aprendizaje' && (
              <div className="rounded-md border border-zinc-200 p-2 font-mono text-xs">
                <p>Iteraciones: {resultado.iteraciones}</p>
                <p>log-verosimilitud: {fmt(resultado.historial[0])} → {fmt(resultado.historial[resultado.historial.length - 1])}</p>
                <p className="mt-2 text-zinc-500">pi</p><pre>{resultado.modelo.pi.map((v) => v.toFixed(6)).join('  ')}</pre>
                <p className="mt-2 text-zinc-500">A</p><pre>{matriz(resultado.modelo.A)}</pre>
                <p className="mt-2 text-zinc-500">B</p><pre>{matriz(resultado.modelo.B)}</pre>
              </div>
            )}
          </>
        )}
      </section>
    </div>
  );
}
