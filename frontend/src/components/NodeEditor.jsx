import { useEffect, useState } from 'react';
import {
  SUM_TOLERANCE,
  combinations,
  completeRow,
  resolveParents,
  rowIsDistribution,
  rowSumsToOne,
  setCptCell,
  uniformCpt,
} from '../model/network.js';

function formatDelta(sum) {
  const delta = 1 - sum;
  if (rowSumsToOne(sum)) return '1.0000';
  if (delta > 0) return `falta ${delta.toFixed(4)}`;
  return `sobra ${Math.abs(delta).toFixed(4)}`;
}

function parseDraft(raw) {
  const text = String(raw).trim().replace(',', '.');
  if (text === '' || text === '.' || text === '-' || text.endsWith('.')) return null;
  const parsed = Number(text);
  if (!Number.isFinite(parsed) || parsed < 0) return null;
  return Math.round(parsed * 1e6) / 1e6;
}

function CptTable({ node, nodes, edges, onCpt }) {
  const parents = resolveParents(node.id, nodes, edges);
  const combos = combinations(parents);
  const width = node.data.states.length;
  const cpt = node.data.cpt;
  const [drafts, setDrafts] = useState(() => cpt.map((value) => String(value)));

  useEffect(() => {
    setDrafts((current) => {
      if (
        current.length === cpt.length &&
        current.every((item, index) => parseDraft(item) === cpt[index])
      ) {
        return current;
      }
      return cpt.map((value) => String(value));
    });
  }, [cpt]);

  function valueAt(index) {
    const parsed = parseDraft(drafts[index]);
    if (parsed !== null) return parsed;
    const stored = Number(cpt[index]);
    return Number.isFinite(stored) ? stored : Number.NaN;
  }

  function rowValues(row) {
    const values = [];
    for (let column = 0; column < width; column += 1) values.push(valueAt(row * width + column));
    return values;
  }

  function rowStatus(values) {
    if (values.some((value) => !Number.isFinite(value) || value < -SUM_TOLERANCE)) return 'inválida';
    const sum = values.reduce((total, value) => total + value, 0);
    return formatDelta(sum);
  }

  function commit(index, raw, revert) {
    const parsed = parseDraft(raw);
    if (parsed === null) {
      if (revert) setDrafts(cpt.map((value) => String(value)));
      return;
    }
    if (parsed === cpt[index]) return;
    const comboIndex = Math.floor(index / width);
    const stateIndex = index % width;
    onCpt(setCptCell(cpt, comboIndex, stateIndex, width, parsed));
  }

  const invalidRows = combos.filter((_, row) => !rowIsDistribution(rowValues(row), 0, width)).length;

  return (
    <section className="mt-4">
      <div className="mb-2 flex items-start justify-between gap-3">
        <div>
          <h3 className="text-xs font-medium tracking-wider text-zinc-400 uppercase">
            Tabla condicional
          </h3>
          <p className="mt-1 text-xs leading-relaxed text-zinc-500">
            {parents.length === 0
              ? 'Sin padres: una sola distribución sobre los estados del nodo.'
              : 'Cada fila es una combinación de padres y debe sumar 1.'}
          </p>
        </div>
        <div className="flex shrink-0 gap-1.5">
          <button
            type="button"
            className="btn"
            onClick={() => onCpt(uniformCpt(combos.length, width))}
          >
            Uniforme
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => {
              let next = cpt;
              for (let row = 0; row < combos.length; row += 1) next = completeRow(next, row, width);
              onCpt(next);
            }}
          >
            Completar
          </button>
        </div>
      </div>

      <p className={`mb-2 text-xs ${invalidRows ? 'text-red-600' : 'text-emerald-700'}`}>
        {invalidRows
          ? `${invalidRows} ${invalidRows === 1 ? 'fila inválida' : 'filas inválidas'}.`
          : 'Todas las filas suman 1.'}
      </p>

      <div className="max-h-80 overflow-auto rounded-md border border-zinc-200">
        <table className="w-full border-collapse text-left text-xs">
          <thead className="sticky top-0 bg-zinc-50 text-[10px] font-medium uppercase tracking-wider text-zinc-400">
            <tr>
              {parents.map((parent) => (
                <th key={parent.id} className="whitespace-nowrap px-2 py-2 font-medium">
                  {parent.id}
                </th>
              ))}
              {node.data.states.map((state) => (
                <th key={state} className="whitespace-nowrap px-2 py-2 font-medium">
                  P({state})
                </th>
              ))}
              <th className="px-2 py-2 font-medium">Σ</th>
            </tr>
          </thead>
          <tbody>
            {combos.map((combo, row) => {
              const values = rowValues(row);
              const valid = rowIsDistribution(values, 0, width);
              return (
                <tr key={combo.join('|') || 'prior'} className="border-t border-zinc-100">
                  {combo.map((state, axis) => (
                    <td key={`${parents[axis].id}-${state}`} className="px-2 py-1.5 text-zinc-700">
                      {state}
                    </td>
                  ))}
                  {node.data.states.map((state, stateIndex) => {
                    const index = row * width + stateIndex;
                    return (
                      <td key={state} className="px-2 py-1.5">
                        <input
                          className="cell-input"
                          inputMode="decimal"
                          aria-label={`P(${node.id} = ${state}${
                            combo.length
                              ? ` | ${parents.map((parent, axis) => `${parent.id}=${combo[axis]}`).join(', ')}`
                              : ''
                          })`}
                          value={drafts[index] ?? ''}
                          onChange={(event) => {
                            const value = event.target.value;
                            setDrafts((current) => current.map((item, itemIndex) => (itemIndex === index ? value : item)));
                            commit(index, value, false);
                          }}
                          onBlur={(event) => commit(index, event.target.value, true)}
                          onFocus={(event) => event.target.select()}
                        />
                      </td>
                    );
                  })}
                  <td className={`px-2 py-1.5 font-mono ${valid ? 'text-emerald-700' : 'text-red-600'}`}>
                    {rowStatus(values)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function NodeEditor({ node, nodes, edges, onApply, onCpt, onDelete }) {
  const [name, setName] = useState(node.id);
  const [states, setStates] = useState(() => [...node.data.states]);
  const parents = resolveParents(node.id, nodes, edges);
  const children = edges.filter((edge) => edge.source === node.id).map((edge) => edge.target);

  useEffect(() => {
    setName(node.id);
    setStates([...node.data.states]);
  }, [node.id, node.data.states]);

  return (
    <form
      className="px-4 py-3"
      onSubmit={(event) => {
        event.preventDefault();
        onApply({ name, states });
      }}
    >
      <label className="block text-xs font-medium tracking-wider text-zinc-400 uppercase">
        Nombre
        <input className="field mt-1.5" value={name} onChange={(event) => setName(event.target.value)} autoComplete="off" />
      </label>

      <div className="mt-3">
        <div className="mb-1.5 flex items-center justify-between">
          <p className="text-xs font-medium tracking-wider text-zinc-400 uppercase">Estados</p>
          <button
            type="button"
            className="btn"
            onClick={() => setStates((current) => [...current, ''])}
          >
            Agregar
          </button>
        </div>
        <div className="space-y-1.5">
          {states.map((state, index) => (
            <div key={`${node.id}-state-${index}`} className="flex gap-2">
              <input
                className="field"
                value={state}
                aria-label={`Estado ${index + 1}`}
                onChange={(event) => {
                  const value = event.target.value;
                  setStates((current) => current.map((item, itemIndex) => (itemIndex === index ? value : item)));
                }}
              />
              <button
                type="button"
                className="btn"
                disabled={states.length === 1}
                onClick={() => setStates((current) => current.filter((_, itemIndex) => itemIndex !== index))}
              >
                Quitar
              </button>
            </div>
          ))}
        </div>
        <p className="mt-2 text-xs leading-relaxed text-zinc-500">
          Cambiar los estados reinicia la CPT de este nodo y la de sus hijos.
        </p>
      </div>

      <div className="mt-3 flex gap-2">
        <button type="submit" className="btn btn-accent">
          Aplicar nodo
        </button>
        <button type="button" className="btn btn-danger" onClick={() => onDelete(node.id)}>
          Eliminar
        </button>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
        <div>
          <p className="text-xs font-medium tracking-wider text-zinc-400 uppercase">Padres</p>
          <p className="mt-1 text-zinc-800">{parents.length ? parents.map((parent) => parent.id).join(', ') : 'Ninguno'}</p>
        </div>
        <div>
          <p className="text-xs font-medium tracking-wider text-zinc-400 uppercase">Hijos</p>
          <p className="mt-1 text-zinc-800">{children.length ? children.join(', ') : 'Ninguno'}</p>
        </div>
      </div>

      <CptTable node={node} nodes={nodes} edges={edges} onCpt={onCpt} />
    </form>
  );
}
