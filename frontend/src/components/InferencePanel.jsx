import { useEffect, useRef } from 'react';

function formatProbability(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return value.toFixed(4);
}

function formatQuery(queryVars, evidence) {
  if (queryVars.length === 0) return 'Elige al menos una variable de consulta.';
  const left = queryVars.join(', ');
  const observed = Object.entries(evidence);
  if (observed.length === 0) return `P(${left})`;
  const right = observed.map(([name, state]) => `${name} = ${state}`).join(', ');
  return `P(${left} | ${right})`;
}

function flattenFactor(values) {
  if (typeof values === 'number' && Number.isFinite(values)) return [values];
  if (!Array.isArray(values)) return [];
  const flat = [];
  const walk = (node) => {
    if (Array.isArray(node)) node.forEach(walk);
    else flat.push(node);
  };
  walk(values);
  return flat;
}

function factorCells(variables, states, values) {
  const flat = flattenFactor(values);
  if (!variables?.length) return [{ label: 'Factor constante', value: flat[0] }];
  const axes = variables.map((name) => states?.[name] || []);
  let combos = [[]];
  for (const axis of axes) {
    const next = [];
    for (const combo of combos) {
      for (const state of axis) next.push([...combo, state]);
    }
    combos = next;
  }
  return combos.map((combo, index) => ({
    label: variables.map((name, axis) => `${name} = ${combo[axis]}`).join(', '),
    value: flat[index],
  }));
}

function Distribution({ distribution }) {
  const max = Math.max(...distribution.cells.map((cell) => cell.probability), 0);
  return (
    <div className="space-y-2">
      {distribution.cells.map((cell) => {
        const label = distribution.variables
          .map((name) => `${name} = ${cell.assignment[name]}`)
          .join(', ');
        const width = max > 0 ? Math.max(0, Math.min(100, (cell.probability / max) * 100)) : 0;
        return (
          <div key={label}>
            <div className="mb-1 flex items-baseline justify-between gap-3 text-xs">
              <span className="text-zinc-700">{label}</span>
              <span className="font-mono text-zinc-900" title={String(cell.probability)}>
                {formatProbability(cell.probability)}
              </span>
            </div>
            <div className="h-1 overflow-hidden rounded-sm bg-zinc-100">
              <div className="h-full rounded-sm bg-zinc-900" style={{ width: `${width}%` }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

function StepLog({ steps }) {
  if (!steps.length) {
    return <p className="text-xs text-zinc-500">No se eliminó ninguna variable oculta.</p>;
  }
  return (
    <div className="space-y-2">
      {steps.map((step, index) => {
        let cells = [];
        let failed = false;
        try {
          cells = factorCells(step.output_variables, step.output_states, step.output_values);
          if (cells.some((cell) => typeof cell.value !== 'number')) failed = true;
        } catch {
          failed = true;
        }
        return (
          <details key={`${step.variable}-${index}`} open={index === 0} className="rounded-md border border-zinc-200 bg-white">
            <summary className="cursor-pointer px-3 py-1.5 text-sm text-zinc-800">
              <span className="font-mono text-[11px] text-zinc-400">{index + 1}</span>
              <span className="ml-2">Eliminar {step.variable}</span>
            </summary>
            <div className="space-y-2 border-t border-zinc-100 px-3 py-2 text-xs">
              <p className="text-zinc-500">
                Entran:{' '}
                {step.input_scopes.length
                  ? step.input_scopes.map((scope) => `{${scope.join(', ')}}`).join(' × ')
                  : 'sin factores'}
              </p>
              <p className="text-zinc-500">
                Sale: {step.output_variables.length ? step.output_variables.join(', ') : 'constante'}
              </p>
              {failed ? (
                <pre className="overflow-auto font-mono text-[11px] text-zinc-700">
                  {JSON.stringify(step.output_values, null, 2)}
                </pre>
              ) : (
                <ul className="max-h-36 space-y-1 overflow-auto font-mono text-[11px]">
                  {cells.map((cell) => (
                    <li key={cell.label} className="flex justify-between gap-3">
                      <span className="text-zinc-700">{cell.label}</span>
                      <span className="text-zinc-900">{formatProbability(cell.value)}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </details>
        );
      })}
    </div>
  );
}

export default function InferencePanel({
  nodes,
  queryVars,
  evidence,
  onToggleQuery,
  onEvidence,
  onRun,
  pending,
  result,
  stale,
  queryMismatch,
}) {
  const resultRef = useRef(null);

  useEffect(() => {
    if (result) resultRef.current?.scrollIntoView({ block: 'nearest' });
  }, [result]);

  return (
    <div className="space-y-4 px-4 py-3">
      <section>
        <h3 className="text-xs font-medium tracking-wider text-zinc-400 uppercase">
          Variables de consulta
        </h3>
        <p className="mt-1 text-xs leading-relaxed text-zinc-500">
          El orden en que las marques es el orden de los ejes de la distribución.
        </p>
        {nodes.length === 0 ? (
          <p className="mt-3 text-sm text-zinc-500">Agrega variables en el lienzo.</p>
        ) : (
          <div className="mt-3 flex flex-wrap gap-2">
            {nodes.map((node) => {
              const active = queryVars.includes(node.id);
              return (
                <button
                  key={node.id}
                  type="button"
                  className={active ? 'btn btn-accent' : 'btn'}
                  aria-pressed={active}
                  onClick={() => onToggleQuery(node.id)}
                >
                  {node.id}
                </button>
              );
            })}
          </div>
        )}
      </section>

      <section>
        <h3 className="text-xs font-medium tracking-wider text-zinc-400 uppercase">Evidencia</h3>
        <div className="mt-3 space-y-2">
          {nodes.map((node) => {
            const inQuery = queryVars.includes(node.id);
            return (
              <label key={node.id} className="grid grid-cols-[minmax(0,1fr)_9.5rem] items-center gap-2 text-sm">
                <span className="truncate" title={node.id}>
                  {node.id}
                </span>
                <select
                  className="field"
                  disabled={inQuery}
                  value={inQuery ? '' : (evidence[node.id] ?? '')}
                  onChange={(event) => onEvidence(node.id, event.target.value)}
                >
                  <option value="">{inQuery ? 'En la consulta' : 'Sin evidencia'}</option>
                  {node.data.states.map((state) => (
                    <option key={state} value={state}>
                      {state}
                    </option>
                  ))}
                </select>
              </label>
            );
          })}
        </div>
      </section>

      <div>
        <p className="mb-2 font-mono text-xs text-zinc-500">{formatQuery(queryVars, evidence)}</p>
        <button type="button" className="btn btn-accent w-full" disabled={pending || queryVars.length === 0} onClick={onRun}>
          {pending ? 'Calculando…' : 'Ejecutar inferencia'}
        </button>
      </div>

      {result && (
        <section ref={resultRef} className="space-y-4 border-t border-zinc-200 pt-4">
          {(stale || queryMismatch) && (
            <p className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-800">
              {stale
                ? 'La red cambió después de este resultado.'
                : 'Los selectores ya no coinciden con la consulta que produjo este resultado.'}
            </p>
          )}
          <div>
            <h3 className="text-xs font-medium tracking-wider text-zinc-400 uppercase">
              Distribución normalizada
            </h3>
            <p className="mt-1 font-mono text-xs text-zinc-700">
              {formatQuery(result.queryVars, result.evidence)}
            </p>
            <div className="mt-3">
              <Distribution distribution={result.response.distribution} />
            </div>
          </div>

          <div>
            <h3 className="text-xs font-medium tracking-wider text-zinc-400 uppercase">
              Orden de eliminación
            </h3>
            {result.response.elimination_order.length === 0 ? (
              <p className="mt-2 text-xs text-zinc-500">No hubo variables ocultas.</p>
            ) : (
              <ol className="mt-2 flex flex-wrap items-center gap-1.5">
                {result.response.elimination_order.map((name, index) => (
                  <li key={`${name}-${index}`} className="flex items-center gap-1.5">
                    {index > 0 && <span className="text-zinc-300">→</span>}
                    <span className="rounded-sm border border-zinc-200 bg-zinc-50 px-1.5 py-0.5 font-mono text-[11px] text-zinc-700">
                      {name}
                    </span>
                  </li>
                ))}
              </ol>
            )}
          </div>

          <div>
            <h3 className="mb-2 text-xs font-medium tracking-wider text-zinc-400 uppercase">
              Bitácora
            </h3>
            <StepLog steps={result.response.steps} />
          </div>
        </section>
      )}
    </div>
  );
}
