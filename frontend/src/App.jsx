import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { applyEdgeChanges, applyNodeChanges, ReactFlowProvider, useReactFlow } from '@xyflow/react';
import { downloadJson, explainError, inferNetwork, saveNetwork, validateNetwork } from './api/client.js';
import GraphCanvas from './components/GraphCanvas.jsx';
import InferencePanel from './components/InferencePanel.jsx';
import NodeEditor from './components/NodeEditor.jsx';
import HmmPanel from './components/HmmPanel.jsx';
import {
  MAX_NODES,
  addDependency,
  applyNodeProfile,
  blankNetwork,
  cptIssues,
  createNode,
  EXAMPLE_CATALOG,
  exampleNetwork,
  hasCycle,
  importDocument,
  removeEdges,
  removeNodes,
  toPayload,
} from './model/network.js';

const NOTICE_STYLE = {
  ok: 'border-emerald-200 bg-emerald-50 text-emerald-800',
  error: 'border-red-200 bg-red-50 text-red-800',
  info: 'border-zinc-200 bg-zinc-100 text-zinc-700',
};

function Logo() {
  return (
    <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true">
      <rect width="22" height="22" rx="3" fill="#18181b" />
      <circle cx="5.5" cy="5.5" r="1.7" fill="#fafafa" />
      <circle cx="16.5" cy="11" r="1.7" fill="#a1a1aa" />
      <circle cx="6.5" cy="16.5" r="1.7" fill="#fafafa" />
      <path d="M7.2 6.4 L14.6 10.2 M8 15.4 L14.6 12" stroke="#fafafa" strokeWidth="1" />
    </svg>
  );
}

function queriesMatch(result, queryVars, evidence) {
  if (!result) return true;
  if (result.queryVars.length !== queryVars.length) return false;
  if (result.queryVars.some((id, index) => id !== queryVars[index])) return false;
  const saved = Object.keys(result.evidence).sort();
  const current = Object.keys(evidence).sort();
  if (saved.length !== current.length || saved.some((key, index) => key !== current[index])) return false;
  return saved.every((key) => result.evidence[key] === evidence[key]);
}

function Studio() {
  const { fitView, screenToFlowPosition } = useReactFlow();
  const [graph, setGraph] = useState(exampleNetwork);
  const [exampleId, setExampleId] = useState(EXAMPLE_CATALOG[0].id);
  const [tab, setTab] = useState('node');
  const [queryVars, setQueryVars] = useState([]);
  const [evidence, setEvidence] = useState({});
  const [result, setResult] = useState(null);
  const [resultRevision, setResultRevision] = useState(null);
  const [revision, setRevision] = useState(0);
  const [notice, setNotice] = useState(null);
  const [pending, setPending] = useState(null);
  const [fitToken, setFitToken] = useState(0);
  const fileRef = useRef(null);
  const graphRef = useRef(graph);
  const revisionRef = useRef(0);
  graphRef.current = graph;

  const { nodes, edges } = graph;
  const selected = nodes.find((node) => node.selected) ?? null;

  const notify = useCallback((kind, text) => {
    setNotice({ id: crypto.randomUUID(), kind, text });
  }, []);

  const bump = useCallback(() => {
    revisionRef.current += 1;
    setRevision(revisionRef.current);
  }, []);

  useEffect(() => {
    if (fitToken === 0) return undefined;
    const handle = window.setTimeout(() => fitView({ padding: 0.28, duration: 350 }), 40);
    return () => window.clearTimeout(handle);
  }, [fitToken, fitView]);

  useEffect(() => {
    const ids = new Set(nodes.map((node) => node.id));
    setQueryVars((current) => {
      const next = current.filter((id) => ids.has(id));
      return next.length === current.length ? current : next;
    });
    setEvidence((current) => {
      let changed = false;
      const next = {};
      for (const [key, value] of Object.entries(current)) {
        const node = nodes.find((item) => item.id === key);
        if (node && node.data.states.includes(value)) next[key] = value;
        else changed = true;
      }
      return changed ? next : current;
    });
  }, [nodes]);

  const issues = useMemo(() => cptIssues(nodes, edges), [nodes, edges]);
  const cyclic = useMemo(() => hasCycle(nodes, edges), [nodes, edges]);
  const invalidIds = useMemo(() => new Set(issues.map((issue) => issue.nodeId)), [issues]);
  const flowNodes = useMemo(
    () =>
      nodes.map((node) => ({
        ...node,
        data: {
          ...node.data,
          parentCount: edges.filter((edge) => edge.target === node.id).length,
          valid: !invalidIds.has(node.id),
        },
      })),
    [nodes, edges, invalidIds],
  );

  const onNodesChange = useCallback(
    (changes) => {
      const removeIds = changes.filter((change) => change.type === 'remove').map((change) => change.id);
      const visual = changes.filter((change) => change.type !== 'remove');
      if (removeIds.length) {
        const preview = removeNodes(graphRef.current.nodes, graphRef.current.edges, removeIds);
        setGraph((current) => {
          const next = removeNodes(current.nodes, current.edges, removeIds);
          return {
            nodes: visual.length ? applyNodeChanges(visual, next.nodes) : next.nodes,
            edges: next.edges,
          };
        });
        bump();
        if (preview.affected.length) {
          notify(
            'info',
            `La CPT de ${preview.affected.join(', ')} volvió a ser uniforme porque cambiaron sus padres.`,
          );
        }
        return;
      }
      if (visual.length) {
        setGraph((current) => ({
          nodes: applyNodeChanges(visual, current.nodes),
          edges: current.edges,
        }));
      }
    },
    [bump, notify],
  );

  const onEdgesChange = useCallback(
    (changes) => {
      const removeIds = changes.filter((change) => change.type === 'remove').map((change) => change.id);
      const visual = changes.filter((change) => change.type !== 'remove');
      if (removeIds.length) {
        const preview = removeEdges(graphRef.current.nodes, graphRef.current.edges, removeIds);
        setGraph((current) => {
          const next = removeEdges(current.nodes, current.edges, removeIds);
          return {
            nodes: next.nodes,
            edges: visual.length ? applyEdgeChanges(visual, next.edges) : next.edges,
          };
        });
        if (preview.affected.length) {
          bump();
          notify(
            'info',
            `La CPT de ${preview.affected.join(', ')} volvió a ser uniforme porque cambiaron sus padres.`,
          );
        }
        return;
      }
      if (visual.length) {
        setGraph((current) => ({
          nodes: current.nodes,
          edges: applyEdgeChanges(visual, current.edges),
        }));
      }
    },
    [bump, notify],
  );

  const onConnect = useCallback(
    (connection) => {
      const source = connection.source;
      const target = connection.target;
      if (!source || !target) return;
      try {
        addDependency(graphRef.current.nodes, graphRef.current.edges, source, target);
      } catch (error) {
        notify('error', error.message);
        return;
      }
      setGraph((current) => {
        try {
          return addDependency(current.nodes, current.edges, source, target);
        } catch {
          return current;
        }
      });
      bump();
      notify(
        'info',
        `Dependencia ${source} → ${target}. La CPT de ${target} quedó uniforme porque cambiaron sus padres.`,
      );
    },
    [bump, notify],
  );

  function selectNode(id) {
    setGraph((current) => ({
      nodes: current.nodes.map((node) => ({ ...node, selected: node.id === id })),
      edges: current.edges,
    }));
    setTab('node');
  }

  function handleAdd() {
    try {
      const pane = document.querySelector('.react-flow');
      let position;
      if (pane) {
        const rect = pane.getBoundingClientRect();
        const center = screenToFlowPosition({
          x: rect.left + rect.width / 2,
          y: rect.top + rect.height / 2,
        });
        const shift = graphRef.current.nodes.length % 4;
        position = { x: center.x - 94 + shift * 28, y: center.y - 36 + shift * 22 };
      }
      const node = createNode(graphRef.current.nodes, position);
      setGraph((current) => {
        if (current.nodes.some((item) => item.id === node.id) || current.nodes.length >= MAX_NODES) {
          return current;
        }
        return {
          nodes: [...current.nodes.map((item) => ({ ...item, selected: false })), node],
          edges: current.edges,
        };
      });
      setTab('node');
      bump();
    } catch (error) {
      notify('error', error.message);
    }
  }

  function handleApply(profile) {
    if (!selected) return;
    try {
      const next = applyNodeProfile(nodes, edges, selected.id, profile);
      const previousId = selected.id;
      setGraph({ nodes: next.nodes, edges: next.edges });
      if (next.renamed) {
        setQueryVars((current) => current.map((id) => (id === previousId ? next.id : id)));
        setEvidence((current) => {
          if (!(previousId in current)) return current;
          const copy = { ...current, [next.id]: current[previousId] };
          delete copy[previousId];
          return copy;
        });
      }
      if (next.renamed || next.statesChanged) bump();
      if (next.statesChanged) {
        notify('info', 'Los estados cambiaron. Las CPT de este nodo y de sus hijos volvieron a ser uniformes.');
      }
    } catch (error) {
      notify('error', error.message);
    }
  }

  function handleCpt(cpt) {
    if (!selected) return;
    const id = selected.id;
    setGraph((current) => ({
      nodes: current.nodes.map((node) =>
        node.id === id ? { ...node, data: { states: node.data.states, cpt } } : node,
      ),
      edges: current.edges,
    }));
    bump();
  }

  function handleDelete(id) {
    const next = removeNodes(nodes, edges, [id]);
    setGraph({ nodes: next.nodes, edges: next.edges });
    bump();
    if (next.affected.length) {
      notify('info', `La CPT de ${next.affected.join(', ')} volvió a ser uniforme porque cambiaron sus padres.`);
    }
  }

  function replaceGraph(next, text, kind = 'ok') {
    setGraph(next);
    setQueryVars([]);
    setEvidence({});
    setResult(null);
    bump();
    setFitToken((value) => value + 1);
    if (text) notify(kind, text);
  }

  function handleBlank() {
    if (nodes.length > 0 && !window.confirm('La red actual se reemplazará.')) return;
    replaceGraph(blankNetwork(), 'Lienzo vacío. Agrega entre 3 y 10 nodos para validar la red.', 'info');
  }

  function handleExample() {
    const spec = EXAMPLE_CATALOG.find((item) => item.id === exampleId) ?? EXAMPLE_CATALOG[0];
    if (nodes.length > 0 && !window.confirm(`La red actual se reemplazará por el ejemplo «${spec.shortLabel}».`)) {
      return;
    }
    replaceGraph(exampleNetwork(spec.id), `Ejemplo cargado: ${spec.label}.`);
  }

  async function handleFile(file) {
    try {
      let doc;
      try {
        doc = JSON.parse(await file.text());
      } catch {
        throw new Error('El archivo no contiene JSON válido.');
      }
      const imported = importDocument(doc);
      const cyclicFile = hasCycle(imported.nodes, imported.edges);
      const kind = imported.warnings.length || cyclicFile ? 'info' : 'ok';
      const cycleNote = cyclicFile ? ' El grafo tiene un ciclo: la validación del servidor lo rechazará.' : '';
      const warnNote = imported.warnings.length ? ` ${imported.warnings.join(' ')}` : '';
      replaceGraph(
        { nodes: imported.nodes, edges: imported.edges },
        `Se cargó ${file.name} (${imported.nodes.length} nodos, ${imported.edges.length} aristas).${cycleNote}${warnNote}`,
        kind,
      );
    } catch (error) {
      notify('error', error.message);
    }
  }

  async function handleValidate() {
    setPending('validate');
    try {
      const data = await validateNetwork(toPayload(nodes, edges));
      notify('ok', data.message);
    } catch (error) {
      notify('error', explainError(error));
    } finally {
      setPending(null);
    }
  }

  async function handleSave() {
    setPending('save');
    try {
      const data = await saveNetwork(toPayload(nodes, edges));
      if (typeof data.network_json === 'string') downloadJson(data.filename, data.network_json);
      notify('ok', `Red guardada como ${data.filename}. El JSON también se descargó.`);
    } catch (error) {
      notify('error', explainError(error));
    } finally {
      setPending(null);
    }
  }

  async function handleInfer() {
    if (queryVars.length === 0) {
      notify('error', 'Elige al menos una variable de consulta.');
      return;
    }
    const revisionAtRequest = revisionRef.current;
    const sentQuery = [...queryVars];
    const sentEvidence = { ...evidence };
    setPending('infer');
    try {
      const data = await inferNetwork(toPayload(nodes, edges), {
        query_variables: sentQuery,
        evidence: sentEvidence,
      });
      setResult({ response: data, queryVars: sentQuery, evidence: sentEvidence });
      setResultRevision(revisionAtRequest);
      setTab('infer');
      notify('ok', 'Inferencia lista. La distribución está normalizada.');
    } catch (error) {
      notify('error', explainError(error));
    } finally {
      setPending(null);
    }
  }

  const busy = pending !== null;

  return (
    <div className="flex h-full min-h-0 flex-col bg-zinc-50 text-zinc-900">
      <header className="flex h-11 shrink-0 items-center gap-3 border-b border-zinc-200 bg-white px-3">
        <Logo />
        <div className="min-w-0">
          <p className="text-sm font-medium tracking-tight text-zinc-900">BayesLab</p>
          <p className="truncate text-[11px] text-zinc-400">Inferencia por eliminación de variables</p>
        </div>
        <div className="ml-auto flex items-center gap-1.5">
          <button type="button" className="btn" onClick={handleBlank} disabled={busy}>
            Nueva
          </button>
          <select
            aria-label="Escenario de ejemplo"
            className="h-7 w-48 shrink-0 rounded-md border border-zinc-200 bg-white px-1.5 text-xs text-zinc-700"
            value={exampleId}
            onChange={(event) => setExampleId(event.target.value)}
            disabled={busy}
          >
            {EXAMPLE_CATALOG.map((item) => (
              <option key={item.id} value={item.id}>
                {item.shortLabel}
              </option>
            ))}
          </select>
          <button type="button" className="btn" onClick={handleExample} disabled={busy}>
            Ejemplo
          </button>
          <button type="button" className="btn" onClick={handleValidate} disabled={busy}>
            {pending === 'validate' ? 'Validando…' : 'Validar'}
          </button>
          <button type="button" className="btn" onClick={handleSave} disabled={busy}>
            {pending === 'save' ? 'Guardando…' : 'Guardar'}
          </button>
          <button type="button" className="btn" onClick={() => fileRef.current?.click()} disabled={busy}>
            Cargar
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="application/json,.json"
            className="hidden"
            onChange={(event) => {
              const file = event.target.files?.[0];
              event.target.value = '';
              if (file) handleFile(file);
            }}
          />
        </div>
      </header>

      {notice && (
        <div
          key={notice.id}
          role={notice.kind === 'error' ? 'alert' : 'status'}
          className={`rise flex items-start gap-3 border-b px-3 py-2 text-xs leading-relaxed ${NOTICE_STYLE[notice.kind]}`}
        >
          <p className="max-h-28 min-w-0 flex-1 overflow-auto whitespace-pre-wrap">{notice.text}</p>
          <button type="button" className="btn shrink-0" onClick={() => setNotice(null)}>
            Cerrar
          </button>
        </div>
      )}

      <div className="flex min-h-0 flex-1">
        <aside className="flex w-64 shrink-0 flex-col border-r border-zinc-200 bg-white">
          <div className="flex items-center justify-between px-3 py-2.5">
            <p className="text-xs font-medium tracking-wider text-zinc-400 uppercase">Variables</p>
            <span className="font-mono text-[11px] text-zinc-400">
              {nodes.length}/{MAX_NODES}
            </span>
          </div>
          <div className="px-3">
            <button type="button" className="btn btn-accent w-full" onClick={handleAdd} disabled={busy || nodes.length >= MAX_NODES}>
              Agregar nodo
            </button>
          </div>
          <div className="mt-2 min-h-0 flex-1 space-y-0.5 overflow-y-auto px-2 pb-2">
            {nodes.length === 0 && (
              <p className="px-2 py-3 text-xs leading-relaxed text-zinc-500">Todavía no hay variables.</p>
            )}
            {nodes.map((node) => (
              <button
                key={node.id}
                type="button"
                onClick={() => selectNode(node.id)}
                className={`flex w-full items-center gap-2 rounded-md border px-2 py-1.5 text-left ${
                  node.selected ? 'border-zinc-900 bg-zinc-50' : 'border-transparent hover:bg-zinc-50'
                }`}
              >
                <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${invalidIds.has(node.id) ? 'bg-red-500' : 'bg-emerald-600'}`} />
                <span className="min-w-0">
                  <span className="block truncate text-sm text-zinc-900">{node.id}</span>
                  <span className="block truncate text-[11px] text-zinc-400">{node.data.states.join(' · ')}</span>
                </span>
              </button>
            ))}
          </div>
          <p className="border-t border-zinc-200 px-3 py-2 text-[11px] leading-relaxed text-zinc-400">
            Supr elimina la selección del lienzo. Una arista que cierra un ciclo se rechaza.
          </p>
        </aside>

        <main className="relative min-w-0 flex-1">
          <div className="absolute inset-0">
            <GraphCanvas
              nodes={flowNodes}
              edges={edges}
              onNodesChange={onNodesChange}
              onEdgesChange={onEdgesChange}
              onConnect={onConnect}
            />
          </div>
        </main>

        <aside className="flex w-[400px] shrink-0 flex-col border-l border-zinc-200 bg-white">
          <div className="flex shrink-0 gap-1 border-b border-zinc-200 p-1.5">
            <button
              type="button"
              className={tab === 'node' ? 'btn btn-accent flex-1' : 'btn flex-1'}
              onClick={() => setTab('node')}
            >
              Nodo
            </button>
            <button
              type="button"
              className={tab === 'infer' ? 'btn btn-accent flex-1' : 'btn flex-1'}
              onClick={() => setTab('infer')}
            >
              Inferencia
            </button>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto">
            {tab === 'node' && (
              selected ? (
                <NodeEditor
                  key={selected.id}
                  node={selected}
                  nodes={nodes}
                  edges={edges}
                  onApply={handleApply}
                  onCpt={handleCpt}
                  onDelete={handleDelete}
                />
              ) : (
                <p className="px-4 py-4 text-sm leading-relaxed text-zinc-500">
                  Selecciona un nodo del lienzo para editar su nombre, sus estados y su tabla de probabilidad.
                </p>
              )
            )}
            {tab === 'infer' && (
              <InferencePanel
                nodes={nodes}
                queryVars={queryVars}
                evidence={evidence}
                onToggleQuery={(id) => {
                  setQueryVars((current) =>
                    current.includes(id) ? current.filter((item) => item !== id) : [...current, id],
                  );
                  setEvidence((current) => {
                    if (!(id in current)) return current;
                    const next = { ...current };
                    delete next[id];
                    return next;
                  });
                }}
                onEvidence={(id, value) => {
                  setEvidence((current) => {
                    const next = { ...current };
                    if (!value) delete next[id];
                    else next[id] = value;
                    return next;
                  });
                }}
                onRun={handleInfer}
                pending={pending === 'infer'}
                result={result}
                stale={Boolean(result) && resultRevision !== revision}
                queryMismatch={Boolean(result) && !queriesMatch(result, queryVars, evidence)}
              />
            )}
          </div>
        </aside>
      </div>

      <footer className="flex h-8 shrink-0 items-center gap-3 border-t border-zinc-200 bg-white px-3 font-mono text-[11px] text-zinc-400">
        <span>
          {nodes.length}/{MAX_NODES} nodos
        </span>
        <span className="text-zinc-200">|</span>
        <span>{edges.length} aristas</span>
        <span className="text-zinc-200">|</span>
        <span className={cyclic ? 'text-red-600' : 'text-emerald-700'}>
          {cyclic ? 'Ciclo en el lienzo' : 'DAG en el lienzo'}
        </span>
        <span className="text-zinc-200">|</span>
        <span className={issues.length ? 'text-red-600' : 'text-emerald-700'}>
          {issues.length ? `${issues.length} CPT por corregir` : 'Filas locales en 1'}
        </span>
      </footer>
    </div>
  );
}

export default function App() {
  const [problema, setProblema] = useState('bayes');
  return (
    <div className="flex h-screen flex-col">
      <div className="flex shrink-0 items-center gap-2 border-b border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs">
        <span className="font-medium text-zinc-500">Tipo de problema a resolver:</span>
        <select
          aria-label="Tipo de problema a resolver"
          className="h-7 rounded-md border border-zinc-200 bg-white px-1.5 text-xs text-zinc-700"
          value={problema}
          onChange={(event) => setProblema(event.target.value)}
        >
          <option value="bayes">Red bayesiana (eliminación de variables)</option>
          <option value="hmm">HMM (Forward / Viterbi / Baum-Welch)</option>
        </select>
      </div>
      <div className="min-h-0 flex-1">
        {problema === 'bayes' ? (
          <ReactFlowProvider>
            <Studio />
          </ReactFlowProvider>
        ) : (
          <HmmPanel />
        )}
      </div>
    </div>
  );
}
