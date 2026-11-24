import { Background, Controls, MiniMap, Panel, ReactFlow } from '@xyflow/react';
import BayesNode from './BayesNode.jsx';

const nodeTypes = { bayes: BayesNode };

export default function GraphCanvas({
  nodes,
  edges,
  onNodesChange,
  onEdgesChange,
  onConnect,
}) {
  return (
    <ReactFlow
      nodes={nodes}
      edges={edges}
      onNodesChange={onNodesChange}
      onEdgesChange={onEdgesChange}
      onConnect={onConnect}
      nodeTypes={nodeTypes}
      colorMode="light"
      fitView
      fitViewOptions={{ padding: 0.28 }}
      minZoom={0.35}
      maxZoom={1.75}
      deleteKeyCode={['Delete', 'Backspace']}
      connectionLineStyle={{ stroke: '#18181b', strokeWidth: 1.25 }}
      defaultEdgeOptions={{ type: 'smoothstep' }}
      proOptions={{ hideAttribution: false }}
    >
      <Background variant="dots" gap={16} size={1} color="#d4d4d8" />
      <Controls showInteractive={false} />
      <MiniMap
        pannable
        zoomable
        nodeColor={(node) => (node.selected ? '#18181b' : '#d4d4d8')}
        maskColor="rgba(250, 250, 250, 0.78)"
      />
      <Panel position="top-left">
        <div className="pointer-events-none max-w-xs rounded-md border border-zinc-200 bg-white/90 px-3 py-2 text-[11px] leading-relaxed text-zinc-500 backdrop-blur-sm">
          Arrastra un nodo para reubicarlo. Une el punto inferior de un padre con el punto superior de un hijo. La flecha marca la dependencia.
        </div>
      </Panel>
      {nodes.length === 0 && (
        <Panel position="top-center">
          <div className="mt-16 rounded-md border border-dashed border-zinc-300 bg-white/90 px-4 py-3 text-center backdrop-blur-sm">
            <p className="text-sm font-medium text-zinc-900">El lienzo está vacío</p>
            <p className="mt-1 max-w-sm text-xs leading-relaxed text-zinc-500">
              Agrega al menos tres variables o carga el ejemplo de ciberseguridad post-cuántica.
            </p>
          </div>
        </Panel>
      )}
    </ReactFlow>
  );
}
