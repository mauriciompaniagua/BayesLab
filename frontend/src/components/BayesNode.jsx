import { memo } from 'react';
import { Handle, Position } from '@xyflow/react';

function BayesNode({ id, data, selected }) {
  const border = !data.valid
    ? 'border-red-400'
    : selected
      ? 'border-zinc-900'
      : 'border-zinc-200';

  return (
    <div className={`w-[188px] rounded-md border bg-white px-2.5 py-2 ${border}`}>
      <Handle
        type="target"
        position={Position.Top}
        title="Entrada: padres"
        className="!h-2 !w-2 !border !border-white !bg-zinc-900"
      />
      <div className="flex items-center gap-2">
        <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${data.valid ? 'bg-emerald-600' : 'bg-red-500'}`} />
        <p className="truncate text-sm font-medium text-zinc-900" title={id}>
          {id}
        </p>
        {!data.valid && (
          <span className="ml-auto font-mono text-[10px] text-red-600">CPT</span>
        )}
      </div>
      <p className="mt-1 truncate text-[11px] text-zinc-500" title={data.states.join(' · ')}>
        {data.states.join(' · ')}
      </p>
      <p className="mt-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
        {data.parentCount ? `${data.parentCount} ${data.parentCount === 1 ? 'padre' : 'padres'}` : 'Sin padres'}
      </p>
      <Handle
        type="source"
        position={Position.Bottom}
        title="Salida: hacia los hijos"
        className="!h-2 !w-2 !border !border-white !bg-zinc-400"
      />
    </div>
  );
}

export default memo(BayesNode);
