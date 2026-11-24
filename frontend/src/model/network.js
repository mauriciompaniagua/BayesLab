import cyberDocument from '../../../data/test_networks/red_06_ciberseguridad_10.json';

export const MIN_NODES = 3;
export const MAX_NODES = 10;
export const SUM_TOLERANCE = 1e-5;

const EDGE_STYLE = {
  type: 'smoothstep',
  markerEnd: { type: 'arrowclosed', width: 14, height: 14, color: '#52525b' },
  style: { strokeWidth: 1.25 },
};

function round6(value) {
  return Math.round(value * 1e6) / 1e6;
}

export function uniformRow(stateCount) {
  if (stateCount <= 1) return [1];
  const base = round6(1 / stateCount);
  const row = [];
  for (let index = 0; index < stateCount - 1; index += 1) row.push(base);
  row.push(round6(1 - base * (stateCount - 1)));
  return row;
}

export function uniformCpt(comboCount, stateCount) {
  const row = uniformRow(stateCount);
  const values = [];
  for (let combo = 0; combo < comboCount; combo += 1) values.push(...row);
  return values;
}

export function makeEdge(source, target) {
  return {
    id: `${source}->${target}`,
    source,
    target,
    ...EDGE_STYLE,
  };
}

export function resolveParents(nodeId, nodes, edges) {
  return edges
    .filter((edge) => edge.target === nodeId)
    .map((edge) => nodes.find((node) => node.id === edge.source))
    .filter(Boolean)
    .map((node) => ({ id: node.id, states: node.data.states }));
}

export function combinations(parents) {
  let combos = [[]];
  for (const parent of parents) {
    const next = [];
    for (const combo of combos) {
      for (const state of parent.states) next.push([...combo, state]);
    }
    combos = next;
  }
  return combos;
}

export function rowSum(cpt, comboIndex, stateCount) {
  let sum = 0;
  for (let index = 0; index < stateCount; index += 1) {
    sum += Number(cpt[comboIndex * stateCount + index]) || 0;
  }
  return sum;
}

export function rowSumsToOne(sum) {
  return Math.abs(sum - 1) <= SUM_TOLERANCE;
}

export function setCptCell(cpt, comboIndex, stateIndex, stateCount, value) {
  const next = cpt.slice();
  next[comboIndex * stateCount + stateIndex] = value;
  return next;
}

export function completeRow(cpt, comboIndex, stateCount) {
  const next = cpt.slice();
  let partial = 0;
  for (let index = 0; index < stateCount - 1; index += 1) {
    const value = Number(next[comboIndex * stateCount + index]);
    if (!Number.isFinite(value) || value < 0) return cpt;
    partial += value;
  }
  const remainder = round6(1 - partial);
  if (remainder < 0) return cpt;
  next[comboIndex * stateCount + stateCount - 1] = remainder;
  return next;
}

export function rowIsDistribution(cpt, comboIndex, stateCount) {
  let sum = 0;
  for (let index = 0; index < stateCount; index += 1) {
    const value = Number(cpt[comboIndex * stateCount + index]);
    if (!Number.isFinite(value) || value < -SUM_TOLERANCE) return false;
    sum += value;
  }
  return rowSumsToOne(sum);
}

export function rebuildCpt(node, nodes, edges) {
  const parents = resolveParents(node.id, nodes, edges);
  const combos = combinations(parents).length;
  return {
    ...node,
    data: {
      states: node.data.states,
      cpt: uniformCpt(combos, node.data.states.length),
    },
  };
}

export function wouldCreateCycle(edges, source, target) {
  if (source === target) return true;
  const outgoing = new Map();
  for (const edge of edges) {
    const list = outgoing.get(edge.source);
    if (list) list.push(edge.target);
    else outgoing.set(edge.source, [edge.target]);
  }
  const stack = [target];
  const seen = new Set();
  while (stack.length > 0) {
    const current = stack.pop();
    if (current === source) return true;
    if (seen.has(current)) continue;
    seen.add(current);
    for (const next of outgoing.get(current) || []) stack.push(next);
  }
  return false;
}

export function hasCycle(nodes, edges) {
  const outgoing = new Map(nodes.map((node) => [node.id, []]));
  for (const edge of edges) {
    if (outgoing.has(edge.source)) outgoing.get(edge.source).push(edge.target);
  }
  const color = new Map();
  const visit = (id) => {
    const state = color.get(id) ?? 0;
    if (state === 1) return true;
    if (state === 2) return false;
    color.set(id, 1);
    for (const next of outgoing.get(id) || []) {
      if (visit(next)) return true;
    }
    color.set(id, 2);
    return false;
  };
  return nodes.some((node) => visit(node.id));
}

export function cptIssues(nodes, edges) {
  const issues = [];
  for (const node of nodes) {
    const parents = resolveParents(node.id, nodes, edges);
    const comboCount = combinations(parents).length;
    const width = node.data.states.length;
    const expected = comboCount * width;
    if (!Array.isArray(node.data.cpt) || node.data.cpt.length !== expected) {
      issues.push({
        nodeId: node.id,
        message: `La CPT de ${node.id} no coincide con sus padres.`,
      });
      continue;
    }
    for (let row = 0; row < comboCount; row += 1) {
      if (!rowIsDistribution(node.data.cpt, row, width)) {
        issues.push({
          nodeId: node.id,
          message: `La CPT de ${node.id} tiene una fila inválida.`,
        });
        break;
      }
    }
  }
  return issues;
}

export function addDependency(nodes, edges, source, target) {
  if (source === target) {
    throw new Error('Un nodo no puede ser padre de sí mismo.');
  }
  if (edges.some((edge) => edge.source === source && edge.target === target)) {
    throw new Error(`La dependencia ${source} → ${target} ya existe.`);
  }
  if (wouldCreateCycle(edges, source, target)) {
    throw new Error(
      `${source} → ${target} cierra un ciclo. El grafo debe seguir siendo un DAG.`,
    );
  }
  const nextEdges = [...edges, makeEdge(source, target)];
  const nextNodes = nodes.map((node) =>
    node.id === target ? rebuildCpt(node, nodes, nextEdges) : node,
  );
  return { nodes: nextNodes, edges: nextEdges };
}

export function removeEdges(nodes, edges, edgeIds) {
  const drop = new Set(edgeIds);
  const removed = edges.filter((edge) => drop.has(edge.id));
  const nextEdges = edges.filter((edge) => !drop.has(edge.id));
  const affected = [...new Set(removed.map((edge) => edge.target))];
  const nextNodes = nodes.map((node) =>
    affected.includes(node.id) ? rebuildCpt(node, nodes, nextEdges) : node,
  );
  return { nodes: nextNodes, edges: nextEdges, affected };
}

export function removeNodes(nodes, edges, ids) {
  const drop = new Set(ids);
  const affected = [
    ...new Set(
      edges
        .filter((edge) => drop.has(edge.source) && !drop.has(edge.target))
        .map((edge) => edge.target),
    ),
  ];
  const nextEdges = edges.filter((edge) => !drop.has(edge.source) && !drop.has(edge.target));
  let nextNodes = nodes.filter((node) => !drop.has(node.id));
  nextNodes = nextNodes.map((node) =>
    affected.includes(node.id) ? rebuildCpt(node, nextNodes, nextEdges) : node,
  );
  return { nodes: nextNodes, edges: nextEdges, affected };
}

export function createNode(nodes, position) {
  if (nodes.length >= MAX_NODES) {
    throw new Error(`La red admite como máximo ${MAX_NODES} nodos.`);
  }
  let index = 1;
  while (nodes.some((node) => node.id === `Nodo ${index}`)) index += 1;
  const states = ['Sí', 'No'];
  const fallback = {
    x: 72 + (nodes.length % 4) * 220,
    y: 64 + Math.floor(nodes.length / 4) * 170,
  };
  return {
    id: `Nodo ${index}`,
    type: 'bayes',
    selected: true,
    position: position ?? fallback,
    data: { states, cpt: uniformCpt(1, states.length) },
  };
}

export function applyNodeProfile(nodes, edges, nodeId, profile) {
  const name = profile.name.trim();
  if (!name) throw new Error('El nombre del nodo no puede estar vacío.');
  if (name !== nodeId && nodes.some((node) => node.id === name)) {
    throw new Error(`Ya existe un nodo llamado «${name}».`);
  }

  const states = profile.states.map((state) => state.trim());
  if (states.length < 1 || states.some((state) => state.length === 0)) {
    throw new Error('Cada estado necesita un nombre visible.');
  }
  if (new Set(states).size !== states.length) {
    throw new Error('Los estados de un nodo deben ser únicos.');
  }

  const current = nodes.find((node) => node.id === nodeId);
  if (!current) throw new Error('El nodo ya no está en la red.');

  const statesChanged =
    current.data.states.length !== states.length ||
    current.data.states.some((state, index) => state !== states[index]);

  let nextNodes = nodes.map((node) =>
    node.id === nodeId ? { ...node, id: name, data: { states, cpt: node.data.cpt } } : node,
  );
  const nextEdges = edges.map((edge) => {
    const source = edge.source === nodeId ? name : edge.source;
    const target = edge.target === nodeId ? name : edge.target;
    if (source === edge.source && target === edge.target) return edge;
    return { ...makeEdge(source, target), selected: edge.selected };
  });

  if (statesChanged) {
    const affected = new Set(
      nextEdges.filter((edge) => edge.source === name).map((edge) => edge.target),
    );
    affected.add(name);
    nextNodes = nextNodes.map((node) =>
      affected.has(node.id) ? rebuildCpt(node, nextNodes, nextEdges) : node,
    );
  }

  return {
    nodes: nextNodes,
    edges: nextEdges,
    id: name,
    statesChanged,
    renamed: name !== nodeId,
  };
}

export function toPayload(nodes, edges) {
  return {
    nodes: nodes.map((node) => ({
      name: node.id,
      states: [...node.data.states],
      position: { x: Number(node.position.x), y: Number(node.position.y) },
    })),
    edges: edges.map((edge) => ({ parent: edge.source, child: edge.target })),
    cpts: nodes.map((node) => ({
      node: node.id,
      variables: [
        ...resolveParents(node.id, nodes, edges).map((parent) => parent.id),
        node.id,
      ],
      values: [...node.data.cpt],
    })),
  };
}

function nodeRecord(id, states, position, cpt) {
  return {
    id,
    type: 'bayes',
    position,
    data: { states, cpt },
  };
}

function sprinklerExample() {
  const nodes = [
    nodeRecord('Lluvia', ['Sí', 'No'], { x: 280, y: 24 }, [0.25, 0.75]),
    nodeRecord('Rociador', ['Sí', 'No'], { x: 40, y: 210 }, [0.5, 0.5, 0.25, 0.75]),
    nodeRecord(
      'CespedMojado',
      ['Sí', 'No'],
      { x: 320, y: 400 },
      [1, 0, 0.5, 0.5, 0.75, 0.25, 0, 1],
    ),
  ];
  nodes[0].selected = true;
  return {
    nodes,
    edges: [
      makeEdge('Lluvia', 'Rociador'),
      makeEdge('Lluvia', 'CespedMojado'),
      makeEdge('Rociador', 'CespedMojado'),
    ],
  };
}

function documentExample(document) {
  const imported = importDocument(document);
  if (imported.warnings.length) {
    throw new Error(imported.warnings.join(' '));
  }
  return { nodes: imported.nodes, edges: imported.edges };
}

const CYBER_DISPLAY_ORDER = [
  'RuidoTermico',
  'DecoherenciaCuantica',
  'DimensionClave',
  'TasaErrorTransito',
  'AtaqueSideChannel',
  'FalloValidacion',
  'ExposicionMitM',
  'IntrusionPerimetro',
  'CompromisoCifrado',
  'ResilienciaProtocolo',
];

export const EXAMPLE_CATALOG = [
  {
    id: 'ciberseguridad',
    label: 'Ciberseguridad post-cuántica (10 nodos)',
    shortLabel: 'Ciberseguridad PQC',
    build: () => {
      const graph = documentExample(cyberDocument);
      const rank = new Map(CYBER_DISPLAY_ORDER.map((id, index) => [id, index]));
      const nodes = [...graph.nodes]
        .sort((left, right) => rank.get(left.id) - rank.get(right.id))
        .map((node, index) => ({ ...node, selected: index === 0 }));
      return { nodes, edges: graph.edges };
    },
  },
  {
    id: 'aspersor',
    label: 'Lluvia, Rociador y césped mojado',
    shortLabel: 'Aspersor clásico',
    build: sprinklerExample,
  },
];

export function exampleNetwork(id = 'ciberseguridad') {
  const spec = EXAMPLE_CATALOG.find((item) => item.id === id) ?? EXAMPLE_CATALOG[0];
  return spec.build();
}

export function blankNetwork() {
  return { nodes: [], edges: [] };
}

function flattenNumbers(values) {
  if (typeof values === 'number') {
    if (!Number.isFinite(values)) throw new Error('La CPT contiene un valor no finito.');
    return [values];
  }
  if (!Array.isArray(values) || values.length === 0) {
    throw new Error('Los valores de la CPT deben ser una lista numérica no vacía.');
  }
  const flat = [];
  const walk = (node) => {
    if (Array.isArray(node)) {
      if (node.length === 0) throw new Error('La CPT no puede contener listas vacías.');
      node.forEach(walk);
      return;
    }
    if (typeof node !== 'number' || !Number.isFinite(node)) {
      throw new Error('La CPT solo puede contener números finitos.');
    }
    flat.push(node);
  };
  walk(values);
  return flat;
}

function decode(index, sizes) {
  const coords = new Array(sizes.length);
  let remainder = index;
  for (let axis = sizes.length - 1; axis >= 0; axis -= 1) {
    coords[axis] = remainder % sizes[axis];
    remainder = Math.floor(remainder / sizes[axis]);
  }
  return coords;
}

function encode(coords, sizes) {
  let index = 0;
  for (let axis = 0; axis < sizes.length; axis += 1) index = index * sizes[axis] + coords[axis];
  return index;
}

function alignCpt(flat, fromVars, toVars, domains) {
  if (!fromVars) return flat;
  if (
    !Array.isArray(fromVars) ||
    fromVars.length !== toVars.length ||
    fromVars.some((name) => typeof name !== 'string' || !domains.has(name)) ||
    toVars.some((name) => !domains.has(name))
  ) {
    return null;
  }
  if (!fromVars.every((name) => toVars.includes(name))) return null;
  const fromSizes = fromVars.map((name) => domains.get(name));
  const toSizes = toVars.map((name) => domains.get(name));
  const total = toSizes.reduce((product, size) => product * size, 1);
  if (flat.length !== total) return null;
  if (fromVars.every((name, index) => name === toVars[index])) return flat.slice();

  const aligned = new Array(total);
  for (let toIndex = 0; toIndex < total; toIndex += 1) {
    const toCoords = decode(toIndex, toSizes);
    const fromCoords = fromVars.map((name) => toCoords[toVars.indexOf(name)]);
    aligned[toIndex] = flat[encode(fromCoords, fromSizes)];
  }
  return aligned;
}

function readPosition(entry, index) {
  const position = entry.position;
  if (
    position &&
    typeof position === 'object' &&
    Number.isFinite(Number(position.x)) &&
    Number.isFinite(Number(position.y))
  ) {
    return { x: Number(position.x), y: Number(position.y) };
  }
  return {
    x: 80 + (index % 3) * 230,
    y: 70 + Math.floor(index / 3) * 170,
  };
}

export function importDocument(doc) {
  if (!doc || typeof doc !== 'object' || Array.isArray(doc)) {
    throw new Error('El JSON debe ser un objeto con nodes y edges.');
  }
  if (!Array.isArray(doc.nodes) || !Array.isArray(doc.edges)) {
    throw new Error('El JSON debe incluir las listas nodes y edges.');
  }
  if (doc.nodes.length > MAX_NODES) {
    throw new Error(`La red admite como máximo ${MAX_NODES} nodos.`);
  }

  const warnings = [];
  const cptByNode = new Map();
  if (doc.cpts !== undefined) {
    if (!Array.isArray(doc.cpts)) throw new Error('cpts debe ser una lista.');
    for (const cpt of doc.cpts) {
      if (!cpt || typeof cpt !== 'object' || typeof cpt.node !== 'string') {
        throw new Error('Hay una CPT sin nodo.');
      }
      if (cptByNode.has(cpt.node)) throw new Error(`La CPT de ${cpt.node} está repetida.`);
      cptByNode.set(cpt.node, cpt);
    }
  }

  const seen = new Set();
  const nodes = doc.nodes.map((entry, index) => {
    if (!entry || typeof entry !== 'object' || typeof entry.name !== 'string' || !entry.name.trim()) {
      throw new Error(`El nodo ${index + 1} no tiene un nombre válido.`);
    }
    if (seen.has(entry.name)) throw new Error(`El nodo ${entry.name} está repetido.`);
    seen.add(entry.name);
    if (
      !Array.isArray(entry.states) ||
      entry.states.length === 0 ||
      entry.states.some((state) => typeof state !== 'string' || !state.trim())
    ) {
      throw new Error(`Los estados de ${entry.name} no son válidos.`);
    }
    if (new Set(entry.states).size !== entry.states.length) {
      throw new Error(`Los estados de ${entry.name} deben ser únicos.`);
    }
    const position = readPosition(entry, index);
    if (!entry.position) warnings.push(`${entry.name} no traía posición y se colocó en el lienzo.`);
    return nodeRecord(entry.name, [...entry.states], position, []);
  });

  const edgeSeen = new Set();
  const edges = doc.edges.map((entry, index) => {
    if (!entry || typeof entry !== 'object' || typeof entry.parent !== 'string' || typeof entry.child !== 'string') {
      throw new Error(`La arista ${index + 1} debe incluir parent y child.`);
    }
    if (!seen.has(entry.parent) || !seen.has(entry.child)) {
      throw new Error(`La arista ${entry.parent} → ${entry.child} usa un nodo que no existe.`);
    }
    const key = `${entry.parent}->${entry.child}`;
    if (edgeSeen.has(key)) throw new Error(`La dependencia ${entry.parent} → ${entry.child} está repetida.`);
    edgeSeen.add(key);
    return makeEdge(entry.parent, entry.child);
  });

  const domains = new Map(nodes.map((node) => [node.id, node.data.states.length]));
  const nextNodes = nodes.map((node) => {
    const embedded = doc.nodes.find((entry) => entry.name === node.id)?.cpt;
    const declared = cptByNode.get(node.id) || (embedded && typeof embedded === 'object' ? embedded : null);
    const parents = resolveParents(node.id, nodes, edges);
    const expectedVars = [...parents.map((parent) => parent.id), node.id];
    const expected = combinations(parents).length * node.data.states.length;

    if (!declared) {
      warnings.push(`${node.id} no tenía CPT; se usó una distribución uniforme.`);
      return rebuildCpt(node, nodes, edges);
    }

    let flat;
    try {
      flat = flattenNumbers(declared.values);
    } catch (error) {
      warnings.push(`${error.message} Se usó una CPT uniforme en ${node.id}.`);
      return rebuildCpt(node, nodes, edges);
    }

    const aligned = alignCpt(flat, declared.variables, expectedVars, domains);
    if (!aligned || aligned.length !== expected) {
      warnings.push(`La CPT de ${node.id} no coincide con sus padres; se usó una distribución uniforme.`);
      return rebuildCpt(node, nodes, edges);
    }
    return { ...node, data: { states: node.data.states, cpt: aligned } };
  });

  if (nextNodes[0]) nextNodes[0] = { ...nextNodes[0], selected: true };
  if (nextNodes.length < MIN_NODES) {
    warnings.push(`La validación del servidor exige entre ${MIN_NODES} y ${MAX_NODES} nodos.`);
  }
  return { nodes: nextNodes, edges, warnings };
}
