import axios from 'axios';

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || '',
  headers: { 'Content-Type': 'application/json' },
  timeout: 20000,
});

export async function validateNetwork(payload) {
  const { data } = await api.post('/api/network/validate', payload);
  return data;
}

export async function saveNetwork(payload) {
  const { data } = await api.post('/api/network/save', payload);
  return data;
}

export async function inferNetwork(payload, query) {
  const { data } = await api.post('/api/infer', { network: payload, query });
  return data;
}

export function explainError(error) {
  if (!axios.isAxiosError(error) || !error.response) {
    return 'No hay conexión con el backend en http://localhost:8000. Inicia la API y vuelve a intentarlo.';
  }

  const data = error.response.data;
  if (data && typeof data === 'object') {
    if (typeof data.detail === 'string' && data.detail.trim()) {
      if (Array.isArray(data.errors) && data.errors.length > 0) {
        const item = data.errors[0];
        const path = Array.isArray(item.loc)
          ? item.loc.filter((part) => part !== 'body').join(' → ')
          : '';
        const extra = [path, item.msg].filter(Boolean).join(': ');
        return extra ? `${data.detail} ${extra}` : data.detail;
      }
      return data.detail;
    }
    if (Array.isArray(data.detail) && data.detail[0]?.msg) {
      return String(data.detail[0].msg);
    }
  }

  if (error.response.status >= 500) {
    return 'El backend no pudo completar la operación. Comprueba que siga activo en el puerto 8000.';
  }
  return `El backend respondió con el código ${error.response.status}.`;
}

export function downloadJson(filename, text) {
  const blob = new Blob([text], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

export async function solveHmm(body) {
  const { data } = await api.post('/api/hmm/solve', body);
  return data;
}
