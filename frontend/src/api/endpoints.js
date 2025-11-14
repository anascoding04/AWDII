import apiClient from './axios';

// Auth endpoints
export const authAPI = {
  register: (userData) => apiClient.post('/auth/register', userData),
  login: (credentials) => apiClient.post('/auth/login', credentials),
};

// Benchmark endpoints
export const benchmarkAPI = {
  getAll: () => apiClient.get('/benchmarks'),
  create: (data) => apiClient.post('/benchmarks', data),
  getById: (id) => apiClient.get(`/benchmarks/${id}`),
  update: (id, data) => apiClient.put(`/benchmarks/${id}`, data),
  delete: (id) => apiClient.delete(`/benchmarks/${id}`),
  createRun: (benchmarkId, config) => 
    apiClient.post(`/benchmarks/${benchmarkId}/runs`, config),
  uploadDocument: (benchmarkId, formData) => 
    apiClient.post(`/benchmarks/${benchmarkId}/runs/upload`, formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    }),
  getRun: (benchmarkId, runId) => 
    apiClient.get(`/benchmarks/${benchmarkId}/runs/${runId}`),
  getLatestRun: (benchmarkId) => 
    apiClient.get(`/benchmarks/${benchmarkId}/runs/latest`),
  createLinkedRun: (benchmarkId) =>
    apiClient.post(`/benchmarks/${benchmarkId}/runs/linked`),
  getEmbeddingBenchmarksWithEmbeddings: () =>
    apiClient.get('/benchmarks/embedding/list-with-embeddings'),
};

// Chat endpoint
export const chatAPI = {
  sendMessage: (data) => apiClient.post('/chat', data),
};

// Document endpoints
export const documentAPI = {
  upload: (file) => {
    const formData = new FormData();
    formData.append('file', file);
    return apiClient.post('/documents/', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
  },
  getAll: () => apiClient.get('/documents/'),
  getById: (id) => apiClient.get(`/documents/${id}`),
  delete: (id) => apiClient.delete(`/documents/${id}`),
  getBenchmarks: (id) => apiClient.get(`/documents/${id}/benchmarks`),
};

export default {
  auth: authAPI,
  benchmark: benchmarkAPI,
  chat: chatAPI,
  document: documentAPI,
};
