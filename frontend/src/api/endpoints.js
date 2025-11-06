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
};

// Chat endpoint
export const chatAPI = {
  sendMessage: (data) => apiClient.post('/chat', data),
};

export default {
  auth: authAPI,
  benchmark: benchmarkAPI,
  chat: chatAPI,
};
