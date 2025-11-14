import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';
import Navbar from './components/Navbar';
import ProtectedRoute from './components/ProtectedRoute';
import Login from './pages/Login';
import Register from './pages/Register';
import Dashboard from './pages/Dashboard';
import Documents from './pages/Documents';
import DocumentDetail from './pages/DocumentDetail';
import Chatbot from './pages/Chatbot';
import EmbeddingBenchmarks from './pages/EmbeddingBenchmarks';
import RetrievalBenchmarks from './pages/RetrievalBenchmarks';
import LLMBenchmarks from './pages/LLMBenchmarks';
import EmbeddingOptimization from './pages/EmbeddingOptimization';
import RetrievalOptimization from './pages/RetrievalOptimization';
import LLMOptimization from './pages/LLMOptimization';

function App() {
  return (
    <AuthProvider>
      <Router>
        <div className="min-h-screen bg-gray-50">
          <Navbar />
          <Routes>
            {/* Public routes */}
            <Route path="/login" element={<Login />} />
            <Route path="/register" element={<Register />} />

            {/* Protected routes */}
            <Route
              path="/dashboard"
              element={
                <ProtectedRoute>
                  <Dashboard />
                </ProtectedRoute>
              }
            />
            
            {/* Documents */}
            <Route
              path="/documents"
              element={
                <ProtectedRoute>
                  <Documents />
                </ProtectedRoute>
              }
            />
            <Route
              path="/documents/:id"
              element={
                <ProtectedRoute>
                  <DocumentDetail />
                </ProtectedRoute>
              }
            />
            
            {/* Stage-specific benchmark pages */}
            <Route
              path="/embedding-benchmarks"
              element={
                <ProtectedRoute>
                  <EmbeddingBenchmarks />
                </ProtectedRoute>
              }
            />
            <Route
              path="/retrieval-benchmarks"
              element={
                <ProtectedRoute>
                  <RetrievalBenchmarks />
                </ProtectedRoute>
              }
            />
            <Route
              path="/llm-benchmarks"
              element={
                <ProtectedRoute>
                  <LLMBenchmarks />
                </ProtectedRoute>
              }
            />
            
            {/* Optimization pages */}
            <Route
              path="/benchmarks/:id/embedding-optimization"
              element={
                <ProtectedRoute>
                  <EmbeddingOptimization />
                </ProtectedRoute>
              }
            />
            <Route
              path="/benchmarks/:id/retrieval-optimization"
              element={
                <ProtectedRoute>
                  <RetrievalOptimization />
                </ProtectedRoute>
              }
            />
            <Route
              path="/benchmarks/:id/llm-optimization"
              element={
                <ProtectedRoute>
                  <LLMOptimization />
                </ProtectedRoute>
              }
            />
            
            {/* Chatbot */}
            <Route
              path="/chat"
              element={
                <ProtectedRoute>
                  <Chatbot />
                </ProtectedRoute>
              }
            />

            {/* Default redirect */}
            <Route path="/" element={<Navigate to="/dashboard" replace />} />
            <Route path="*" element={<Navigate to="/dashboard" replace />} />
          </Routes>
        </div>
      </Router>
    </AuthProvider>
  );
}

export default App;
