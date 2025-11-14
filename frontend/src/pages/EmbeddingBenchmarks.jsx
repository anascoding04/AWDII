import { useState, useEffect } from 'react';
import { Dna, Trash2 } from 'lucide-react';
import { Link, useNavigate, useLocation } from 'react-router-dom';
import { benchmarkAPI } from '../api/endpoints';

const EmbeddingBenchmarks = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const [benchmarks, setBenchmarks] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [showCreateForm, setShowCreateForm] = useState(false);
  const [newBenchmarkName, setNewBenchmarkName] = useState('');
  const [creating, setCreating] = useState(false);

  useEffect(() => {
    fetchBenchmarks();
  }, []);

  const fetchBenchmarks = async () => {
    try {
      const response = await benchmarkAPI.getAll();
      // Filter only embedding benchmarks
      const embeddingBenchmarks = response.data.filter(b => b.benchmark_type === 'embedding');
      setBenchmarks(embeddingBenchmarks);
      setError('');
    } catch (err) {
      setError('Failed to load benchmarks');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleCreateBenchmark = async (e) => {
    e.preventDefault();
    if (!newBenchmarkName.trim()) return;

    setCreating(true);
    try {
      const params = new URLSearchParams(location.search);
      const documentIdParam = params.get('document_id');
      const maybeDocId = documentIdParam ? parseInt(documentIdParam, 10) : undefined;
      const response = await benchmarkAPI.create({ 
        name: newBenchmarkName,
        benchmark_type: 'embedding',
        ...(maybeDocId ? { document_id: maybeDocId } : {})
      });
      setNewBenchmarkName('');
      setShowCreateForm(false);
      // Navigate to the optimization page for the new benchmark
      navigate(`/benchmarks/${response.data.id}/embedding-optimization`);
    } catch (err) {
      setError('Failed to create benchmark');
      console.error(err);
    } finally {
      setCreating(false);
    }
  };

  const handleDeleteBenchmark = async (benchmarkId) => {
    try {
      await benchmarkAPI.delete(benchmarkId);
      fetchBenchmarks();
    } catch (err) {
      setError('Failed to delete benchmark');
      console.error(err);
      throw err;
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
          <p className="mt-4 text-gray-600">Loading benchmarks...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="container mx-auto px-4 py-8 max-w-7xl">
      <div className="mb-6">
        <Link to="/dashboard" className="text-primary-600 hover:text-primary-700 text-sm font-medium">
          ← Back to Dashboard
        </Link>
      </div>

      <div className="flex justify-between items-center mb-8">
        <div>
          <div className="flex items-center gap-3 mb-2">
            <div className="p-2 bg-purple-100 rounded-lg"><Dna className="w-8 h-8 text-purple-600" /></div>
            <h1 className="text-3xl font-bold text-gray-900">Embedding Benchmarks</h1>
          </div>
          <p className="text-gray-600 mt-1">Configure and test embedding models for your RAG pipeline</p>
        </div>
        <button
          onClick={() => setShowCreateForm(!showCreateForm)}
          className="btn btn-primary"
        >
          + New Embedding Benchmark
        </button>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg mb-6">
          {error}
        </div>
      )}

      {showCreateForm && (
        <div className="card mb-8">
          <h3 className="text-lg font-semibold mb-4">Create Embedding Benchmark</h3>
          <form onSubmit={handleCreateBenchmark} className="space-y-4">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                Benchmark Name
              </label>
              <input
                type="text"
                value={newBenchmarkName}
                onChange={(e) => setNewBenchmarkName(e.target.value)}
                placeholder="e.g., Product Embeddings Test"
                className="input w-full"
                required
              />
              <p className="text-sm text-gray-500 mt-1">
                Choose a descriptive name for this embedding benchmark
              </p>
            </div>

            <div className="flex gap-4">
              <button
                type="submit"
                disabled={creating}
                className="btn btn-primary"
              >
                {creating ? 'Creating...' : 'Create & Configure'}
              </button>
              <button
                type="button"
                onClick={() => setShowCreateForm(false)}
                className="btn btn-secondary"
              >
                Cancel
              </button>
            </div>
          </form>
        </div>
      )}

      {benchmarks.length === 0 ? (
        <div className="card text-center py-12">
          <Dna className="w-16 h-16 mb-4 text-purple-600" />
          <h3 className="text-xl font-semibold text-gray-900 mb-2">No embedding benchmarks yet</h3>
          <p className="text-gray-600 mb-6">Create your first embedding benchmark to start testing models</p>
          <button
            onClick={() => setShowCreateForm(true)}
            className="btn btn-primary"
          >
            Create Embedding Benchmark
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {benchmarks.map((benchmark) => (
            <div key={benchmark.id} className="card hover:shadow-lg transition-shadow duration-200">
              <div className="flex justify-between items-start mb-4">
                <div>
                  <h3 className="text-xl font-semibold text-gray-900 mb-2">
                    {benchmark.name}
                  </h3>
                  <p className="text-sm text-gray-600">
                    Created: {new Date(benchmark.created_at).toLocaleDateString()}
                  </p>
                </div>
                <Dna className="w-8 h-8 text-purple-600" />
              </div>
              
              <div className="mt-4 pt-4 border-t border-gray-200">
                <div className="flex justify-between items-center">
                  <Link
                    to={`/benchmarks/${benchmark.id}/embedding-optimization`}
                    className="text-primary-600 hover:text-primary-700 font-medium text-sm"
                  >
                    Configure →
                  </Link>
                  <button
                    onClick={() => handleDeleteBenchmark(benchmark.id)}
                    className="text-red-600 hover:text-red-700 font-medium text-sm"
                    title="Delete benchmark"
                  >
                    <Trash2 className="w-4 h-4 inline mr-1" />Delete
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

export default EmbeddingBenchmarks;
