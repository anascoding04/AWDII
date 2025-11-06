import { useState, useEffect } from 'react';
import { useParams, Link } from 'react-router-dom';
import { benchmarkAPI } from '../api/endpoints';

const BenchmarkDetail = () => {
  const { id } = useParams();
  const [benchmark, setBenchmark] = useState(null);
  const [runs, setRuns] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [showCreateRun, setShowCreateRun] = useState(false);
  const [runConfig, setRunConfig] = useState('{}');
  const [creating, setCreating] = useState(false);

  useEffect(() => {
    fetchBenchmarkData();
  }, [id]);

  const fetchBenchmarkData = async () => {
    try {
      const response = await benchmarkAPI.getById(id);
      setBenchmark(response.data);
      // Note: Backend doesn't have a runs list endpoint, 
      // so we'll show a placeholder
      setRuns([]);
      setError('');
    } catch (err) {
      setError('Failed to load benchmark details');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleCreateRun = async (e) => {
    e.preventDefault();
    setCreating(true);
    
    try {
      const config = JSON.parse(runConfig);
      const response = await benchmarkAPI.createRun(id, { config });
      alert('Run created successfully! Run ID: ' + response.data.id);
      setRunConfig('{}');
      setShowCreateRun(false);
      // Refresh to show new run (if we had a list)
    } catch (err) {
      if (err instanceof SyntaxError) {
        setError('Invalid JSON in config');
      } else {
        setError('Failed to create run');
      }
      console.error(err);
    } finally {
      setCreating(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
          <p className="mt-4 text-gray-600">Loading benchmark...</p>
        </div>
      </div>
    );
  }

  if (error && !benchmark) {
    return (
      <div className="container mx-auto px-4 py-8">
        <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg">
          {error}
        </div>
        <Link to="/dashboard" className="text-primary-600 hover:text-primary-700 mt-4 inline-block">
          ← Back to Dashboard
        </Link>
      </div>
    );
  }

  return (
    <div className="container mx-auto px-4 py-8 max-w-5xl">
      <Link to="/dashboard" className="text-primary-600 hover:text-primary-700 mb-4 inline-block">
        ← Back to Dashboard
      </Link>

      <div className="card mb-8">
        <div className="flex justify-between items-start mb-6">
          <div>
            <h1 className="text-3xl font-bold text-gray-900">{benchmark?.name}</h1>
            <p className="text-gray-600 mt-1">
              Created: {new Date(benchmark?.created_at).toLocaleDateString()}
            </p>
          </div>
          <button
            onClick={() => setShowCreateRun(!showCreateRun)}
            className="btn btn-primary"
          >
            + New Run
          </button>
        </div>

        {error && (
          <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg mb-4">
            {error}
          </div>
        )}

        {showCreateRun && (
          <div className="bg-gray-50 p-6 rounded-lg mb-6">
            <h3 className="text-lg font-semibold mb-4">Create New Run</h3>
            <form onSubmit={handleCreateRun} className="space-y-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Configuration (JSON)
                </label>
                <textarea
                  value={runConfig}
                  onChange={(e) => setRunConfig(e.target.value)}
                  className="input font-mono text-sm"
                  rows={6}
                  placeholder='{"model": "gpt-4", "temperature": 0.7}'
                />
                <p className="text-sm text-gray-500 mt-1">
                  Enter configuration as valid JSON
                </p>
              </div>
              <div className="flex gap-4">
                <button
                  type="submit"
                  disabled={creating}
                  className="btn btn-primary"
                >
                  {creating ? 'Creating...' : 'Create Run'}
                </button>
                <button
                  type="button"
                  onClick={() => setShowCreateRun(false)}
                  className="btn btn-secondary"
                >
                  Cancel
                </button>
              </div>
            </form>
          </div>
        )}
      </div>

      <div className="card">
        <h2 className="text-2xl font-bold text-gray-900 mb-6">Runs</h2>
        
        {runs.length === 0 ? (
          <div className="text-center py-12">
            <div className="text-6xl mb-4">🏃</div>
            <h3 className="text-xl font-semibold text-gray-900 mb-2">No runs yet</h3>
            <p className="text-gray-600 mb-6">
              Create a run to start benchmarking with this configuration
            </p>
            <button
              onClick={() => setShowCreateRun(true)}
              className="btn btn-primary"
            >
              Create First Run
            </button>
          </div>
        ) : (
          <div className="space-y-4">
            {runs.map((run) => (
              <div key={run.id} className="border border-gray-200 rounded-lg p-4 hover:bg-gray-50">
                <div className="flex justify-between items-start">
                  <div>
                    <h4 className="font-semibold">Run #{run.id}</h4>
                    <p className="text-sm text-gray-600">Status: {run.status}</p>
                    <p className="text-sm text-gray-500">
                      Created: {new Date(run.created_at).toLocaleString()}
                    </p>
                  </div>
                  <span className={`px-3 py-1 rounded-full text-sm font-medium ${
                    run.status === 'completed' ? 'bg-green-100 text-green-800' :
                    run.status === 'running' ? 'bg-blue-100 text-blue-800' :
                    run.status === 'failed' ? 'bg-red-100 text-red-800' :
                    'bg-gray-100 text-gray-800'
                  }`}>
                    {run.status}
                  </span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

export default BenchmarkDetail;
