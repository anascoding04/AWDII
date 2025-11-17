import { useState, useEffect } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { benchmarkAPI } from '../api/endpoints';
import { Dna, Search, Bot } from 'lucide-react';

const Dashboard = () => {
  const navigate = useNavigate();
  const [benchmarks, setBenchmarks] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    // Check if user is logged in
    const token = localStorage.getItem('access_token');
    if (!token) {
      console.log('No access token found, redirecting to login');
      navigate('/login');
      return;
    }
    fetchBenchmarks();
  }, []);

  const fetchBenchmarks = async () => {
    try {
      console.log('Fetching benchmarks from:', import.meta.env.VITE_API_URL || 'http://localhost:8000');
      const response = await benchmarkAPI.getAll();
      console.log('Benchmarks loaded:', response.data);
      setBenchmarks(response.data);
      setError(null);
    } catch (err) {
      console.error('Failed to load benchmarks:', err);
      console.error('Error details:', {
        message: err.message,
        code: err.code,
        response: err.response,
        isNetworkError: err.isNetworkError
      });
      
      let errorMessage = 'Failed to load benchmarks';
      if (err.isNetworkError || !err.response) {
        errorMessage = `Network Error - Unable to connect to the server at ${import.meta.env.VITE_API_URL || 'http://localhost:8000'}. Please check if the backend is running.`;
      } else if (err.response?.data?.detail) {
        errorMessage = err.response.data.detail;
      } else if (err.message) {
        errorMessage = err.message;
      }
      
      setError(errorMessage);
      // Set empty array so loading stops even on error
      setBenchmarks([]);
    } finally {
      setLoading(false);
    }
  };

  const countByType = (type) => {
    return benchmarks.filter(b => b.benchmark_type === type).length;
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
          <p className="mt-4 text-gray-600">Loading dashboard...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="text-center max-w-md">
          <div className="bg-red-50 border border-red-200 rounded-lg p-6">
            <h2 className="text-xl font-semibold text-red-800 mb-2">Error Loading Dashboard</h2>
            <p className="text-red-600 mb-4">{error}</p>
            <button
              onClick={() => {
                setLoading(true);
                setError(null);
                fetchBenchmarks();
              }}
              className="bg-red-600 text-white px-4 py-2 rounded-lg hover:bg-red-700 transition"
            >
              Retry
            </button>
          </div>
        </div>
      </div>
    );
  }

  const stages = [
    {
      id: 'embedding',
      title: 'Embedding',
      icon: <Dna className="w-8 h-8 text-blue-600" />,
      description: 'Configure and test embedding models for semantic search.',
      path: '/embedding-benchmarks',
      color: 'bg-blue-100',
      count: countByType('embedding')
    },
    {
      id: 'retrieval',
      title: 'Retrieval',
      icon: <Search className="w-8 h-8 text-green-600" />,
      description: 'Optimize chunking, indexing, and retrieval parameters.',
      path: '/retrieval-benchmarks',
      color: 'bg-green-100',
      count: countByType('retrieval')
    },
    {
      id: 'llm',
      title: 'LLM',
      icon: <Bot className="w-8 h-8 text-purple-600" />,
      description: 'Fine-tune language models, prompts, and generation settings.',
      path: '/llm-benchmarks',
      color: 'bg-purple-100',
      count: countByType('llm')
    }
  ];

  return (
    <div className="max-w-7xl mx-auto p-4 sm:p-6 lg:p-8">
      <div className="mb-10">
        <h1 className="text-3xl font-bold text-gray-900">Dashboard</h1>
        <p className="text-lg text-gray-600 mt-1">Manage and optimize your RAG pipeline stages.</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {stages.map((stage) => (
          <div
            key={stage.id}
            onClick={() => navigate(stage.path)}
            className="group card p-6 flex flex-col justify-between cursor-pointer hover:shadow-xl hover:-translate-y-1 transition-all duration-300"
          >
            <div>
              <div className={`w-16 h-16 rounded-xl ${stage.color} flex items-center justify-center mb-4`}>
                {stage.icon}
              </div>
              <h2 className="text-xl font-bold text-gray-800">{stage.title}</h2>
              <p className="text-gray-600 mt-2 min-h-[3rem]">{stage.description}</p>
            </div>
            <div className="mt-6 flex items-center justify-between text-sm">
              <span className="font-medium text-gray-700">{stage.count} Benchmark{stage.count !== 1 ? 's' : ''}</span>
              <span className="font-semibold text-primary-600 group-hover:translate-x-1 transition-transform">
                View All &rarr;
              </span>
            </div>
          </div>
        ))}
      </div>

      <div className="mt-12">
        <h2 className="text-2xl font-bold text-gray-900 mb-4">Recent Benchmarks</h2>
        {benchmarks.length > 0 ? (
          <div className="space-y-4">
            {benchmarks.slice(0, 5).map(b => (
              <Link to={`/${b.benchmark_type}-benchmarks/${b.id}`} key={b.id} className="card flex items-center justify-between p-4 hover:shadow-md transition-shadow">
                <div>
                  <h3 className="font-semibold text-gray-800">{b.name}</h3>
                  <p className="text-sm text-gray-500 capitalize">{b.benchmark_type} &bull; Created on {new Date(b.created_at).toLocaleDateString()}</p>
                </div>
                <div className="text-sm text-gray-500">View Details &rarr;</div>
              </Link>
            ))}
          </div>
        ) : (
          <div className="text-center card p-8 border-2 border-dashed">
            <p className="text-gray-600">No benchmarks found. Create one to get started!</p>
          </div>
        )}
      </div>
    </div>
  );
};

export default Dashboard;
