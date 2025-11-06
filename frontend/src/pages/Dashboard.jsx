import { useState, useEffect } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { benchmarkAPI } from '../api/endpoints';

const Dashboard = () => {
  const navigate = useNavigate();
  const [benchmarks, setBenchmarks] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchBenchmarks();
  }, []);

  const fetchBenchmarks = async () => {
    try {
      const response = await benchmarkAPI.getAll();
      setBenchmarks(response.data);
    } catch (err) {
      console.error('Failed to load benchmarks:', err);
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

  const stages = [
    {
      id: 'embedding',
      title: 'Embedding',
      icon: '🧬',
      description: 'Configure and test embedding models for semantic search',
      path: '/embedding-benchmarks',
      color: 'from-blue-500 to-blue-600',
      hoverColor: 'hover:from-blue-600 hover:to-blue-700'
    },
    {
      id: 'retrieval',
      title: 'Retrieval',
      icon: '🔍',
      description: 'Optimize chunking, indexing, and retrieval parameters',
      path: '/retrieval-benchmarks',
      color: 'from-green-500 to-green-600',
      hoverColor: 'hover:from-green-600 hover:to-green-700'
    },
    {
      id: 'llm',
      title: 'LLM',
      icon: '🤖',
      description: 'Fine-tune language models, prompts, and generation settings',
      path: '/llm-benchmarks',
      color: 'from-purple-500 to-purple-600',
      hoverColor: 'hover:from-purple-600 hover:to-purple-700'
    }
  ];

  return (
    <div className="container mx-auto px-4 py-8 max-w-7xl">
      <div className="mb-12">
        <h1 className="text-4xl font-bold text-gray-900 mb-3">RAG Benchmarking</h1>
        <p className="text-xl text-gray-600">Select a stage to manage and optimize your pipeline</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
        {stages.map((stage) => (
          <button
            key={stage.id}
            onClick={() => navigate(stage.path)}
            className={`card hover:shadow-2xl transition-all duration-300 transform hover:scale-105 cursor-pointer text-left relative overflow-hidden group`}
          >
            <div className={`absolute inset-0 bg-gradient-to-br ${stage.color} opacity-0 group-hover:opacity-5 transition-opacity duration-300`}></div>
            
            <div className="relative z-10">
              <div className="text-6xl mb-4">{stage.icon}</div>
              <h2 className="text-2xl font-bold text-gray-900 mb-3">{stage.title}</h2>
              <p className="text-gray-600 mb-6 min-h-[3rem]">{stage.description}</p>
              
              <div className="flex items-center justify-between pt-4 border-t border-gray-200">
                <div className="text-sm text-gray-500">
                  <span className="font-semibold text-gray-900">{countByType(stage.id)}</span> benchmark{countByType(stage.id) !== 1 ? 's' : ''}
                </div>
                <div className={`text-primary-600 font-semibold group-hover:translate-x-1 transition-transform duration-300`}>
                  Manage →
                </div>
              </div>
            </div>
          </button>
        ))}
      </div>

      <div className="mt-12 card bg-gray-50">
        <h3 className="text-lg font-semibold text-gray-900 mb-3">About RAG Stages</h3>
        <div className="space-y-3 text-sm text-gray-600">
          <p><strong className="text-gray-900">Embedding:</strong> Convert text into vector representations. Test different models to find the best semantic understanding for your domain.</p>
          <p><strong className="text-gray-900">Retrieval:</strong> Chunk documents, build indices, and tune search parameters to surface the most relevant context.</p>
          <p><strong className="text-gray-900">LLM:</strong> Configure language models and prompts to generate accurate, contextual responses from retrieved information.</p>
        </div>
      </div>
    </div>
  );
};

export default Dashboard;
