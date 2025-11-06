import { useState, useEffect } from 'react';
import { useParams, Link } from 'react-router-dom';
import { benchmarkAPI } from '../api/endpoints';

const LLMOptimization = () => {
  const { id } = useParams();
  const [benchmark, setBenchmark] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    fetchBenchmark();
  }, [id]);

  const fetchBenchmark = async () => {
    try {
      const response = await benchmarkAPI.getById(id);
      setBenchmark(response.data);
      setError('');
    } catch (err) {
      setError('Failed to load benchmark');
      console.error(err);
    } finally {
      setLoading(false);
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

  if (error) {
    return (
      <div className="container mx-auto px-4 py-8 max-w-7xl">
        <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg">
          {error}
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

      <div className="mb-8">
        <div className="flex items-center gap-3 mb-2">
          <span className="text-4xl">🤖</span>
          <h1 className="text-3xl font-bold text-gray-900">{benchmark?.name}</h1>
        </div>
        <p className="text-gray-600">LLM Optimization</p>
      </div>

      <div className="grid gap-6">
        {/* Placeholder sections - you'll add details later */}
        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Model Selection</h2>
          <p className="text-gray-600 mb-4">
            Choose and configure different LLM models for your benchmark.
          </p>
          <div className="bg-gray-50 border border-gray-200 rounded-lg p-6 text-center">
            <p className="text-gray-500">Model configuration coming soon...</p>
          </div>
        </div>

        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Prompt Engineering</h2>
          <p className="text-gray-600 mb-4">
            Test and optimize prompts with different templates and strategies.
          </p>
          <div className="bg-gray-50 border border-gray-200 rounded-lg p-6 text-center">
            <p className="text-gray-500">Prompt templates coming soon...</p>
          </div>
        </div>

        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Parameter Tuning</h2>
          <p className="text-gray-600 mb-4">
            Adjust temperature, top-p, max tokens, and other LLM parameters.
          </p>
          <div className="bg-gray-50 border border-gray-200 rounded-lg p-6 text-center">
            <p className="text-gray-500">Parameter controls coming soon...</p>
          </div>
        </div>

        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Quality Metrics</h2>
          <p className="text-gray-600 mb-4">
            Evaluate response quality, latency, cost, and other metrics.
          </p>
          <div className="bg-gray-50 border border-gray-200 rounded-lg p-6 text-center">
            <p className="text-gray-500">Metrics dashboard coming soon...</p>
          </div>
        </div>

        <div className="card">
          <h2 className="text-xl font-semibold mb-4">A/B Testing</h2>
          <p className="text-gray-600 mb-4">
            Compare different configurations side-by-side.
          </p>
          <div className="bg-gray-50 border border-gray-200 rounded-lg p-6 text-center">
            <p className="text-gray-500">A/B testing interface coming soon...</p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default LLMOptimization;
