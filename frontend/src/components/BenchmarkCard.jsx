import { Link } from 'react-router-dom';
import { useState } from 'react';

const BenchmarkCard = ({ benchmark, onDelete }) => {
  const [showConfirm, setShowConfirm] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const getTypeLabel = (type) => {
    switch(type) {
      case 'embedding': return 'Embedding';
      case 'retrieval': return 'Retrieval';
      case 'llm': return 'LLM';
      default: return type;
    }
  };

  const getTypeIcon = (type) => {
    switch(type) {
      case 'embedding': return '🧬';
      case 'retrieval': return '🔍';
      case 'llm': return '🤖';
      default: return '📊';
    }
  };

  const getOptimizationLink = (benchmark) => {
    switch(benchmark.benchmark_type) {
      case 'embedding':
        return `/benchmarks/${benchmark.id}/embedding-optimization`;
      case 'retrieval':
        return `/benchmarks/${benchmark.id}/retrieval-optimization`;
      case 'llm':
        return `/benchmarks/${benchmark.id}/llm-optimization`;
      default:
        return `/benchmarks/${benchmark.id}`;
    }
  };

  const handleDelete = async () => {
    setDeleting(true);
    try {
      await onDelete(benchmark.id);
    } catch (error) {
      console.error('Delete failed:', error);
      setDeleting(false);
      setShowConfirm(false);
    }
  };

  return (
    <div className="card hover:shadow-lg transition-shadow duration-200">
      <div className="flex justify-between items-start mb-4">
        <div>
          <h3 className="text-xl font-semibold text-gray-900 mb-2">
            {benchmark.name}
          </h3>
          <div className="flex items-center gap-2 mb-2">
            <span className="text-2xl">{getTypeIcon(benchmark.benchmark_type)}</span>
            <span className="text-sm font-medium text-primary-600 bg-primary-50 px-2 py-1 rounded">
              {getTypeLabel(benchmark.benchmark_type)}
            </span>
          </div>
          <p className="text-sm text-gray-600">
            Created: {new Date(benchmark.created_at).toLocaleDateString()}
          </p>
        </div>
      </div>
      
      <div className="mt-4 pt-4 border-t border-gray-200">
        <div className="flex justify-between items-center">
          <div className="flex gap-3">
            <Link
              to={`/benchmarks/${benchmark.id}`}
              className="text-primary-600 hover:text-primary-700 font-medium text-sm"
            >
              View Details →
            </Link>
            <Link
              to={getOptimizationLink(benchmark)}
              className="text-green-600 hover:text-green-700 font-medium text-sm"
            >
              Optimize →
            </Link>
          </div>
          
          {!showConfirm ? (
            <button
              onClick={() => setShowConfirm(true)}
              className="text-red-600 hover:text-red-700 font-medium text-sm"
              title="Delete benchmark"
            >
              🗑️ Delete
            </button>
          ) : (
            <div className="flex gap-2 items-center">
              <span className="text-sm text-gray-600">Delete?</span>
              <button
                onClick={handleDelete}
                disabled={deleting}
                className="text-red-600 hover:text-red-700 font-medium text-sm"
              >
                {deleting ? 'Deleting...' : 'Yes'}
              </button>
              <button
                onClick={() => setShowConfirm(false)}
                disabled={deleting}
                className="text-gray-600 hover:text-gray-700 font-medium text-sm"
              >
                No
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default BenchmarkCard;
