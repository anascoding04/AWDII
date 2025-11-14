import { Link } from 'react-router-dom';
import { useState } from 'react';
import { Dna, Search, Bot, BarChart3, Trash2 } from 'lucide-react';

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
    const iconClass = "w-5 h-5";
    switch(type) {
      case 'embedding': return <Dna className={`${iconClass} text-blue-600`} />;
      case 'retrieval': return <Search className={`${iconClass} text-green-600`} />;
      case 'llm': return <Bot className={`${iconClass} text-purple-600`} />;
      default: return <BarChart3 className={`${iconClass} text-gray-600`} />;
    }
  };

  const getIconBgClass = (type) => {
    switch(type) {
      case 'embedding': return 'bg-blue-100';
      case 'retrieval': return 'bg-green-100';
      case 'llm': return 'bg-purple-100';
      default: return 'bg-gray-100';
    }
  };

  const getOptimizationLink = (benchmark) => {
    switch(benchmark.benchmark_type) {
      case 'embedding':
        return `/embedding-benchmarks/${benchmark.id}`;
      case 'retrieval':
        return `/retrieval-benchmarks/${benchmark.id}`;
      case 'llm':
        return `/llm-benchmarks/${benchmark.id}`;
      default:
        return `/dashboard`;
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
    <div className="card flex flex-col justify-between h-full">
      <div>
        <div className="flex justify-between items-start mb-4">
          <div className={`p-2 rounded-lg ${getIconBgClass(benchmark.benchmark_type)}`}>
            {getTypeIcon(benchmark.benchmark_type)}
          </div>
          
          {!showConfirm ? (
            <button
              onClick={() => setShowConfirm(true)}
              className="text-gray-400 hover:text-red-600 hover:bg-red-50 p-1.5 rounded-md transition-colors"
              title="Delete benchmark"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          ) : (
            <div className="flex gap-2 items-center bg-gray-100 p-1.5 rounded-lg">
              <span className="text-xs text-gray-600">Delete?</span>
              <button
                onClick={handleDelete}
                disabled={deleting}
                className="text-red-600 hover:text-red-700 font-medium text-xs"
              >
                {deleting ? '...' : 'Yes'}
              </button>
              <button
                onClick={() => setShowConfirm(false)}
                className="text-gray-600 hover:text-gray-800 font-medium text-xs"
              >
                No
              </button>
            </div>
          )}
        </div>
        
        <h3 className="text-lg font-semibold text-gray-800 mb-1">
          {benchmark.name}
        </h3>
        <p className="text-sm text-gray-500 mb-3">
          Type: {getTypeLabel(benchmark.benchmark_type)}
        </p>
        <p className="text-xs text-gray-400">
          Created: {new Date(benchmark.created_at).toLocaleDateString()}
        </p>
      </div>
      
      <div className="mt-5">
        <Link
          to={getOptimizationLink(benchmark)}
          className="btn btn-secondary w-full"
        >
          View Details
        </Link>
      </div>
    </div>
  );
};

export default BenchmarkCard;
