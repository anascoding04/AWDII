import { useState, useEffect } from 'react';
import { FileText, Dna, Search, MessageSquare, Beaker } from 'lucide-react';
import { useParams, Link, useNavigate } from 'react-router-dom';
import { documentAPI, benchmarkAPI } from '../api/endpoints';

const DocumentDetail = () => {
  const { id } = useParams();
  const navigate = useNavigate();
  const [document, setDocument] = useState(null);
  const [benchmarks, setBenchmarks] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    fetchDocument();
    fetchBenchmarks();
  }, [id]);

  const fetchDocument = async () => {
    try {
      const response = await documentAPI.getById(id);
      setDocument(response.data);
      setError('');
    } catch (err) {
      setError('Failed to load document');
      console.error(err);
    }
  };

  const fetchBenchmarks = async () => {
    try {
      setLoading(true);
      const response = await documentAPI.getBenchmarks(id);
      setBenchmarks(response.data);
      setError('');
    } catch (err) {
      setError('Failed to load benchmarks');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleCreateBenchmark = async (type) => {
    try {
      // Create the benchmark directly and link it to this document
      const defaultNameSuffix =
        type === 'embedding' ? 'Embedding Benchmark' : type === 'retrieval' ? 'Retrieval Benchmark' : 'LLM Benchmark';
      const name = `${document?.filename || 'Document'} - ${defaultNameSuffix}`;
      const payload = {
        name,
        benchmark_type: type,
        document_id: parseInt(id, 10),
      };
      const response = await benchmarkAPI.create(payload);
      const newId = response.data.id;
      const optimizationPath =
        type === 'embedding'
          ? `/benchmarks/${newId}/embedding-optimization`
          : type === 'retrieval'
          ? `/benchmarks/${newId}/retrieval-optimization`
          : `/benchmarks/${newId}/llm-optimization`;
      navigate(optimizationPath);
    } catch (err) {
      console.error('Failed to create benchmark', err);
      setError('Failed to create benchmark');
    }
  };

  const groupedBenchmarks = {
    embedding: benchmarks.filter(b => b.benchmark_type === 'embedding'),
    retrieval: benchmarks.filter(b => b.benchmark_type === 'retrieval'),
    llm: benchmarks.filter(b => b.benchmark_type === 'llm'),
  };

  if (loading && !document) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
          <p className="mt-4 text-gray-600">Loading...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-7xl mx-auto p-4 sm:p-6 lg:p-8">
      {/* Header */}
      <div className="mb-8">
        <div className="flex items-center text-sm text-gray-500 mb-2">
          <Link to="/dashboard" className="hover:text-primary-600">
            Dashboard
          </Link>
          <span className="mx-2">/</span>
          <Link to="/documents" className="hover:text-primary-600">
            Documents
          </Link>
          <span className="mx-2">/</span>
          <span className="font-medium text-gray-700 truncate">{document?.filename}</span>
        </div>
        <div className="flex items-center gap-3">
          <div className="bg-primary-100 p-2 rounded-lg">
            <FileText className="w-6 h-6 text-primary-600" />
          </div>
          <h1 className="text-2xl font-bold text-gray-900 truncate">{document?.filename}</h1>
        </div>
      </div>

      {error && (
        <div className="bg-red-100 border-l-4 border-red-500 text-red-700 p-4 rounded-md mb-6" role="alert">
          <p className="font-bold">Error</p>
          <p>{error}</p>
        </div>
      )}

      {/* Document Info */}
      {document && (
        <div className="card mb-8">
          <h2 className="text-xl font-semibold mb-4 text-gray-800">Document Information</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
            <div>
              <p className="text-sm text-gray-500">File Size</p>
              <p className="font-semibold text-lg text-gray-800">{(document.file_size / 1024).toFixed(2)} KB</p>
            </div>
            <div>
              <p className="text-sm text-gray-500">Characters</p>
              <p className="font-semibold text-lg text-gray-800">{document.character_count?.toLocaleString()}</p>
            </div>
            <div>
              <p className="text-sm text-gray-500">Type</p>
              <p className="font-semibold text-lg text-gray-800">{document.file_type}</p>
            </div>
            <div>
              <p className="text-sm text-gray-500">Uploaded</p>
              <p className="font-semibold text-lg text-gray-800">
                {new Date(document.created_at).toLocaleDateString()}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Create Benchmark Section */}
      <div className="mb-8">
        <h2 className="text-xl font-semibold mb-4 text-gray-800">Create New Benchmark</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div
            onClick={() => handleCreateBenchmark('embedding')}
            className="group card p-6 text-center cursor-pointer hover:shadow-xl hover:-translate-y-1 transition-all duration-300"
          >
            <div className="w-16 h-16 rounded-xl bg-blue-100 flex items-center justify-center mx-auto">
              <Dna className="w-8 h-8 text-blue-600" />
            </div>
            <h3 className="text-lg font-semibold mt-4 text-gray-800">Embedding</h3>
            <p className="text-sm text-gray-500 mt-1">Test embedding model performance.</p>
          </div>
          <div
            onClick={() => handleCreateBenchmark('retrieval')}
            className="group card p-6 text-center cursor-pointer hover:shadow-xl hover:-translate-y-1 transition-all duration-300"
          >
            <div className="w-16 h-16 rounded-xl bg-green-100 flex items-center justify-center mx-auto">
              <Search className="w-8 h-8 text-green-600" />
            </div>
            <h3 className="text-lg font-semibold mt-4 text-gray-800">Retrieval</h3>
            <p className="text-sm text-gray-500 mt-1">Evaluate retrieval system accuracy.</p>
          </div>
          <div
            onClick={() => handleCreateBenchmark('llm')}
            className="group card p-6 text-center cursor-pointer hover:shadow-xl hover:-translate-y-1 transition-all duration-300"
          >
            <div className="w-16 h-16 rounded-xl bg-purple-100 flex items-center justify-center mx-auto">
              <MessageSquare className="w-8 h-8 text-purple-600" />
            </div>
            <h3 className="text-lg font-semibold mt-4 text-gray-800">LLM</h3>
            <p className="text-sm text-gray-500 mt-1">Assess generation quality.</p>
          </div>
        </div>
      </div>

      {/* Benchmarks List */}
      <div className="space-y-10">
        {benchmarks.length > 0 && (
          <h2 className="text-xl font-semibold text-gray-800">Associated Benchmarks</h2>
        )}
        
        {/* Embedding Benchmarks */}
        {groupedBenchmarks.embedding.length > 0 && (
          <div>
            <h3 className="text-lg font-semibold mb-3 flex items-center gap-2 text-gray-700"><Dna className="w-5 h-5 text-blue-600" />Embedding Benchmarks</h3>
            <div className="space-y-3">
              {groupedBenchmarks.embedding.map((benchmark) => (
                <Link
                  key={benchmark.id}
                  to={`/benchmarks/${benchmark.id}/embedding-optimization`}
                  className="card flex items-center justify-between p-4 hover:shadow-md transition-shadow"
                >
                  <div>
                    <h4 className="font-semibold text-gray-800">{benchmark.name}</h4>
                    <p className="text-sm text-gray-500">
                      Created on {new Date(benchmark.created_at).toLocaleDateString()}
                    </p>
                  </div>
                  <div className="text-sm text-gray-500">View Details &rarr;</div>
                </Link>
              ))}
            </div>
          </div>
        )}

        {/* Retrieval Benchmarks */}
        {groupedBenchmarks.retrieval.length > 0 && (
          <div>
            <h3 className="text-lg font-semibold mb-3 flex items-center gap-2 text-gray-700"><Search className="w-5 h-5 text-green-600" />Retrieval Benchmarks</h3>
            <div className="space-y-3">
              {groupedBenchmarks.retrieval.map((benchmark) => (
                <Link
                  key={benchmark.id}
                  to={`/benchmarks/${benchmark.id}/retrieval-optimization`}
                  className="card flex items-center justify-between p-4 hover:shadow-md transition-shadow"
                >
                  <div>
                    <h4 className="font-semibold text-gray-800">{benchmark.name}</h4>
                    <p className="text-sm text-gray-500">
                      Created on {new Date(benchmark.created_at).toLocaleDateString()}
                    </p>
                  </div>
                  <div className="text-sm text-gray-500">View Details &rarr;</div>
                </Link>
              ))}
            </div>
          </div>
        )}

        {/* No Benchmarks */}
        {benchmarks.length === 0 && !loading && (
          <div className="card text-center py-16 border-2 border-dashed">
            <Beaker className="w-12 h-12 mb-4 text-gray-400 mx-auto" />
            <h3 className="text-xl font-semibold text-gray-700 mb-2">
              No Benchmarks Yet
            </h3>
            <p className="text-gray-500">
              Get started by creating a new benchmark for this document.
            </p>
          </div>
        )}
      </div>
    </div>
  );
};

export default DocumentDetail;
