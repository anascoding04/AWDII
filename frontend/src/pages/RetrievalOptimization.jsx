import { useState, useEffect } from 'react';
import { useParams, Link } from 'react-router-dom';
import { benchmarkAPI } from '../api/endpoints';

const RetrievalOptimization = () => {
  const { id } = useParams();
  const [benchmark, setBenchmark] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  
  // Retrieval configuration state
  const [topKMin, setTopKMin] = useState(5);
  const [topKMax, setTopKMax] = useState(20);
  const [topKStep, setTopKStep] = useState(5);
  const [similarityMetric, setSimilarityMetric] = useState('cosine');
  const [retrieverModel, setRetrieverModel] = useState('tfidf');
  const [vectorStoreBackend, setVectorStoreBackend] = useState('faiss');
  const [rerankerModel, setRerankerModel] = useState('');
  
  // Chunking configuration state (fixed values for retrieval)
  const [chunkSize, setChunkSize] = useState(512);
  const [overlapPct, setOverlapPct] = useState(10);
  
  // Document upload state
  const [uploadedFile, setUploadedFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [runResult, setRunResult] = useState(null);

  useEffect(() => {
    fetchBenchmark();
  }, [id]);

  const fetchBenchmark = async () => {
    try {
      const response = await benchmarkAPI.getById(id);
      const data = response.data;
      setBenchmark(data);
      
      // Load existing configuration if available
      if (data.top_k_min !== null) setTopKMin(data.top_k_min);
      if (data.top_k_max !== null) setTopKMax(data.top_k_max);
      if (data.top_k_step !== null) setTopKStep(data.top_k_step);
      if (data.similarity_metric) setSimilarityMetric(data.similarity_metric);
      if (data.retriever_model) setRetrieverModel(data.retriever_model);
      if (data.vector_store_backend) setVectorStoreBackend(data.vector_store_backend);
      if (data.reranker_model) setRerankerModel(data.reranker_model);
      if (data.chunk_size_min !== null) setChunkSize(data.chunk_size_min);
      if (data.overlap_pct_min !== null) setOverlapPct(data.overlap_pct_min);
      
      setError('');
    } catch (err) {
      setError('Failed to load benchmark');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleSaveConfig = async () => {
    try {
      setError('');
      setSuccess('');
      await benchmarkAPI.update(id, {
        top_k_min: topKMin,
        top_k_max: topKMax,
        top_k_step: topKStep,
        similarity_metric: similarityMetric,
        retriever_model: retrieverModel,
        vector_store_backend: vectorStoreBackend,
        reranker_model: rerankerModel || null,
        chunk_size_min: chunkSize,
        chunk_size_max: chunkSize,
        chunk_size_step: 128,
        overlap_pct_min: overlapPct,
        overlap_pct_max: overlapPct,
        overlap_pct_step: 10
      });
      setSuccess('Configuration saved successfully!');
      await fetchBenchmark();
    } catch (err) {
      setError('Failed to save configuration');
      console.error(err);
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setUploadedFile(file);
      setRunResult(null);
    }
  };

  const handleRunBenchmark = async () => {
    if (!uploadedFile) {
      setError('Please select a document to upload');
      return;
    }

    try {
      setUploading(true);
      setError('');
      setUploadProgress(0);

      const result = await benchmarkAPI.uploadDocument(id, uploadedFile, (progress) => {
        setUploadProgress(progress);
      });

      setRunResult(result.data);
      setSuccess('Benchmark completed successfully!');
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to run benchmark');
      console.error(err);
    } finally {
      setUploading(false);
      setUploadProgress(0);
    }
  };

  const getTotalConfigurations = () => {
    const topKCount = Math.floor((topKMax - topKMin) / topKStep) + 1;
    return topKCount;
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
          <span className="text-4xl">🔍</span>
          <h1 className="text-3xl font-bold text-gray-900">{benchmark?.name}</h1>
        </div>
        <p className="text-gray-600">Retrieval Optimization</p>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg mb-6">
          {error}
        </div>
      )}
      
      {success && (
        <div className="bg-green-50 border border-green-200 text-green-700 px-4 py-3 rounded-lg mb-6">
          {success}
        </div>
      )}

      <div className="grid gap-6">
        {/* Retrieval Configuration */}
        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Retrieval Configuration</h2>
          <p className="text-gray-600 mb-6">
            Configure retrieval parameters to find the optimal settings for your use case.
          </p>
          
          {/* Top-K Range */}
          <div className="mb-6">
            <h3 className="font-medium mb-3">Top-K Range</h3>
            <p className="text-sm text-gray-600 mb-3">Number of documents to retrieve</p>
            <div className="grid grid-cols-3 gap-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Minimum</label>
                <input
                  type="number"
                  min="1"
                  max="100"
                  value={topKMin}
                  onChange={(e) => setTopKMin(parseInt(e.target.value) || 1)}
                  className="input"
                />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Maximum</label>
                <input
                  type="number"
                  min="1"
                  max="100"
                  value={topKMax}
                  onChange={(e) => setTopKMax(parseInt(e.target.value) || 1)}
                  className="input"
                />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-1">Step</label>
                <input
                  type="number"
                  min="1"
                  max="20"
                  value={topKStep}
                  onChange={(e) => setTopKStep(parseInt(e.target.value) || 1)}
                  className="input"
                />
              </div>
            </div>
          </div>

          {/* Similarity Metric */}
          <div className="mb-6">
            <h3 className="font-medium mb-3">Similarity Metric</h3>
            <select
              value={similarityMetric}
              onChange={(e) => setSimilarityMetric(e.target.value)}
              className="input"
            >
              <option value="cosine">Cosine Similarity</option>
              <option value="dot">Dot Product</option>
              <option value="euclidean">Euclidean Distance</option>
            </select>
          </div>

          {/* Retriever Model */}
          <div className="mb-6">
            <h3 className="font-medium mb-3">Retriever Model</h3>
            <input
              type="text"
              value={retrieverModel}
              onChange={(e) => setRetrieverModel(e.target.value)}
              className="input"
              placeholder="e.g., tfidf"
            />
            <p className="text-sm text-gray-500 mt-1">Currently only TF-IDF is supported</p>
          </div>

          {/* Vector Store Backend */}
          <div className="mb-6">
            <h3 className="font-medium mb-3">Vector Store Backend</h3>
            <select
              value={vectorStoreBackend}
              onChange={(e) => setVectorStoreBackend(e.target.value)}
              className="input"
            >
              <option value="faiss">FAISS</option>
              <option value="sklearn">Scikit-learn</option>
            </select>
          </div>

          {/* Reranker Model (Optional) */}
          <div className="mb-6">
            <h3 className="font-medium mb-3">Reranker Model (Optional)</h3>
            <input
              type="text"
              value={rerankerModel}
              onChange={(e) => setRerankerModel(e.target.value)}
              className="input"
              placeholder="e.g., cross-encoder/ms-marco-MiniLM-L-6-v2"
            />
            <p className="text-sm text-gray-500 mt-1">Not yet implemented</p>
          </div>

          <button onClick={handleSaveConfig} className="btn-primary">
            Save Configuration
          </button>
        </div>

        {/* Chunking Configuration */}
        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Document Chunking</h2>
          <p className="text-gray-600 mb-6">
            Configure how documents are split into chunks for retrieval.
          </p>
          
          <div className="grid grid-cols-2 gap-4 mb-4">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Chunk Size (characters)</label>
              <input
                type="number"
                min="50"
                max="5000"
                value={chunkSize}
                onChange={(e) => setChunkSize(parseInt(e.target.value) || 512)}
                className="input"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">Overlap (%)</label>
              <input
                type="number"
                min="0"
                max="100"
                value={overlapPct}
                onChange={(e) => setOverlapPct(parseInt(e.target.value) || 0)}
                className="input"
              />
            </div>
          </div>
        </div>

        {/* Document Upload & Benchmark Run */}
        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Run Benchmark</h2>
          <p className="text-gray-600 mb-4">
            Upload a document to test retrieval performance with your configuration.
          </p>

          <div className="mb-4">
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Upload Document (TXT, PDF, DOCX)
            </label>
            <input
              type="file"
              accept=".txt,.pdf,.docx"
              onChange={handleFileChange}
              className="block w-full text-sm text-gray-500
                file:mr-4 file:py-2 file:px-4
                file:rounded file:border-0
                file:text-sm file:font-semibold
                file:bg-primary-50 file:text-primary-700
                hover:file:bg-primary-100"
              disabled={uploading}
            />
            {uploadedFile && (
              <p className="mt-2 text-sm text-gray-600">
                Selected: {uploadedFile.name}
              </p>
            )}
          </div>

          <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 mb-4">
            <p className="text-sm text-blue-800">
              <strong>Total Configurations:</strong> {getTotalConfigurations()}
            </p>
            <p className="text-sm text-blue-600 mt-1">
              Testing top-k from {topKMin} to {topKMax} (step: {topKStep})
            </p>
          </div>

          {uploading && (
            <div className="mb-4">
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm text-gray-600">Running benchmark...</span>
                <span className="text-sm text-gray-600">{uploadProgress}%</span>
              </div>
              <div className="w-full bg-gray-200 rounded-full h-2">
                <div
                  className="bg-primary-600 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${uploadProgress}%` }}
                ></div>
              </div>
            </div>
          )}

          <button
            onClick={handleRunBenchmark}
            disabled={!uploadedFile || uploading}
            className="btn-primary disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {uploading ? 'Running Benchmark...' : 'Run Benchmark'}
          </button>
        </div>

        {/* Results */}
        {runResult && (
          <div className="card">
            <h2 className="text-xl font-semibold mb-4">Benchmark Results</h2>
            
            {/* Document Info */}
            <div className="mb-6 p-4 bg-gray-50 rounded-lg">
              <h3 className="font-medium mb-2">Document Information</h3>
              <p className="text-sm text-gray-600">
                <strong>Name:</strong> {runResult.document_name}
              </p>
              <p className="text-sm text-gray-600">
                <strong>Size:</strong> {(runResult.document_size / 1024).toFixed(2)} KB
              </p>
              <p className="text-sm text-gray-600">
                <strong>Text Length:</strong> {runResult.text_length?.toLocaleString()} characters
              </p>
            </div>

            {/* Quality Score */}
            <div className="mb-6">
              <h3 className="font-medium mb-2">Retrieval Quality Score</h3>
              <div className="flex items-center gap-4">
                <div className="text-4xl font-bold text-primary-600">
                  {runResult.retrieval_quality_score || 0}
                </div>
                <div className="text-sm text-gray-600">out of 100</div>
              </div>
            </div>

            {/* Optimal Configuration */}
            {runResult.results && JSON.parse(runResult.results).best_config && (
              <div className="mb-6 p-4 bg-green-50 rounded-lg border border-green-200">
                <h3 className="font-medium mb-2 text-green-800">Optimal Configuration</h3>
                {Object.entries(JSON.parse(runResult.results).best_config).map(([key, value]) => (
                  <p key={key} className="text-sm text-green-700">
                    <strong>{key.replace(/_/g, ' ')}:</strong> {value}
                  </p>
                ))}
              </div>
            )}

            {/* Retrieval Metrics */}
            {runResult.retrieval_metrics && (
              <div>
                <h3 className="font-medium mb-3">Retrieval Metrics</h3>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  {Object.entries(JSON.parse(runResult.retrieval_metrics)).map(([key, value]) => (
                    <div key={key} className="p-3 bg-gray-50 rounded-lg">
                      <p className="text-xs text-gray-600 mb-1">{key.replace(/_/g, ' ')}</p>
                      <p className="text-lg font-semibold">
                        {typeof value === 'number' ? value.toFixed(3) : value}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default RetrievalOptimization;
