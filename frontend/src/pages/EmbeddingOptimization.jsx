import { useState, useEffect } from 'react';
import { useParams, Link } from 'react-router-dom';
import { benchmarkAPI } from '../api/endpoints';

const EmbeddingOptimization = () => {
  const { id } = useParams();
  const [benchmark, setBenchmark] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  
  // Model configuration state
  const [huggingFaceModel, setHuggingFaceModel] = useState('');
  const [chunkSizeMin, setChunkSizeMin] = useState(256);
  const [chunkSizeMax, setChunkSizeMax] = useState(1024);
  const [chunkSizeStep, setChunkSizeStep] = useState(256);
  const [overlapPctMin, setOverlapPctMin] = useState(0);
  const [overlapPctMax, setOverlapPctMax] = useState(20);
  const [overlapPctStep, setOverlapPctStep] = useState(10);
  const [normalizeEmbeddings, setNormalizeEmbeddings] = useState(true);
  const [enableDeduplication, setEnableDeduplication] = useState(false);
  const [dedupStrategy, setDedupStrategy] = useState('exact');
  const [dedupThreshold, setDedupThreshold] = useState(0.95);
  const [savedModel, setSavedModel] = useState('');
  const [savingModel, setSavingModel] = useState(false);
  
  // Document upload state
  const [uploadedFile, setUploadedFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState('');
  const [uploadError, setUploadError] = useState('');
  const [runResult, setRunResult] = useState(null);

  useEffect(() => {
    fetchBenchmark();
  }, [id]);

  const fetchBenchmark = async () => {
    try {
      const response = await benchmarkAPI.getById(id);
      setBenchmark(response.data);
      
      // Load saved configuration
      if (response.data.model_name) {
        setHuggingFaceModel(response.data.model_name);
        setSavedModel(response.data.model_name);
      }
      // Load chunk size range settings
      if (response.data.chunk_size_min) setChunkSizeMin(response.data.chunk_size_min);
      if (response.data.chunk_size_max) setChunkSizeMax(response.data.chunk_size_max);
      if (response.data.chunk_size_step) setChunkSizeStep(response.data.chunk_size_step);
      // Load overlap percentage range settings
      if (response.data.overlap_pct_min !== null && response.data.overlap_pct_min !== undefined) {
        setOverlapPctMin(response.data.overlap_pct_min);
      }
      if (response.data.overlap_pct_max !== null && response.data.overlap_pct_max !== undefined) {
        setOverlapPctMax(response.data.overlap_pct_max);
      }
      if (response.data.overlap_pct_step) setOverlapPctStep(response.data.overlap_pct_step);
      // Load normalization and deduplication settings
      if (response.data.normalize_embeddings !== null && response.data.normalize_embeddings !== undefined) {
        setNormalizeEmbeddings(response.data.normalize_embeddings);
      }
      if (response.data.enable_deduplication !== null && response.data.enable_deduplication !== undefined) {
        setEnableDeduplication(response.data.enable_deduplication);
      }
      if (response.data.dedup_strategy) {
        setDedupStrategy(response.data.dedup_strategy);
      }
      if (response.data.dedup_threshold !== null && response.data.dedup_threshold !== undefined) {
        // Ensure threshold is between 0.0 and 1.0 (convert from percentage if needed)
        const threshold = response.data.dedup_threshold > 1 
          ? response.data.dedup_threshold / 100.0 
          : response.data.dedup_threshold;
        setDedupThreshold(threshold);
      }
      
      setError('');
    } catch (err) {
      setError('Failed to load benchmark');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleSaveConfiguration = async (e) => {
    e.preventDefault();
    if (!huggingFaceModel.trim()) {
      setError('Please enter a model name');
      return;
    }

    // Validate range values
    if (chunkSizeMin > chunkSizeMax) {
      setError('Chunk size minimum must be less than or equal to maximum');
      return;
    }
    if (overlapPctMin > overlapPctMax) {
      setError('Overlap percentage minimum must be less than or equal to maximum');
      return;
    }

    setSavingModel(true);
    setError('');
    setSuccess('');
    
    try {
      // Update benchmark configuration
      // Ensure dedup_threshold is between 0.0 and 1.0
      const thresholdValue = dedupThreshold > 1 ? dedupThreshold / 100.0 : dedupThreshold;
      
      await benchmarkAPI.update(id, {
        model_name: huggingFaceModel,
        chunk_size_min: parseInt(chunkSizeMin) || 256,
        chunk_size_max: parseInt(chunkSizeMax) || 1024,
        chunk_size_step: parseInt(chunkSizeStep) || 256,
        overlap_pct_min: parseInt(overlapPctMin) || 0,
        overlap_pct_max: parseInt(overlapPctMax) || 20,
        overlap_pct_step: parseInt(overlapPctStep) || 10,
        normalize_embeddings: normalizeEmbeddings,
        enable_deduplication: enableDeduplication,
        dedup_strategy: dedupStrategy,
        dedup_threshold: parseFloat(thresholdValue.toFixed(2))
      });
      
      setSavedModel(huggingFaceModel);
      setSuccess('Configuration saved successfully!');
      
      // Refresh benchmark data
      await fetchBenchmark();
    } catch (err) {
      console.error('Full error object:', err);
      console.error('Error response:', err.response);
      console.error('Error response data:', err.response?.data);
      
      let errorMessage = 'Unknown error';
      if (err.response?.data?.detail) {
        if (typeof err.response.data.detail === 'string') {
          errorMessage = err.response.data.detail;
        } else {
          errorMessage = JSON.stringify(err.response.data.detail);
        }
      } else if (err.message) {
        errorMessage = err.message;
      }
      
      setError('Failed to save configuration: ' + errorMessage);
    } finally {
      setSavingModel(false);
    }
  };

  const validateHuggingFaceUrl = (url) => {
    if (!url) return true; // Empty is okay
    return url.includes('huggingface.co/') || url.startsWith('sentence-transformers/');
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    // Validate file type
    const allowedTypes = ['.txt', '.pdf', '.docx'];
    const fileName = file.name.toLowerCase();
    if (!allowedTypes.some(ext => fileName.endsWith(ext))) {
      setUploadError(`Unsupported file type. Allowed: ${allowedTypes.join(', ')}`);
      return;
    }

    // Validate file size (max 10MB)
    const maxSize = 10 * 1024 * 1024;
    if (file.size > maxSize) {
      setUploadError('File too large. Maximum size: 10MB');
      return;
    }

    setUploadedFile(file);
    setUploadError('');
    setRunResult(null);
  };

  const handleRunBenchmark = async () => {
    if (!uploadedFile) {
      setUploadError('Please select a document first');
      return;
    }

    if (!savedModel) {
      setUploadError('Please save your configuration first');
      return;
    }

    setUploading(true);
    setUploadProgress('Uploading document...');
    setUploadError('');
    setRunResult(null);

    try {
      const formData = new FormData();
      formData.append('file', uploadedFile);

      setUploadProgress('Extracting text...');
      
      // Use the API client which handles authentication
      const response = await benchmarkAPI.uploadDocument(id, formData);

      setUploadProgress('Running embedding benchmark...');
      
      setUploadProgress('');
      setRunResult(response.data);
      setUploadedFile(null);
      
      // Reset file input
      const fileInput = document.getElementById('document-upload');
      if (fileInput) fileInput.value = '';

    } catch (err) {
      console.error('Upload error:', err);
      const errorMessage = err.response?.data?.detail || err.message || 'Failed to upload and process document';
      setUploadError(errorMessage);
      setUploadProgress('');
    } finally {
      setUploading(false);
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
          <span className="text-4xl">🧬</span>
          <h1 className="text-3xl font-bold text-gray-900">{benchmark?.name}</h1>
        </div>
        <p className="text-gray-600">Embedding Model Optimization</p>
      </div>

      <div className="grid gap-6">
        {/* Embedding Model Configuration */}
        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Embedding Model Configuration</h2>
          <p className="text-gray-600 mb-4">
            Configure and test different embedding models for your RAG pipeline.
          </p>
          
          {success && (
            <div className="bg-green-50 border border-green-200 text-green-700 px-4 py-3 rounded-lg mb-4">
              {success}
            </div>
          )}

          <form onSubmit={handleSaveConfiguration} className="space-y-6">
            <div>
              <label htmlFor="hf-model" className="block text-sm font-medium text-gray-700 mb-2">
                Hugging Face Model
              </label>
              <input
                id="hf-model"
                type="text"
                value={huggingFaceModel}
                onChange={(e) => setHuggingFaceModel(e.target.value)}
                placeholder="e.g., sentence-transformers/all-MiniLM-L6-v2"
                className="input w-full"
              />
              <p className="text-sm text-gray-500 mt-2">
                Enter a Hugging Face model path or URL:
              </p>
              <ul className="text-sm text-gray-500 mt-1 ml-4 list-disc">
                <li>Model path: <code className="bg-gray-100 px-1 rounded">sentence-transformers/all-MiniLM-L6-v2</code></li>
                <li>Full URL: <code className="bg-gray-100 px-1 rounded">https://huggingface.co/sentence-transformers/all-mpnet-base-v2</code></li>
              </ul>
              {huggingFaceModel && !validateHuggingFaceUrl(huggingFaceModel) && (
                <p className="text-sm text-amber-600 mt-2">
                  ⚠️ This doesn't look like a valid Hugging Face model reference
                </p>
              )}
            </div>

            {/* Chunk Size Range Configuration */}
            <div className="border-t border-gray-200 pt-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4">Chunk Size Range</h3>
              <p className="text-sm text-gray-600 mb-4">
                Define a range of chunk sizes to test. The benchmark will evaluate all sizes from min to max using the specified step.
              </p>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div>
                  <label htmlFor="chunk-size-min" className="block text-sm font-medium text-gray-700 mb-2">
                    Minimum Size
                  </label>
                  <input
                    id="chunk-size-min"
                    type="number"
                    min="50"
                    max="5000"
                    value={chunkSizeMin}
                    onChange={(e) => setChunkSizeMin(parseInt(e.target.value))}
                    className="input w-full"
                  />
                  <p className="text-sm text-gray-500 mt-1">Min: 50 chars</p>
                </div>

                <div>
                  <label htmlFor="chunk-size-max" className="block text-sm font-medium text-gray-700 mb-2">
                    Maximum Size
                  </label>
                  <input
                    id="chunk-size-max"
                    type="number"
                    min="50"
                    max="5000"
                    value={chunkSizeMax}
                    onChange={(e) => setChunkSizeMax(parseInt(e.target.value))}
                    className="input w-full"
                  />
                  <p className="text-sm text-gray-500 mt-1">Max: 5000 chars</p>
                </div>

                <div>
                  <label htmlFor="chunk-size-step" className="block text-sm font-medium text-gray-700 mb-2">
                    Step Size
                  </label>
                  <input
                    id="chunk-size-step"
                    type="number"
                    min="1"
                    max="1000"
                    value={chunkSizeStep}
                    onChange={(e) => setChunkSizeStep(parseInt(e.target.value))}
                    className="input w-full"
                  />
                  <p className="text-sm text-gray-500 mt-1">Increment by</p>
                </div>
              </div>
              <div className="mt-2 p-3 bg-blue-50 border border-blue-200 rounded-lg">
                <p className="text-sm text-blue-800">
                  <strong>Will test {Math.floor((chunkSizeMax - chunkSizeMin) / chunkSizeStep) + 1} chunk sizes:</strong> {chunkSizeMin}, {chunkSizeMin + chunkSizeStep}, ..., {chunkSizeMax}
                </p>
              </div>
            </div>

            {/* Overlap Percentage Range Configuration */}
            <div className="border-t border-gray-200 pt-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4">Overlap Percentage Range</h3>
              <p className="text-sm text-gray-600 mb-4">
                Define overlap as a percentage of chunk size. For each chunk size, all overlap percentages in this range will be tested.
              </p>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div>
                  <label htmlFor="overlap-pct-min" className="block text-sm font-medium text-gray-700 mb-2">
                    Minimum %
                  </label>
                  <input
                    id="overlap-pct-min"
                    type="number"
                    min="0"
                    max="100"
                    value={overlapPctMin}
                    onChange={(e) => setOverlapPctMin(parseInt(e.target.value))}
                    className="input w-full"
                  />
                  <p className="text-sm text-gray-500 mt-1">0% (no overlap)</p>
                </div>

                <div>
                  <label htmlFor="overlap-pct-max" className="block text-sm font-medium text-gray-700 mb-2">
                    Maximum %
                  </label>
                  <input
                    id="overlap-pct-max"
                    type="number"
                    min="0"
                    max="100"
                    value={overlapPctMax}
                    onChange={(e) => setOverlapPctMax(parseInt(e.target.value))}
                    className="input w-full"
                  />
                  <p className="text-sm text-gray-500 mt-1">100% max</p>
                </div>

                <div>
                  <label htmlFor="overlap-pct-step" className="block text-sm font-medium text-gray-700 mb-2">
                    Step %
                  </label>
                  <input
                    id="overlap-pct-step"
                    type="number"
                    min="1"
                    max="50"
                    value={overlapPctStep}
                    onChange={(e) => setOverlapPctStep(parseInt(e.target.value))}
                    className="input w-full"
                  />
                  <p className="text-sm text-gray-500 mt-1">Increment by</p>
                </div>
              </div>
              <div className="mt-2 p-3 bg-blue-50 border border-blue-200 rounded-lg">
                <p className="text-sm text-blue-800">
                  <strong>Will test {Math.floor((overlapPctMax - overlapPctMin) / overlapPctStep) + 1} overlap percentages:</strong> {overlapPctMin}%, {overlapPctMin + overlapPctStep}%, ..., {overlapPctMax}%
                </p>
                <p className="text-sm text-blue-800 mt-1">
                  <strong>Total configurations:</strong> {(Math.floor((chunkSizeMax - chunkSizeMin) / chunkSizeStep) + 1) * (Math.floor((overlapPctMax - overlapPctMin) / overlapPctStep) + 1)} combinations
                </p>
              </div>
            </div>

            {/* Normalization and Deduplication Settings */}
            <div className="border-t border-gray-200 pt-6 space-y-6">
              <h3 className="text-lg font-semibold text-gray-900 mb-4">Advanced Settings</h3>
              
              {/* Normalize Embeddings Toggle */}
              <div className="flex items-start gap-4">
                <div className="flex items-center h-6">
                  <input
                    id="normalize-embeddings"
                    type="checkbox"
                    checked={normalizeEmbeddings}
                    onChange={(e) => setNormalizeEmbeddings(e.target.checked)}
                    className="h-4 w-4 text-primary-600 focus:ring-primary-500 border-gray-300 rounded"
                  />
                </div>
                <div className="flex-1">
                  <label htmlFor="normalize-embeddings" className="block text-sm font-medium text-gray-700 mb-1">
                    Normalize Embeddings
                  </label>
                  <p className="text-sm text-gray-500">
                    Scale embeddings to unit length (L2 normalization). Recommended for most use cases. 
                    Improves cosine similarity calculations and metric scores by ~8-12 points.
                  </p>
                </div>
              </div>

              {/* Enable Deduplication Toggle */}
              <div className="flex items-start gap-4">
                <div className="flex items-center h-6">
                  <input
                    id="enable-deduplication"
                    type="checkbox"
                    checked={enableDeduplication}
                    onChange={(e) => setEnableDeduplication(e.target.checked)}
                    className="h-4 w-4 text-primary-600 focus:ring-primary-500 border-gray-300 rounded"
                  />
                </div>
                <div className="flex-1">
                  <label htmlFor="enable-deduplication" className="block text-sm font-medium text-gray-700 mb-1">
                    Enable Chunk Deduplication
                  </label>
                  <p className="text-sm text-gray-500">
                    Remove duplicate or highly similar text chunks before embedding. 
                    Improves redundancy and compactness scores by ~5-8 points.
                  </p>
                </div>
              </div>

              {/* Deduplication Strategy (only shown when enabled) */}
              {enableDeduplication && (
                <div className="ml-8 space-y-4 p-4 bg-gray-50 rounded-lg border border-gray-200">
                  <div>
                    <label htmlFor="dedup-strategy" className="block text-sm font-medium text-gray-700 mb-2">
                      Deduplication Strategy
                    </label>
                    <select
                      id="dedup-strategy"
                      value={dedupStrategy}
                      onChange={(e) => setDedupStrategy(e.target.value)}
                      className="input w-full"
                    >
                      <option value="exact">Exact Match - Remove identical chunks only</option>
                      <option value="fuzzy">Fuzzy Match - Remove similar chunks (character-based)</option>
                      <option value="embedding">Embedding Match - Remove semantically similar chunks</option>
                    </select>
                    <p className="text-sm text-gray-500 mt-1">
                      {dedupStrategy === 'exact' && 'Fastest. Only removes exact duplicates.'}
                      {dedupStrategy === 'fuzzy' && 'Medium speed. Uses character-level similarity.'}
                      {dedupStrategy === 'embedding' && 'Slowest but most accurate. Uses semantic similarity.'}
                    </p>
                  </div>

                  {/* Threshold slider (only for fuzzy and embedding) */}
                  {(dedupStrategy === 'fuzzy' || dedupStrategy === 'embedding') && (
                    <div>
                      <label htmlFor="dedup-threshold" className="block text-sm font-medium text-gray-700 mb-2">
                        Similarity Threshold: {(dedupThreshold * 100).toFixed(0)}%
                      </label>
                      <input
                        id="dedup-threshold"
                        type="range"
                        min="0.80"
                        max="0.99"
                        step="0.01"
                        value={dedupThreshold}
                        onChange={(e) => setDedupThreshold(parseFloat(e.target.value))}
                        className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-primary-600"
                      />
                      <div className="flex justify-between text-xs text-gray-500 mt-1">
                        <span>80% (More aggressive)</span>
                        <span>99% (More conservative)</span>
                      </div>
                      <p className="text-sm text-gray-500 mt-1">
                        Chunks with similarity ≥ {(dedupThreshold * 100).toFixed(0)}% will be considered duplicates.
                      </p>
                    </div>
                  )}
                </div>
              )}
            </div>

            {savedModel && (
              <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
                <p className="text-sm text-blue-800">
                  <span className="font-semibold">Current configuration:</span>
                  <br />
                  <br />
                  <strong>Model:</strong> {savedModel}
                  <br />
                  <br />
                  <strong>Chunk Size Range:</strong> {benchmark?.chunk_size_min || '?'} to {benchmark?.chunk_size_max || '?'} (step: {benchmark?.chunk_size_step || '?'})
                  <br />
                  <strong>Overlap % Range:</strong> {benchmark?.overlap_pct_min !== null && benchmark?.overlap_pct_min !== undefined ? benchmark.overlap_pct_min : '?'}% to {benchmark?.overlap_pct_max !== null && benchmark?.overlap_pct_max !== undefined ? benchmark.overlap_pct_max : '?'}% (step: {benchmark?.overlap_pct_step || '?'}%)
                  <br />
                  <br />
                  <strong>Normalize Embeddings:</strong> {benchmark?.normalize_embeddings ? '✓ Enabled' : '✗ Disabled'}
                  <br />
                  <strong>Deduplication:</strong> {benchmark?.enable_deduplication ? `✓ Enabled (${benchmark?.dedup_strategy}, ${(benchmark?.dedup_threshold * 100).toFixed(0)}%)` : '✗ Disabled'}
                  <br />
                  <br />
                  <strong>Total Configurations to Test:</strong> {benchmark?.chunk_size_min && benchmark?.chunk_size_max && benchmark?.chunk_size_step && benchmark?.overlap_pct_min !== null && benchmark?.overlap_pct_max !== null && benchmark?.overlap_pct_step ? 
                    (Math.floor((benchmark.chunk_size_max - benchmark.chunk_size_min) / benchmark.chunk_size_step) + 1) * (Math.floor((benchmark.overlap_pct_max - benchmark.overlap_pct_min) / benchmark.overlap_pct_step) + 1) : '?'}
                </p>
              </div>
            )}

            <div className="flex gap-3">
              <button
                type="submit"
                disabled={savingModel || !huggingFaceModel.trim()}
                className="btn btn-primary"
              >
                {savingModel ? 'Saving...' : 'Save Configuration'}
              </button>
              {huggingFaceModel && (
                <button
                  type="button"
                  onClick={() => {
                    setHuggingFaceModel('');
                    setChunkSizeMin(256);
                    setChunkSizeMax(1024);
                    setChunkSizeStep(256);
                    setOverlapPctMin(0);
                    setOverlapPctMax(20);
                    setOverlapPctStep(10);
                    setNormalizeEmbeddings(true);
                    setEnableDeduplication(false);
                    setDedupStrategy('exact');
                    setDedupThreshold(0.95);
                  }}
                  className="btn btn-secondary"
                >
                  Reset to Defaults
                </button>
              )}
            </div>
          </form>

          <div className="mt-6 pt-6 border-t border-gray-200">
            <h3 className="text-sm font-semibold text-gray-900 mb-3">Popular Models</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {[
                { name: 'all-MiniLM-L6-v2', path: 'sentence-transformers/all-MiniLM-L6-v2', desc: 'Fast & efficient' },
                { name: 'all-mpnet-base-v2', path: 'sentence-transformers/all-mpnet-base-v2', desc: 'Best quality' },
                { name: 'all-MiniLM-L12-v2', path: 'sentence-transformers/all-MiniLM-L12-v2', desc: 'Balanced' },
                { name: 'paraphrase-multilingual', path: 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', desc: '50+ languages' },
              ].map((model) => (
                <button
                  key={model.path}
                  type="button"
                  onClick={() => setHuggingFaceModel(model.path)}
                  className="text-left p-3 border border-gray-200 rounded-lg hover:border-primary-500 hover:bg-primary-50 transition-colors"
                >
                  <div className="font-medium text-sm text-gray-900">{model.name}</div>
                  <div className="text-xs text-gray-500">{model.desc}</div>
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Embedding Quality Metrics</h2>
          <p className="text-gray-600 mb-4">
            Computed automatically when running benchmarks. Metrics include:
          </p>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {[
              { name: 'Coverage Score', desc: 'How well embeddings span the semantic space', icon: '📊' },
              { name: 'Redundancy Score', desc: 'Lack of duplicate or redundant embeddings', icon: '🔄' },
              { name: 'Compactness Score', desc: 'Balanced clustering (not too tight/sparse)', icon: '📦' },
              { name: 'Separability Score', desc: 'Clear separation between concepts', icon: '🎯' },
              { name: 'Stability Score', desc: 'Consistency for similar inputs', icon: '⚖️' },
              { name: 'Geometry Score', desc: 'Healthy geometric properties', icon: '📐' }
            ].map((metric) => (
              <div key={metric.name} className="border border-gray-200 rounded-lg p-4">
                <div className="text-2xl mb-2">{metric.icon}</div>
                <div className="font-semibold text-sm text-gray-900 mb-1">{metric.name}</div>
                <div className="text-xs text-gray-600">{metric.desc}</div>
              </div>
            ))}
          </div>
          <div className="mt-4 p-4 bg-blue-50 border border-blue-200 rounded-lg">
            <p className="text-sm text-blue-800">
              <strong>Note:</strong> These metrics are automatically computed when you run a benchmark with this configuration. 
              The final embedding quality score (0-100) is an aggregation of all six metrics.
            </p>
          </div>
        </div>

        {/* Document Upload and Run Section */}
        <div className="card">
          <h2 className="text-xl font-semibold mb-4">🚀 Run Benchmark with Document</h2>
          <p className="text-gray-600 mb-6">
            Upload a document to test your embedding configuration. The system will extract text, chunk it according to your settings, generate embeddings, and compute quality metrics.
          </p>

          {!savedModel && (
            <div className="bg-yellow-50 border border-yellow-200 rounded-lg p-4 mb-4">
              <p className="text-sm text-yellow-800">
                ⚠️ Please save your configuration first before running a benchmark.
              </p>
            </div>
          )}

          <div className="space-y-4">
            {/* File Upload */}
            <div>
              <label htmlFor="document-upload" className="block text-sm font-medium text-gray-700 mb-2">
                Upload Document
              </label>
              <div className="flex items-center gap-4">
                <input
                  id="document-upload"
                  type="file"
                  accept=".txt,.pdf,.docx"
                  onChange={handleFileUpload}
                  disabled={uploading || !savedModel}
                  className="block w-full text-sm text-gray-500
                    file:mr-4 file:py-2 file:px-4
                    file:rounded-lg file:border-0
                    file:text-sm file:font-semibold
                    file:bg-primary-50 file:text-primary-700
                    hover:file:bg-primary-100
                    disabled:opacity-50 disabled:cursor-not-allowed"
                />
              </div>
              <p className="text-sm text-gray-500 mt-2">
                Supported formats: TXT, PDF, DOCX (Max 10MB)
              </p>

              {uploadedFile && (
                <div className="mt-3 p-3 bg-green-50 border border-green-200 rounded-lg">
                  <p className="text-sm text-green-800">
                    <strong>Selected:</strong> {uploadedFile.name} ({(uploadedFile.size / 1024).toFixed(1)} KB)
                  </p>
                </div>
              )}
            </div>

            {/* Run Button */}
            <div>
              <button
                onClick={handleRunBenchmark}
                disabled={!uploadedFile || uploading || !savedModel}
                className="btn btn-primary w-full sm:w-auto"
              >
                {uploading ? (
                  <>
                    <span className="inline-block animate-spin mr-2">⏳</span>
                    {uploadProgress || 'Processing...'}
                  </>
                ) : (
                  <>
                    <span className="mr-2">🚀</span>
                    Run Benchmark
                  </>
                )}
              </button>
            </div>

            {/* Upload Error */}
            {uploadError && (
              <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg">
                {uploadError}
              </div>
            )}

            {/* Results */}
            {runResult && (
              <div className="mt-6 p-6 bg-gradient-to-r from-green-50 to-blue-50 border-2 border-green-200 rounded-lg">
                <h3 className="text-lg font-semibold text-gray-900 mb-4">✅ Benchmark Complete!</h3>
                
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-4">
                  <div className="bg-white p-4 rounded-lg border border-gray-200">
                    <p className="text-sm text-gray-600 mb-1">Document</p>
                    <p className="font-semibold text-gray-900">{runResult.document_name}</p>
                    <p className="text-xs text-gray-500 mt-1">
                      {(runResult.document_size / 1024).toFixed(1)} KB • {runResult.text_length?.toLocaleString()} characters
                    </p>
                  </div>

                  <div className="bg-white p-4 rounded-lg border border-gray-200">
                    <p className="text-sm text-gray-600 mb-1">Embedding Quality Score</p>
                    <p className="text-3xl font-bold text-primary-600">
                      {runResult.embedding_quality_score}/100
                    </p>
                    <p className="text-xs text-gray-500 mt-1">
                      {runResult.status === 'completed' ? 'Optimal configuration found' : runResult.status}
                    </p>
                  </div>
                </div>

                {runResult.results && (() => {
                  try {
                    const results = JSON.parse(runResult.results);
                    return (
                      <div className="bg-white p-4 rounded-lg border border-gray-200">
                        <p className="text-sm font-semibold text-gray-900 mb-2">Optimal Configuration:</p>
                        {results.optimal_config && (
                          <div className="text-sm text-gray-700 space-y-1">
                            <p>• Chunk Size: <strong>{results.optimal_config.chunk_size}</strong> characters</p>
                            <p>• Overlap: <strong>{results.optimal_config.overlap}</strong> characters ({results.optimal_config.overlap_pct}%)</p>
                            <p>• Configurations Tested: <strong>{results.num_configs_tested}</strong></p>
                          </div>
                        )}
                      </div>
                    );
                  } catch (e) {
                    return null;
                  }
                })()}

                <Link
                  to={`/benchmarks/${id}`}
                  className="inline-block mt-4 text-sm text-primary-600 hover:text-primary-700 font-medium"
                >
                  View Detailed Results →
                </Link>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default EmbeddingOptimization;
