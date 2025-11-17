import { useState, useEffect } from 'react';
import { 
  Dna, AlertTriangle, BarChart3, RefreshCw, Package, 
  Ruler, Rocket, Save, Play, Gauge, Layers, SplitSquareVertical
} from 'lucide-react';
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
  const [useLocalModel, setUseLocalModel] = useState(false);
  const [apiUrl, setApiUrl] = useState('http://localhost:11434');
  
  // Run state
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState('');
  const [uploadError, setUploadError] = useState('');
  const [runResult, setRunResult] = useState(null);

  useEffect(() => {
    fetchBenchmark();
    fetchLatestRun();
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
      // Always set use_local_model, even if false (0)
      setUseLocalModel(response.data.use_local_model === true || response.data.use_local_model === 1);
      if (response.data.api_url) {
        setApiUrl(response.data.api_url);
      } else {
        // Reset to default if not set
        setApiUrl('http://localhost:11434');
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

  const normalizeRunResult = (raw) => {
    if (!raw || typeof raw !== 'object') return null;

    // "results" may be a JSON string, a dict with optimal fields, or an array
    let resultsPayload = raw.results;
    if (typeof resultsPayload === 'string') {
      try { resultsPayload = JSON.parse(resultsPayload); } catch { /* ignore parse errors */ }
    }

    // If resultsPayload is an array, we only have per-config entries, look for best
    let nested = null;
    if (resultsPayload && !Array.isArray(resultsPayload) && typeof resultsPayload === 'object') {
      nested = resultsPayload; // expected structure with optimal_config etc.
    }

    // Derive optimal fields from nested payload or top-level
    const optimalConfig = nested?.optimal_config || raw.optimal_config || null;
    const optimalScore = nested?.optimal_score ?? raw.optimal_score ?? null;
    const optimalMetrics = nested?.optimal_metrics || raw.optimal_metrics || null;
    const numConfigs = nested?.num_configs_tested ?? raw.num_configs_tested ?? (Array.isArray(resultsPayload) ? resultsPayload.length : null);
    const warnings = nested?.warnings || optimalMetrics?.warnings || raw.warnings || [];

    // Parse optimal metrics if present (string -> object)
    let optimalMetricsParsed = optimalMetrics;
    if (typeof optimalMetricsParsed === 'string') {
      try { optimalMetricsParsed = JSON.parse(optimalMetricsParsed); } catch { /* ignore */ }
    }

    return {
      ...raw,
      raw_results: resultsPayload,
      optimal_chunk_size: optimalConfig?.chunk_size ?? raw.optimal_chunk_size ?? null,
      optimal_overlap_pct: optimalConfig?.overlap_pct ?? raw.optimal_overlap_pct ?? null,
      best_score: optimalScore ?? raw.best_score ?? null,
      total_configs_tested: numConfigs,
      model_max_seq_length: optimalConfig?.model_max_seq_length ?? raw.model_max_seq_length ?? null,
      warnings,
      optimal_metrics_parsed: optimalMetricsParsed
    };
  };

  const fetchLatestRun = async () => {
    try {
      const response = await benchmarkAPI.getLatestRun(id);
      setRunResult(normalizeRunResult(response.data));
    } catch (err) {
      // No previous run found - this is expected for new benchmarks
    }
  };

  const handleSaveConfiguration = async (e) => {
    e.preventDefault();
    if (!huggingFaceModel.trim()) {
      setError(useLocalModel ? 'Please enter an Ollama model name' : 'Please enter a model name');
      return;
    }

    // Validate range values (convert to numbers for proper comparison)
    if (Number(chunkSizeMin) > Number(chunkSizeMax)) {
      setError('Chunk size minimum must be less than or equal to maximum');
      return;
    }
    if (Number(overlapPctMin) > Number(overlapPctMax)) {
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
      
      const updateData = {
        model_name: huggingFaceModel,
        use_local_model: useLocalModel,
        api_url: apiUrl,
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
      };
      
      await benchmarkAPI.update(id, updateData);
      
      setSavedModel(huggingFaceModel);
      setSuccess('Configuration saved successfully!');
      
      // Refresh benchmark data to ensure UI reflects saved state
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

  const handleRunBenchmark = async () => {
    if (!benchmark?.document_id) {
      setUploadError('This benchmark is not linked to a document. Create it from a document to run directly.');
      return;
    }
    if (!savedModel) {
      setUploadError('Please save your configuration first');
      return;
    }
    setUploading(true);
    setUploadProgress('Running embedding benchmark...');
    setUploadError('');
    setRunResult(null);
    try {
  const response = await benchmarkAPI.createLinkedRun(id);
  setUploadProgress('');
  setRunResult(normalizeRunResult(response.data));
    } catch (err) {
      console.error('Run error:', err);
      const errorMessage = err.response?.data?.detail || err.message || 'Failed to run benchmark';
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
          <div className="p-2 bg-purple-100 rounded-lg"><Dna className="w-8 h-8 text-purple-600" /></div>
          <h1 className="text-3xl font-bold text-gray-900">{benchmark?.name}</h1>
        </div>
        <p className="text-gray-600">Embedding Model Optimization</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Left Column: Configuration */}
        <div className="lg:col-span-2 space-y-6">
          <form onSubmit={handleSaveConfiguration}>
            {/* Model Configuration */}
            <div className="card">
              <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
                <Package className="w-6 h-6 text-gray-600" />
                Model Configuration
              </h2>
              <div className="space-y-4">
                <div className="flex items-center mb-2">
                  <input
                    id="useLocalModel"
                    type="checkbox"
                    checked={useLocalModel}
                    onChange={(e) => setUseLocalModel(e.target.checked)}
                    className="h-4 w-4 text-primary-600 border-gray-300 rounded focus:ring-primary-500"
                  />
                  <label htmlFor="useLocalModel" className="ml-2 block text-sm text-gray-900">
                    Use Local Model (Ollama)
                  </label>
                </div>
                <div>
                  <label htmlFor="huggingFaceModel" className="block text-sm font-medium text-gray-700 mb-1">
                    {useLocalModel ? 'Ollama Model Name' : 'Hugging Face Model'}
                  </label>
                  <input
                    type="text"
                    id="huggingFaceModel"
                    value={huggingFaceModel}
                    onChange={(e) => setHuggingFaceModel(e.target.value)}
                    placeholder={useLocalModel ? 'e.g., llama3.2, mistral, gemma2, nomic-embed-text' : 'e.g., sentence-transformers/all-MiniLM-L6-v2'}
                    className="input w-full"
                  />
                  <p className="text-xs text-gray-500 mt-1">
                    {useLocalModel 
                      ? 'Enter the name of an Ollama embedding model (e.g., nomic-embed-text, mxbai-embed-large). Make sure the model is installed with: ollama pull <model-name>'
                      : 'Enter the name of a model from Hugging Face.'}
                  </p>
                </div>
                {useLocalModel && (
                  <div className="mb-2">
                    <label htmlFor="apiUrl" className="block text-sm font-medium text-gray-700 mb-1">
                      Ollama API URL
                    </label>
                    <input
                      type="text"
                      id="apiUrl"
                      value={apiUrl}
                      onChange={e => setApiUrl(e.target.value)}
                      placeholder="http://localhost:11434"
                      className="input w-full"
                    />
                    <p className="text-xs text-gray-500 mt-1">Set the API URL for your local Ollama server.</p>
                  </div>
                )}
              </div>
            </div>

            {/* Chunking Strategy */}
            <div className="card">
              <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
                <Ruler className="w-6 h-6 text-gray-600" />
                Chunking Strategy
              </h2>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div>
                  <label htmlFor="chunkSizeMin" className="block text-sm font-medium text-gray-700">Min Size</label>
                  <input type="number" id="chunkSizeMin" value={chunkSizeMin} onChange={e => setChunkSizeMin(e.target.value)} className="input w-full" />
                </div>
                <div>
                  <label htmlFor="chunkSizeMax" className="block text-sm font-medium text-gray-700">Max Size</label>
                  <input type="number" id="chunkSizeMax" value={chunkSizeMax} onChange={e => setChunkSizeMax(e.target.value)} className="input w-full" />
                </div>
                <div>
                  <label htmlFor="chunkSizeStep" className="block text-sm font-medium text-gray-700">Step</label>
                  <input type="number" id="chunkSizeStep" value={chunkSizeStep} onChange={e => setChunkSizeStep(e.target.value)} className="input w-full" />
                </div>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-4">
                <div>
                  <label htmlFor="overlapPctMin" className="block text-sm font-medium text-gray-700">Min Overlap %</label>
                  <input type="number" id="overlapPctMin" value={overlapPctMin} onChange={e => setOverlapPctMin(e.target.value)} className="input w-full" />
                </div>
                <div>
                  <label htmlFor="overlapPctMax" className="block text-sm font-medium text-gray-700">Max Overlap %</label>
                  <input type="number" id="overlapPctMax" value={overlapPctMax} onChange={e => setOverlapPctMax(e.target.value)} className="input w-full" />
                </div>
                <div>
                  <label htmlFor="overlapPctStep" className="block text-sm font-medium text-gray-700">Step</label>
                  <input type="number" id="overlapPctStep" value={overlapPctStep} onChange={e => setOverlapPctStep(e.target.value)} className="input w-full" />
                </div>
              </div>
            </div>

            {/* Advanced Options */}
            <div className="card">
              <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
                <Rocket className="w-6 h-6 text-gray-600" />
                Advanced Options
              </h2>
              <div className="space-y-4">
                <div className="flex items-center">
                  <input
                    id="normalizeEmbeddings"
                    type="checkbox"
                    checked={normalizeEmbeddings}
                    onChange={(e) => setNormalizeEmbeddings(e.target.checked)}
                    className="h-4 w-4 text-primary-600 border-gray-300 rounded focus:ring-primary-500"
                  />
                  <label htmlFor="normalizeEmbeddings" className="ml-2 block text-sm text-gray-900">
                    Normalize Embeddings
                  </label>
                </div>
                <div className="flex items-center">
                  <input
                    id="enableDeduplication"
                    type="checkbox"
                    checked={enableDeduplication}
                    onChange={(e) => setEnableDeduplication(e.target.checked)}
                    className="h-4 w-4 text-primary-600 border-gray-300 rounded focus:ring-primary-500"
                  />
                  <label htmlFor="enableDeduplication" className="ml-2 block text-sm text-gray-900">
                    Enable Deduplication
                  </label>
                </div>
                {enableDeduplication && (
                  <div className="pl-6 space-y-4">
                    <div>
                      <label htmlFor="dedupStrategy" className="block text-sm font-medium text-gray-700">Strategy</label>
                      <select id="dedupStrategy" value={dedupStrategy} onChange={e => setDedupStrategy(e.target.value)} className="input w-full">
                        <option value="exact">Exact</option>
                        <option value="semantic">Semantic</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="dedupThreshold" className="block text-sm font-medium text-gray-700">Threshold</label>
                      <input type="number" step="0.01" min="0" max="1" id="dedupThreshold" value={dedupThreshold} onChange={e => setDedupThreshold(e.target.value)} className="input w-full" />
                    </div>
                  </div>
                )}
              </div>
            </div>

            {error && (
              <div className="bg-red-100 border-l-4 border-red-500 text-red-700 p-4 rounded-md" role="alert">
                <p className="font-bold">Error</p>
                <p>{error}</p>
              </div>
            )}
            {success && (
              <div className="bg-green-100 border-l-4 border-green-500 text-green-700 p-4 rounded-md" role="alert">
                <p className="font-bold">Success</p>
                <p>{success}</p>
              </div>
            )}

            <div className="flex justify-end">
              <button type="submit" className="btn btn-primary w-full sm:w-auto" disabled={savingModel}>
                {savingModel ? (
                  <>
                    <RefreshCw className="w-5 h-5 animate-spin" />
                    Saving...
                  </>
                ) : (
                  <>
                    <Save className="w-5 h-5" />
                    Save Configuration
                  </>
                )}
              </button>
            </div>
          </form>
        </div>

        {/* Right Column: Run Benchmark */}
        <div className="space-y-6">
          <div className="card">
            <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
              <Play className="w-6 h-6 text-gray-600" />
              Run Benchmark
            </h2>
            <div className="space-y-4">
              {benchmark?.document_id ? (
                <div className="p-3 rounded-md bg-green-50 text-green-700 text-sm">
                  This benchmark is linked to a document (ID {benchmark.document_id}). The run will use its extracted text.
                </div>
              ) : (
                <div className="p-3 rounded-md bg-yellow-50 text-yellow-700 text-sm">
                  This benchmark is not linked to a document. Create it from a document to run directly.
                </div>
              )}
              <button onClick={handleRunBenchmark} className="btn btn-primary w-full text-lg py-3" disabled={uploading || !savedModel || !benchmark?.document_id}>
                {uploading ? (
                  <>
                    <RefreshCw className="w-5 h-5 animate-spin" />
                    <span>{uploadProgress || 'Running...'}</span>
                  </>
                ) : (
                  <>
                    <Play className="w-5 h-5" />
                    <span>Run Embedding Benchmark</span>
                  </>
                )}
              </button>
              {!savedModel && (
                <div className="flex items-start gap-2 text-yellow-600 p-3 bg-yellow-50 rounded-md">
                  <AlertTriangle className="w-5 h-5 mt-0.5" />
                  <p className="text-sm">You must save the configuration before running a benchmark.</p>
                </div>
              )}
              {uploadError && <p className="text-sm text-red-600 mt-2">{uploadError}</p>}
            </div>
          </div>

          {runResult && (
            <div className="card">
              <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
                <BarChart3 className="w-6 h-6 text-gray-600" />
                Benchmark Results
              </h2>
              <div className="space-y-4">
                {runResult.warnings?.length > 0 && (
                  <div className="p-3 rounded-md bg-amber-50 border border-amber-200 text-amber-800 text-sm space-y-1">
                    {runResult.warnings.map((w,i) => (
                      <div key={i} className="flex items-start gap-2">
                        <AlertTriangle className="w-4 h-4 mt-0.5" />
                        <span>{w}</span>
                      </div>
                    ))}
                  </div>
                )}
                <div className="flex justify-between items-center">
                  <p className="font-medium text-gray-700">Optimal Chunk Size</p>
                  <p className="font-bold text-lg text-primary-600">{runResult.optimal_chunk_size ?? 'N/A'}</p>
                </div>
                <div className="flex justify-between items-center">
                  <p className="font-medium text-gray-700">Optimal Overlap</p>
                  <p className="font-bold text-lg text-primary-600">{runResult.optimal_overlap_pct != null ? `${runResult.optimal_overlap_pct}%` : 'N/A'}</p>
                </div>
                <div className="flex justify-between items-center">
                  <p className="font-medium text-gray-700">Best Score</p>
                  <p className="font-bold text-lg text-green-600">{runResult.best_score != null ? runResult.best_score.toFixed(4) : 'N/A'}</p>
                </div>
                {runResult.model_max_seq_length && (
                  <div className="flex justify-between items-center">
                    <p className="font-medium text-gray-700">Model Max Tokens</p>
                    <p className="font-bold text-lg text-gray-600">{runResult.model_max_seq_length}</p>
                  </div>
                )}
                <div className="text-sm text-gray-500 space-y-1">
                  <p>Total configurations tested: {runResult.total_configs_tested ?? 'N/A'}</p>
                  <p>Time taken: {runResult.total_time ? runResult.total_time.toFixed(2) : (runResult.runtime_seconds ? runResult.runtime_seconds.toFixed(2) : 'N/A')}s</p>
                  {Array.isArray(runResult.raw_results) && (
                    <p className="text-xs text-gray-400">(Raw results array length: {runResult.raw_results.length})</p>
                  )}
                </div>
                {/* Detailed Metric Breakdown */}
                {runResult.optimal_metrics_parsed && (
                  <div className="mt-6">
                    <h3 className="text-sm uppercase tracking-wide text-gray-500 mb-3 flex items-center gap-2">
                      <BarChart3 className="w-4 h-4 text-gray-600" />
                      Metric Breakdown
                    </h3>
                    <div className="grid grid-cols-1 gap-5">
                      {Object.entries(runResult.optimal_metrics_parsed).map(([key, value]) => {
                        // Icon mapping
                        const iconMap = {
                          coverage_score: <Package className="w-5 h-5 text-indigo-600" />,
                          redundancy_score: <RefreshCw className="w-5 h-5 text-pink-600" />,
                          compactness_score: <Ruler className="w-5 h-5 text-teal-600" />,
                          separability_score: <Dna className="w-5 h-5 text-purple-600" />,
                          stability_score: <AlertTriangle className="w-5 h-5 text-amber-600" />,
                          geometry_score: <BarChart3 className="w-5 h-5 text-sky-600" />
                        };
                        const labelMap = {
                          coverage_score: 'Coverage',
                          redundancy_score: 'Redundancy',
                          compactness_score: 'Compactness',
                          separability_score: 'Separability',
                          stability_score: 'Stability',
                          geometry_score: 'Geometry'
                        };
                        const displayValue = typeof value === 'number' ? value.toFixed(3) : 'N/A';
                        return (
                          <div key={key} className="p-4 rounded-md border border-gray-200 bg-white shadow-sm flex items-start gap-3 w-full min-w-0">
                            <div className="flex-shrink-0">{iconMap[key] || <BarChart3 className="w-5 h-5 text-gray-500" />}</div>
                            <div className="flex-1 min-w-0">
                              <p className="text-sm font-medium text-gray-700">{labelMap[key] || key}</p>
                              <p className="text-xs text-gray-500 break-words">Score: <span className="font-semibold text-gray-900">{displayValue}</span></p>
                              <div className="mt-2 h-2 bg-gray-100 rounded overflow-hidden">
                                <div
                                  className="h-2 rounded bg-gradient-to-r from-primary-400 to-primary-600"
                                  style={{ width: `${Math.min(100, Math.max(0, (value || 0) * 100))}%` }}
                                ></div>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default EmbeddingOptimization;
