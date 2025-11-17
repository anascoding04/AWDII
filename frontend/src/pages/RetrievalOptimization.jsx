import { useState, useEffect } from 'react';
import { useParams, Link } from 'react-router-dom';
import { benchmarkAPI } from '../api/endpoints';
import { 
  Search, Target, Award, TrendingUp, Zap, Link2, RefreshCw, 
  CheckCircle, XCircle, AlertCircle, Lightbulb, FileText, Laptop,
  BookOpen, Trash2, Plus, Upload, Lock, Save, Play, FileJson,
  ChevronDown, ChevronUp
} from 'lucide-react';

export default function RetrievalOptimization() {
    const [useLocalRetriever, setUseLocalRetriever] = useState(false);
    const [apiUrl, setApiUrl] = useState('http://localhost:11434');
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
  const [vectorStoreBackend, setVectorStoreBackend] = useState('faiss');
  
  // Embedding benchmark linking (REQUIRED for retrieval)
  const [availableEmbeddingBenchmarks, setAvailableEmbeddingBenchmarks] = useState([]);
  const [linkedEmbeddingBenchmarkId, setLinkedEmbeddingBenchmarkId] = useState(null);
  
  // Test questions state
  const [testQuestions, setTestQuestions] = useState([]);
  const [showAddQuestion, setShowAddQuestion] = useState(false);
  const [showBulkImport, setShowBulkImport] = useState(false);
  const [newQuestion, setNewQuestion] = useState('');
  const [newGroundTruth, setNewGroundTruth] = useState('');
  const [bulkQuestionsText, setBulkQuestionsText] = useState('');
  
  // Benchmark run state
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [runResult, setRunResult] = useState(null);
  const [expandedConfigs, setExpandedConfigs] = useState({});

  useEffect(() => {
    fetchBenchmark();
    fetchLatestRun();
    fetchAvailableEmbeddingBenchmarks();
  }, [id]);

  const fetchLatestRun = async () => {
    try {
      const response = await benchmarkAPI.getLatestRun(id);
      setRunResult(response.data);
    } catch (err) {
      // It's okay if there's no run yet - expected for new benchmarks
    }
  };

  const fetchAvailableEmbeddingBenchmarks = async () => {
    try {
      const response = await benchmarkAPI.getEmbeddingBenchmarksWithEmbeddings();
      setAvailableEmbeddingBenchmarks(response.data);
    } catch (err) {
      console.error('Failed to fetch embedding benchmarks:', err);
    }
  };

  const fetchBenchmark = async () => {
    try {
      const response = await benchmarkAPI.getById(id);
      const data = response.data;
      
      if (data.use_local_retriever !== null && data.use_local_retriever !== undefined) {
        setUseLocalRetriever(data.use_local_retriever);
      }
      if (data.api_url) {
        setApiUrl(data.api_url);
      }
      setBenchmark(data);
      
      // Load existing configuration if available
      if (data.top_k_min !== null) setTopKMin(data.top_k_min);
      if (data.top_k_max !== null) setTopKMax(data.top_k_max);
      if (data.top_k_step !== null) setTopKStep(data.top_k_step);
      if (data.similarity_metric) setSimilarityMetric(data.similarity_metric);
      if (data.vector_store_backend) setVectorStoreBackend(data.vector_store_backend);
      if (data.linked_embedding_benchmark_id) {
        setLinkedEmbeddingBenchmarkId(data.linked_embedding_benchmark_id);
      }
      
      // Load test questions if available
      if (data.test_questions) {
        try {
          const parsed = JSON.parse(data.test_questions);
          setTestQuestions(parsed);
        } catch (err) {
          console.error('Failed to parse test questions:', err);
        }
      }
      
      setError('');
    } catch (err) {
      setError('Failed to load benchmark');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleAddQuestion = () => {
    if (!newQuestion.trim() || !newGroundTruth.trim()) {
      setError('Please provide both a question and a ground truth answer');
      return;
    }
    
    const question = {
      question: newQuestion.trim(),
      ground_truth: newGroundTruth.trim()
    };
    
    setTestQuestions([...testQuestions, question]);
    setNewQuestion('');
    setNewGroundTruth('');
    setShowAddQuestion(false);
    setError('');
  };

  const handleRemoveQuestion = (index) => {
    setTestQuestions(testQuestions.filter((_, i) => i !== index));
  };

  const handleBulkImport = () => {
    if (!bulkQuestionsText.trim()) {
      setError('Please provide questions in JSON format');
      return;
    }

    try {
      const parsed = JSON.parse(bulkQuestionsText);
      
      if (!Array.isArray(parsed)) {
        setError('JSON must be an array of question objects');
        return;
      }

      // Validate each question has required fields
      const validQuestions = parsed.filter(q => 
        q.question && q.ground_truth && 
        typeof q.question === 'string' && 
        typeof q.ground_truth === 'string'
      );

      if (validQuestions.length === 0) {
        setError('No valid questions found. Each question must have "question" and "ground_truth" fields');
        return;
      }

      // Add to existing questions
      setTestQuestions([...testQuestions, ...validQuestions]);
      setBulkQuestionsText('');
      setShowBulkImport(false);
      setSuccess(`Successfully imported ${validQuestions.length} questions!`);
      setError('');
      
      // Clear success message after 3 seconds
      setTimeout(() => setSuccess(''), 3000);
    } catch (err) {
      setError('Invalid JSON format. Please check your syntax.');
    }
  };

  const handleSaveConfig = async () => {
    try {
      setError('');
      setSuccess('');
      
      const updateData = {
        top_k_min: topKMin,
        top_k_max: topKMax,
        top_k_step: topKStep,
        similarity_metric: similarityMetric,
        vector_store_backend: vectorStoreBackend,
        linked_embedding_benchmark_id: linkedEmbeddingBenchmarkId,
        test_questions: testQuestions.length > 0 ? JSON.stringify(testQuestions) : null,
        use_local_retriever: useLocalRetriever,
        api_url: apiUrl
      };
      await benchmarkAPI.update(id, updateData);
      setSuccess('Configuration saved successfully!');
      
      // Re-fetch to ensure we have the latest saved data
      await fetchBenchmark();
    } catch (err) {
      setError('Failed to save configuration');
      console.error(err);
    }
  };

  const handleRunBenchmark = async () => {
    if (!linkedEmbeddingBenchmarkId) {
      setError('Please link to an embedding benchmark first');
      return;
    }

    try {
      setUploading(true);
      setError('');
      setSuccess('');
      setUploadProgress(0);

      // Create a run with empty config (uses linked embeddings)
      const result = await benchmarkAPI.createRun(id, {
        config: {}  // Empty config - all settings come from benchmark configuration
      });

      setRunResult(result.data);
      setSuccess('Benchmark completed successfully!');
    } catch (err) {
      console.error('Benchmark error:', err);
      const errorMsg = err.response?.data?.detail || err.message || 'Failed to run benchmark';
      setError(errorMsg);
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
      <div>
        <div className="mb-6">
          <div className="flex items-center mb-2">
            <input
              id="useLocalRetriever"
              type="checkbox"
              checked={useLocalRetriever}
              onChange={e => setUseLocalRetriever(e.target.checked)}
              className="h-4 w-4 text-primary-600 border-gray-300 rounded focus:ring-primary-500"
            />
            <label htmlFor="useLocalRetriever" className="ml-2 block text-sm text-gray-900">
              Use Local Retriever (Ollama)
            </label>
          </div>
          {useLocalRetriever && (
            <div className="mb-2">
              <label htmlFor="retrieverApiUrl" className="block text-sm font-medium text-gray-700 mb-1">
                Ollama API URL
              </label>
              <input
                type="text"
                id="retrieverApiUrl"
                value={apiUrl}
                onChange={e => setApiUrl(e.target.value)}
                placeholder="http://localhost:11434"
                className="input w-full"
              />
              <p className="text-xs text-gray-500 mt-1">Set the API URL for your local Ollama server.</p>
            </div>
          )}
        </div>
        <div className="flex items-center justify-center min-h-screen">
          <div className="text-center">
            <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
            <p className="mt-4 text-gray-600">Loading benchmark...</p>
          </div>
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
          <div className="p-2 bg-cyan-100 rounded-lg">
            <Search className="w-8 h-8 text-cyan-600" />
          </div>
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

          {/* Retriever Model - Auto-detected from Embedding Benchmark */}
          <div className="mb-6 p-4 bg-blue-50 border border-blue-200 rounded-lg">
            <h3 className="font-medium mb-2 flex items-center gap-2">
              <Link2 className="w-5 h-5 text-blue-600" />
              Retriever Model (Auto-detected)
            </h3>
            <p className="text-sm text-gray-700 mb-3">
              The retriever automatically uses the <strong>same embedding model</strong> from your linked embedding benchmark to ensure dimension consistency and avoid mismatches.
            </p>
            <div className="p-3 bg-white border border-blue-300 rounded">
              <p className="text-sm font-mono text-gray-800">
                {linkedEmbeddingBenchmarkId ? (
                  <>
                    <span className="text-blue-600">✓</span> Model will be inherited from linked embedding benchmark
                    {useLocalRetriever && (
                      <span className="block mt-2 text-xs text-gray-600">
                        Using Ollama model from linked benchmark (same model name and API URL)
                      </span>
                    )}
                  </>
                ) : (
                  <>
                    <span className="text-gray-400">○</span> Link an embedding benchmark to see the model
                  </>
                )}
              </p>
            </div>
            <p className="text-xs text-gray-600 mt-2">
              💡 This prevents dimension mismatch errors (e.g., 384-dim embeddings vs 1024-dim queries)
              {useLocalRetriever && (
                <span className="block mt-1">
                  Note: When using local retriever, make sure the linked embedding benchmark uses the same Ollama model name.
                </span>
              )}
            </p>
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

          <button onClick={handleSaveConfig} className="btn-primary w-full">
            <Save className="w-5 h-5" />
            Save Configuration
          </button>
        </div>

        {/* Embedding Benchmark Linking - REQUIRED */}
        <div className="card bg-gradient-to-br from-blue-50 to-indigo-50 border-2 border-blue-200">
          <div className="flex items-center gap-2 mb-4">
            <Link2 className="w-6 h-6 text-blue-600" />
            <h2 className="text-xl font-semibold">Link to Embedding Benchmark</h2>
            <span className="ml-auto px-3 py-1 bg-red-100 text-red-700 text-xs font-bold rounded-full">REQUIRED</span>
          </div>
          <p className="text-gray-700 mb-6">
            Retrieval benchmarks use embeddings from existing embedding benchmarks. Select which embedding benchmark to use for retrieval testing.
          </p>
          
          <div className="mb-4">
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Select Embedding Benchmark <span className="text-red-600">*</span>
            </label>
            <select
              value={linkedEmbeddingBenchmarkId || ''}
              onChange={(e) => setLinkedEmbeddingBenchmarkId(parseInt(e.target.value) || null)}
              className="input"
              required
            >
              <option value="">-- Select a benchmark --</option>
              {availableEmbeddingBenchmarks.map((b) => (
                <option key={b.id} value={b.id}>
                  {b.name} (Created: {new Date(b.created_at).toLocaleDateString()})
                </option>
              ))}
            </select>
            
            {linkedEmbeddingBenchmarkId && (
              <div className="mt-3 p-3 bg-green-100 border border-green-300 rounded-lg flex items-start gap-2">
                <CheckCircle className="w-5 h-5 text-green-600 flex-shrink-0 mt-0.5" />
                <p className="text-sm text-green-800">
                  <strong>Linked!</strong> The retrieval benchmark will use pre-computed embeddings from the selected embedding benchmark.
                </p>
              </div>
            )}
            
            {availableEmbeddingBenchmarks.length === 0 && (
              <div className="mt-3 p-3 bg-red-50 border border-red-200 rounded-lg flex items-start gap-2">
                <XCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
                <div className="flex-1">
                  <p className="text-sm text-red-800">
                    <strong>No embedding benchmarks available.</strong> You must create and run an embedding benchmark first before creating a retrieval benchmark.
                  </p>
                  <Link to="/dashboard" className="text-sm text-red-700 underline mt-2 inline-block">
                    Go to Dashboard to create an embedding benchmark →
                  </Link>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Test Questions Management */}
        <div className="card bg-gradient-to-br from-purple-50 to-pink-50 border-2 border-purple-200">
          <div className="flex items-center gap-2 mb-4">
            <AlertCircle className="w-6 h-6 text-purple-600" />
            <h2 className="text-xl font-semibold">Test Questions & Ground Truth</h2>
          </div>
          <p className="text-gray-700 mb-6">
            Add custom test questions with known relevant chunks and relevance scores for more accurate retrieval evaluation.
          </p>
          
          {testQuestions.length === 0 && (
            <div className="mb-4 p-4 bg-purple-100 border border-purple-300 rounded-lg flex items-start gap-2">
              <Lightbulb className="w-5 h-5 text-purple-600 flex-shrink-0 mt-0.5" />
              <p className="text-sm text-purple-800">
                No test questions added yet. The benchmark will use synthetic queries. Add custom questions for better evaluation.
              </p>
            </div>
          )}

          {testQuestions.length > 0 && (
            <div className="mb-4 space-y-3">
              {testQuestions.map((q, index) => (
                <div key={index} className="p-4 bg-white border border-purple-200 rounded-lg">
                  <div className="flex justify-between items-start mb-2">
                    <p className="font-medium text-gray-900 flex-1">{q.question}</p>
                    <button
                      onClick={() => handleRemoveQuestion(index)}
                      className="ml-2 text-red-600 hover:text-red-700 p-1 hover:bg-red-50 rounded transition-colors"
                      title="Remove question"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                  <p className="text-sm text-gray-600">
                    <strong>Ground Truth:</strong> {q.ground_truth.substring(0, 100)}{q.ground_truth.length > 100 ? '...' : ''}
                  </p>
                </div>
              ))}
            </div>
          )}

          {!showAddQuestion && !showBulkImport && (
            <div className="flex gap-3">
              <button
                onClick={() => setShowAddQuestion(true)}
                className="btn-secondary flex items-center gap-2"
              >
                <Plus className="w-4 h-4" />
                Add Single Question
              </button>
              <button
                onClick={() => setShowBulkImport(true)}
                className="btn-primary flex items-center gap-2"
              >
                <Upload className="w-4 h-4" />
                Bulk Import (JSON)
              </button>
            </div>
          )}

          {showAddQuestion && (
            <div className="mt-4 p-4 bg-white border-2 border-purple-300 rounded-lg">
              <h3 className="font-medium mb-3">Add New Test Question</h3>
              
              <div className="mb-3">
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Question
                </label>
                <textarea
                  value={newQuestion}
                  onChange={(e) => setNewQuestion(e.target.value)}
                  className="input"
                  rows="2"
                  placeholder="e.g., What are the three primary service models in cloud computing?"
                />
              </div>

              <div className="mb-4">
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  Ground Truth Answer
                </label>
                <textarea
                  value={newGroundTruth}
                  onChange={(e) => setNewGroundTruth(e.target.value)}
                  className="input"
                  rows="3"
                  placeholder="e.g., The three primary service models are Infrastructure as a Service (IaaS), Platform as a Service (PaaS), and Software as a Service (SaaS)."
                />
                <p className="text-xs text-gray-500 mt-1">
                  The expected correct answer. The system will find chunks similar to this answer.
                </p>
              </div>

              <div className="flex gap-3">
                <button onClick={handleAddQuestion} className="btn-primary">
                  <CheckCircle className="w-4 h-4" />
                  Add Question
                </button>
                <button
                  onClick={() => {
                    setShowAddQuestion(false);
                    setNewQuestion('');
                    setNewGroundTruth('');
                  }}
                  className="btn-secondary"
                >
                  <XCircle className="w-4 h-4" />
                  Cancel
                </button>
              </div>
            </div>
          )}

          {showBulkImport && (
            <div className="mt-4 p-4 bg-white border-2 border-purple-300 rounded-lg">
              <h3 className="font-medium mb-3">Bulk Import Questions (JSON)</h3>
              <p className="text-sm text-gray-600 mb-3">
                Paste an array of question objects. Each question must have "question" and "ground_truth" fields.
              </p>
              
              <div className="mb-3 p-3 bg-gray-50 border border-gray-300 rounded text-xs font-mono">
                <div className="text-gray-700">Example format:</div>
                <pre className="mt-1 text-gray-600">{`[
  {
    "question": "What is AI?",
    "ground_truth": "Artificial intelligence is..."
  },
  {
    "question": "What is ML?",
    "ground_truth": "Machine learning is..."
  }
]`}</pre>
              </div>

              <div className="mb-4">
                <label className="block text-sm font-medium text-gray-700 mb-1">
                  JSON Array of Questions
                </label>
                <textarea
                  value={bulkQuestionsText}
                  onChange={(e) => setBulkQuestionsText(e.target.value)}
                  className="input font-mono text-sm"
                  rows="10"
                  placeholder="Paste JSON array here..."
                />
              </div>

              <div className="flex gap-3">
                <button onClick={handleBulkImport} className="btn-primary">
                  <FileJson className="w-4 h-4" />
                  Import Questions
                </button>
                <button
                  onClick={() => {
                    setShowBulkImport(false);
                    setBulkQuestionsText('');
                  }}
                  className="btn-secondary"
                >
                  <XCircle className="w-4 h-4" />
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Metrics Explanation */}
        <div className="card bg-gradient-to-br from-cyan-50 to-blue-50 border-2 border-cyan-200">
          <div className="flex items-center gap-2 mb-4">
            <BookOpen className="w-6 h-6 text-cyan-600" />
            <h2 className="text-xl font-semibold">Understanding Retrieval Metrics</h2>
          </div>
          <p className="text-gray-700 mb-4">
            The system evaluates retrieval quality using multiple metrics, averaged across all your test questions:
          </p>
          
          <div className="grid md:grid-cols-2 gap-4 text-sm">
            <div className="p-3 bg-white rounded-lg border border-cyan-200">
              <p className="font-semibold text-cyan-800 mb-1"><Target className="w-4 h-4 inline mr-1" />F1 Score@k</p>
              <p className="text-gray-600">Harmonic mean of precision and recall - balances quality vs quantity (0-1, higher is better)</p>
              <p className="text-xs text-gray-500 mt-1 italic">• Precision: % of retrieved docs that are relevant</p>
              <p className="text-xs text-gray-500 italic">• Recall: % of relevant docs that were retrieved</p>
            </div>
            <div className="p-3 bg-white rounded-lg border border-cyan-200">
              <p className="font-semibold text-cyan-800 mb-1"><Award className="w-4 h-4 inline mr-1" />MRR (Mean Reciprocal Rank)</p>
              <p className="text-gray-600">Position of the first relevant result (1.0 = first position, 0.5 = second, etc.)</p>
            </div>
            <div className="p-3 bg-white rounded-lg border border-cyan-200">
              <p className="font-semibold text-cyan-800 mb-1"><TrendingUp className="w-4 h-4 inline mr-1" />nDCG@k</p>
              <p className="text-gray-600">Rewards relevant results appearing higher in ranking (0-1, higher is better)</p>
            </div>
            <div className="p-3 bg-white rounded-lg border border-cyan-200">
              <p className="font-semibold text-cyan-800 mb-1"><CheckCircle className="w-4 h-4 inline mr-1" />Hit Rate@k</p>
              <p className="text-gray-600">Whether at least one relevant document was found (0% or 100%)</p>
            </div>
            <div className="p-3 bg-white rounded-lg border border-cyan-200">
              <p className="font-semibold text-cyan-800 mb-1"><Link2 className="w-4 h-4 inline mr-1" />Average Similarity</p>
              <p className="text-gray-600">Average relevance score of retrieved documents (0-1, higher is better)</p>
            </div>
            <div className="p-3 bg-white rounded-lg border border-cyan-200">
              <p className="font-semibold text-cyan-800 mb-1"><RefreshCw className="w-4 h-4 inline mr-1" />Redundancy</p>
              <p className="text-gray-600">Semantic overlap between results (0-1, lower means more diverse results)</p>
            </div>
            <div className="p-3 bg-white rounded-lg border border-cyan-200">
              <p className="font-semibold text-cyan-800 mb-1"><Zap className="w-4 h-4 inline mr-1" />Latency</p>
              <p className="text-gray-600">Time to retrieve results (milliseconds, lower is better)</p>
            </div>
          </div>
          
          <div className="mt-4 p-3 bg-cyan-100 border border-cyan-300 rounded-lg">
            <p className="text-sm text-cyan-900">
              <strong><Lightbulb className="w-4 h-4 inline mr-1" />Tip:</strong> The final Quality Score combines all metrics into a single 0-100 score. 
              Add multiple test questions for more accurate evaluation!
            </p>
          </div>
        </div>

        {/* Benchmark Run */}
        <div className="card">
          <h2 className="text-xl font-semibold mb-4">Run Benchmark</h2>
          
          {!linkedEmbeddingBenchmarkId ? (
            <div className="p-4 bg-yellow-50 border border-yellow-200 rounded-lg mb-4">
              <p className="text-sm text-yellow-800">
                <AlertCircle className="w-4 h-4 inline mr-1" /><strong>Please link to an embedding benchmark first.</strong> Retrieval benchmarks use pre-computed embeddings from embedding benchmarks.
              </p>
            </div>
          ) : (
            <>
              <p className="text-gray-600 mb-4">
                The benchmark will use embeddings from the linked embedding benchmark to test retrieval performance.
                {testQuestions.length > 0 && (
                  <span className="block mt-2 text-green-700 font-medium">
                    <CheckCircle className="w-4 h-4 inline mr-1" />{testQuestions.length} test question{testQuestions.length > 1 ? 's' : ''} will be used for evaluation
                  </span>
                )}
                {testQuestions.length === 0 && (
                  <span className="block mt-2 text-blue-700 font-medium">
                    <AlertCircle className="w-4 h-4 inline mr-1" />No test questions added. The system will use synthetic queries for evaluation.
                  </span>
                )}
              </p>

              <div className="p-4 bg-blue-50 border border-blue-200 rounded-lg mb-4">
                <p className="text-sm text-blue-800">
                  <strong><FileText className="w-4 h-4 inline mr-1" />Embeddings Source:</strong> Using embeddings from linked benchmark
                </p>
                <p className="text-sm text-blue-600 mt-1">
                  <strong><Target className="w-4 h-4 inline mr-1" />Configurations to Test:</strong> {getTotalConfigurations()}
                </p>
                <p className="text-sm text-blue-600 mt-1">
                  Testing top-k from {topKMin} to {topKMax} (step: {topKStep}) with {similarityMetric} similarity
                </p>
              </div>

              <div className="mb-4 p-3 bg-yellow-50 border border-yellow-200 rounded-lg">
                <p className="text-sm text-yellow-800">
                  <Lightbulb className="w-4 h-4 inline mr-1" /><strong>Important:</strong> Make sure to click "Save Configuration" before running the benchmark!
                </p>
              </div>
            </>
          )}

          <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 mb-4">
            <p className="text-sm text-blue-800">
              <strong>Total Configurations:</strong> {getTotalConfigurations()}
            </p>
            <p className="text-sm text-blue-600 mt-1">
              Testing top-k from {topKMin} to {topKMax} (step: {topKStep})
            </p>
          </div>

          {error && (
            <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg mb-4">
              <strong>Error:</strong> {error}
            </div>
          )}
          
          {success && (
            <div className="bg-green-50 border border-green-200 text-green-700 px-4 py-3 rounded-lg mb-4">
              {success}
            </div>
          )}

          {uploading && (
            <div className="mb-4">
              <div className="flex items-center justify-between mb-2">
                <span className="text-sm text-gray-600">Running benchmark...</span>
                <span className="text-sm text-gray-600">Processing...</span>
              </div>
              <div className="w-full bg-gray-200 rounded-full h-2">
                <div className="bg-primary-600 h-2 rounded-full animate-pulse"></div>
              </div>
            </div>
          )}

          <button
            onClick={handleRunBenchmark}
            disabled={!linkedEmbeddingBenchmarkId || uploading}
            className="btn-primary disabled:opacity-50 disabled:cursor-not-allowed w-full text-lg py-3"
          >
            {uploading ? (
              <>
                <RefreshCw className="w-5 h-5 animate-spin" />
                Running Benchmark...
              </>
            ) : (
              <>
                <Play className="w-5 h-5" />
                Run Retrieval Benchmark
              </>
            )}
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

            {/* Quality Scores */}
            <div className="mb-6">
              <h3 className="font-medium mb-3"><FileText className="w-4 h-4 inline mr-1" />Overall Scores</h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {/* Quality Score (No Latency) */}
                <div className="p-4 bg-gradient-to-br from-blue-50 to-indigo-50 rounded-lg border border-blue-200">
                  <p className="text-sm font-medium text-gray-700 mb-2">Quality Score</p>
                  <div className="flex items-baseline gap-2">
                    <div className="text-4xl font-bold text-blue-600">
                      {runResult.results && JSON.parse(runResult.results).quality_score_only 
                        ? Math.round(JSON.parse(runResult.results).quality_score_only)
                        : runResult.retrieval_quality_score || 0}
                    </div>
                    <div className="text-sm text-gray-600">/ 100</div>
                  </div>
                  <p className="text-xs text-gray-600 mt-2">
                    Pure retrieval quality (excludes latency)
                  </p>
                </div>

                {/* Performance Score (With Latency) */}
                <div className="p-4 bg-gradient-to-br from-green-50 to-emerald-50 rounded-lg border border-green-200">
                  <p className="text-sm font-medium text-gray-700 mb-2">Performance Score</p>
                  <div className="flex items-baseline gap-2">
                    <div className="text-4xl font-bold text-green-600">
                      {runResult.results && JSON.parse(runResult.results).performance_score_with_latency 
                        ? Math.round(JSON.parse(runResult.results).performance_score_with_latency)
                        : 'N/A'}
                    </div>
                    <div className="text-sm text-gray-600">/ 100</div>
                  </div>
                  <p className="text-xs text-gray-600 mt-2">
                    Quality (70%) + Speed (30%)
                  </p>
                </div>
              </div>
              <p className="text-xs text-gray-500 mt-2">
                <Lightbulb className="w-4 h-4 inline mr-1" /><strong>Quality Score</strong> focuses on accuracy. <strong>Performance Score</strong> balances accuracy with speed.
              </p>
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
              <div className="p-4 bg-white rounded-lg border border-gray-200">
                <h3 className="font-medium mb-3"><FileText className="w-4 h-4 inline mr-1" />Detailed Retrieval Metrics (Averaged Across All Test Questions)</h3>
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {(() => {
                    const metrics = JSON.parse(runResult.retrieval_metrics);
                    const metricInfo = {
                      recall_at_k: {
                        label: 'Recall@k',
                        description: 'Fraction of relevant documents retrieved',
                        icon: '🎯',
                        format: (v) => (v * 100).toFixed(1) + '%'
                      },
                      precision_at_k: {
                        label: 'Precision@k',
                        description: 'Fraction of retrieved docs that are relevant',
                        icon: '✓',
                        format: (v) => (v * 100).toFixed(1) + '%'
                      },
                      f1_at_k: {
                        label: 'f1_at_k',
                        description: 'Harmonic mean of precision and recall',
                        icon: '📊',
                        format: (v) => v.toFixed(3)
                      },
                      mrr: {
                        label: 'MRR',
                        description: 'Mean Reciprocal Rank - Position of first relevant doc',
                        icon: '🥇',
                        format: (v) => v.toFixed(3)
                      },
                      ndcg_at_k: {
                        label: 'nDCG@k',
                        description: 'Normalized Discounted Cumulative Gain',
                        icon: '📈',
                        format: (v) => v.toFixed(3)
                      },
                      hit_rate_at_k: {
                        label: 'Hit Rate@k',
                        description: 'Whether at least one relevant doc was found',
                        icon: '🎪',
                        format: (v) => (v * 100).toFixed(0) + '%'
                      },
                      average_similarity: {
                        label: 'Avg Similarity',
                        description: 'Average similarity score of retrieved docs',
                        icon: '🔗',
                        format: (v) => v.toFixed(3)
                      },
                      redundancy: {
                        label: 'Redundancy',
                        description: 'Semantic overlap between results (lower is better)',
                        icon: '🔄',
                        format: (v) => v.toFixed(3)
                      },
                      latency_ms: {
                        label: 'Latency',
                        description: 'Average retrieval time',
                        icon: '⚡',
                        format: (v) => v.toFixed(1) + ' ms'
                      }
                    };

                    return Object.entries(metrics)
                      .filter(([key]) => key !== 'recall_at_k' && key !== 'precision_at_k') // Hide recall and precision
                      .map(([key, value]) => {
                        const info = metricInfo[key] || {
                          label: key,
                          description: '',
                          icon: '📊',
                          format: (v) => v.toString()
                        };
                        
                        return (
                          <div key={key} className="p-4 bg-gradient-to-br from-blue-50 to-indigo-50 rounded-lg border border-blue-200">
                            <div className="flex items-center gap-2 mb-2">
                              <span className="text-2xl">{info.icon}</span>
                              <div>
                                <p className="text-sm font-semibold text-gray-900">{info.label}</p>
                                <p className="text-xs text-gray-600">{info.description}</p>
                              </div>
                            </div>
                            <p className="text-2xl font-bold text-primary-600 mt-2">
                              {info.format(value)}
                            </p>
                            {/* Show precision and recall as comments below F1 */}
                            {key === 'f1_at_k' && (
                              <div className="mt-2 pt-2 border-t border-blue-200">
                                <p className="text-xs text-gray-600 italic">
                                  Precision: {(metrics.precision_at_k * 100).toFixed(1)}% • Recall: {(metrics.recall_at_k * 100).toFixed(1)}%
                                </p>
                              </div>
                            )}
                          </div>
                        );
                      });
                  })()}
                </div>
              </div>
            )}

            {/* Detailed Results - All Configurations Tested */}
            {runResult.results && (() => {
              try {
                const results = JSON.parse(runResult.results);
                if (results.all_results && results.all_results.length > 0) {
                  return (
                    <div className="mt-6 p-4 bg-white rounded-lg border border-gray-200">
                      <h3 className="font-medium mb-3">
                        <Search className="w-4 h-4 inline mr-1" />
                        Detailed Results - All Configurations Tested ({results.all_results.length} configs)
                      </h3>
                      <div className="space-y-4">
                        {results.all_results.map((result, idx) => {
                          const configKey = `config_${idx}`;
                          const isExpanded = expandedConfigs[configKey];
                          const config = result.config;
                          const metrics = result.metrics;
                          const detailedResults = result.detailed_results || [];
                          
                          return (
                            <div key={idx} className="border border-gray-300 rounded-lg overflow-hidden">
                              {/* Configuration Header - Clickable */}
                              <button
                                onClick={() => setExpandedConfigs(prev => ({ ...prev, [configKey]: !prev[configKey] }))}
                                className="w-full p-4 bg-gradient-to-r from-gray-50 to-gray-100 hover:from-gray-100 hover:to-gray-150 flex items-center justify-between transition-colors"
                              >
                                <div className="flex items-center gap-4">
                                  <div className="text-lg font-bold text-gray-700">#{idx + 1}</div>
                                  <div className="text-left">
                                    <div className="font-medium text-gray-900">
                                      top_k={config.top_k} • {config.similarity_metric} • {config.vector_store_backend}
                                    </div>
                                    <div className="text-sm text-gray-600">
                                      F1: {(metrics.f1_at_k * 100).toFixed(1)}% • MRR: {metrics.mrr.toFixed(3)} • nDCG: {metrics.ndcg_at_k.toFixed(3)}
                                    </div>
                                  </div>
                                </div>
                                {isExpanded ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
                              </button>

                              {/* Expanded Details */}
                              {isExpanded && (
                                <div className="p-4 bg-white border-t border-gray-300">
                                  {/* Metric Calculations */}
                                  <div className="mb-4 p-3 bg-blue-50 rounded border border-blue-200">
                                    <h4 className="font-semibold text-blue-900 mb-2">📊 Metric Calculations (Averaged)</h4>
                                    <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-sm">
                                      <div><strong>Recall:</strong> {(metrics.recall_at_k * 100).toFixed(1)}%</div>
                                      <div><strong>Precision:</strong> {(metrics.precision_at_k * 100).toFixed(1)}%</div>
                                      <div><strong>F1 Score:</strong> {(metrics.f1_at_k * 100).toFixed(1)}%</div>
                                      <div><strong>MRR:</strong> {metrics.mrr.toFixed(3)}</div>
                                      <div><strong>nDCG@k:</strong> {metrics.ndcg_at_k.toFixed(3)}</div>
                                      <div><strong>Hit Rate:</strong> {(metrics.hit_rate_at_k * 100).toFixed(0)}%</div>
                                      <div><strong>Avg Similarity:</strong> {metrics.average_similarity.toFixed(3)}</div>
                                      <div><strong>Redundancy:</strong> {metrics.redundancy.toFixed(3)}</div>
                                      <div><strong>Latency:</strong> {metrics.latency_ms.toFixed(1)} ms</div>
                                    </div>
                                  </div>

                                  {/* Query-by-Query Results */}
                                  {detailedResults.length > 0 && (
                                    <div>
                                      <h4 className="font-semibold text-gray-900 mb-3">🔍 Query-by-Query Results</h4>
                                      <div className="space-y-4">
                                        {detailedResults.map((queryResult, qIdx) => (
                                          <div key={qIdx} className="border border-gray-200 rounded-lg p-3 bg-gray-50">
                                            <div className="mb-2">
                                              <p className="font-medium text-gray-900">Query {qIdx + 1}: {queryResult.query}</p>
                                              <p className="text-xs text-gray-600 mt-1">
                                                Ground Truth: {queryResult.ground_truth.total_relevant} relevant chunks (IDs: {queryResult.ground_truth.relevant_chunk_ids.join(', ')})
                                              </p>
                                            </div>
                                            
                                            {/* This Query's Metrics */}
                                            <div className="mb-2 p-2 bg-white rounded border border-gray-300">
                                              <p className="text-xs font-semibold text-gray-700 mb-1">Query Metrics:</p>
                                              <div className="grid grid-cols-3 gap-2 text-xs text-gray-600">
                                                <div>Recall: {(queryResult.metrics.recall_at_k * 100).toFixed(1)}%</div>
                                                <div>Precision: {(queryResult.metrics.precision_at_k * 100).toFixed(1)}%</div>
                                                <div>F1: {(queryResult.metrics.f1_at_k * 100).toFixed(1)}%</div>
                                                <div>MRR: {queryResult.metrics.mrr.toFixed(3)}</div>
                                                <div>nDCG: {queryResult.metrics.ndcg_at_k.toFixed(3)}</div>
                                                <div>Hit Rate: {(queryResult.metrics.hit_rate_at_k * 100).toFixed(0)}%</div>
                                              </div>
                                            </div>

                                            {/* Retrieved Chunks */}
                                            <div>
                                              <p className="text-xs font-semibold text-gray-700 mb-2">Retrieved Chunks:</p>
                                              <div className="space-y-2">
                                                {queryResult.retrieved_chunks.map((chunk, cIdx) => (
                                                  <div 
                                                    key={cIdx} 
                                                    className={`p-2 rounded text-xs ${
                                                      chunk.is_relevant 
                                                        ? 'bg-green-100 border border-green-300' 
                                                        : 'bg-red-50 border border-red-200'
                                                    }`}
                                                  >
                                                    <div className="flex items-start justify-between mb-1">
                                                      <div className="flex items-center gap-2">
                                                        <span className="font-bold">#{cIdx + 1}</span>
                                                        <span className={`px-2 py-0.5 rounded text-xs font-semibold ${
                                                          chunk.is_relevant ? 'bg-green-600 text-white' : 'bg-red-500 text-white'
                                                        }`}>
                                                          {chunk.is_relevant ? '✓ RELEVANT' : '✗ NOT RELEVANT'}
                                                        </span>
                                                        <span className="text-gray-600">Chunk ID: {chunk.chunk_id}</span>
                                                      </div>
                                                      <div className="text-right">
                                                        <div className="font-semibold text-blue-700">
                                                          Score: {chunk.similarity_score.toFixed(4)}
                                                        </div>
                                                        {chunk.relevance_score > 0 && (
                                                          <div className="text-gray-600 text-xs">
                                                            GT Score: {chunk.relevance_score.toFixed(3)}
                                                          </div>
                                                        )}
                                                      </div>
                                                    </div>
                                                    <p className="text-gray-700 mt-1 italic">"{chunk.chunk_text}"</p>
                                                  </div>
                                                ))}
                                              </div>
                                            </div>
                                          </div>
                                        ))}
                                      </div>
                                    </div>
                                  )}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  );
                }
              } catch (e) {
                console.error('Error parsing detailed results:', e);
              }
              return null;
            })()}
          </div>
        )}
      </div>
    </div>
  );
}
