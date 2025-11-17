import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import axios from '../api/axios';
import { benchmarkAPI } from '../api/endpoints';
import { 
  Bot, Save, Play, Upload, XCircle, BarChart3, Settings, 
  Zap, MessageSquare, FileText, CheckCircle, AlertCircle, TrendingUp 
} from 'lucide-react';

export default function LLMOptimization() {
  const { id } = useParams();
  const navigate = useNavigate();
  
  const [benchmark, setBenchmark] = useState(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [running, setRunning] = useState(false);
  const [runResult, setRunResult] = useState(null);
  const [error, setError] = useState(null);
  
  // LLM Configuration State
  const [provider, setProvider] = useState('huggingface');
  const [modelName, setModelName] = useState('microsoft/phi-2');
  const [apiUrl, setApiUrl] = useState('http://localhost:11434');
  const [temperatureMin, setTemperatureMin] = useState(0.7);
  const [temperatureMax, setTemperatureMax] = useState(0.7);
  const [temperatureStep, setTemperatureStep] = useState(0.1);
  const [topPMin, setTopPMin] = useState(1.0);
  const [topPMax, setTopPMax] = useState(1.0);
  const [topPStep, setTopPStep] = useState(0.1);
  const [maxTokens, setMaxTokens] = useState(500);
  const [frequencyPenalty, setFrequencyPenalty] = useState(0.0);
  const [presencePenalty, setPresencePenalty] = useState(0.0);
  const [systemPrompt, setSystemPrompt] = useState(
    "You are a helpful assistant. Answer the following question based on the provided context. Choose the most appropriate answer from the given options."
  );
  const [userPromptTemplate, setUserPromptTemplate] = useState(
    "Context:\n{context}\n\nQuestion: {question}\n\n{options}\n\nAnswer with only the letter (A, B, C, or D):"
  );
  const [mcqQuestions, setMcqQuestions] = useState([]);
  const [mcqFile, setMcqFile] = useState(null);
  const [mcqJsonText, setMcqJsonText] = useState('');
  const [showJsonInput, setShowJsonInput] = useState(false);
  const [linkedRetrievalBenchmarkId, setLinkedRetrievalBenchmarkId] = useState(null);

  // Available benchmarks for linking
  const [availableBenchmarks, setAvailableBenchmarks] = useState([]);

  useEffect(() => {
    fetchBenchmark();
    fetchAvailableBenchmarks();
  }, [id]);

  const fetchBenchmark = async () => {
    try {
      const response = await axios.get(`/benchmarks/${id}`);
      const data = response.data;
      setBenchmark(data);
      
      // Load existing LLM config if available
      if (data.llm_model_provider) setProvider(data.llm_model_provider);
      if (data.llm_model_name) setModelName(data.llm_model_name);
      if (data.llm_api_url) setApiUrl(data.llm_api_url);
      if (data.llm_temperature_min !== null) setTemperatureMin(data.llm_temperature_min);
      if (data.llm_temperature_max !== null) setTemperatureMax(data.llm_temperature_max);
      if (data.llm_temperature_step !== null) setTemperatureStep(data.llm_temperature_step);
      if (data.llm_top_p_min !== null) setTopPMin(data.llm_top_p_min);
      if (data.llm_top_p_max !== null) setTopPMax(data.llm_top_p_max);
      if (data.llm_top_p_step !== null) setTopPStep(data.llm_top_p_step);
      if (data.llm_max_tokens) setMaxTokens(data.llm_max_tokens);
      if (data.llm_frequency_penalty !== null) setFrequencyPenalty(data.llm_frequency_penalty);
      if (data.llm_presence_penalty !== null) setPresencePenalty(data.llm_presence_penalty);
      if (data.llm_system_prompt) setSystemPrompt(data.llm_system_prompt);
      if (data.llm_user_prompt_template) setUserPromptTemplate(data.llm_user_prompt_template);
      if (data.llm_mcq_questions) {
        try {
          const questions = JSON.parse(data.llm_mcq_questions);
          setMcqQuestions(questions);
        } catch (e) {
          console.error("Failed to parse MCQ questions:", e);
        }
      }
      if (data.linked_retrieval_benchmark_id) setLinkedRetrievalBenchmarkId(data.linked_retrieval_benchmark_id);
      
      setLoading(false);
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to load benchmark');
      setLoading(false);
    }
  };

  const fetchAvailableBenchmarks = async () => {
    try {
      const response = await axios.get('/benchmarks');
      // Filter for retrieval benchmarks only
      const retrievalBenchmarks = response.data.filter(b => b.benchmark_type === 'retrieval');
      setAvailableBenchmarks(retrievalBenchmarks);
    } catch (err) {
      console.error("Failed to fetch benchmarks:", err);
    }
  };

  const handleSaveConfig = async () => {
    setSaving(true);
    setError(null);
    
    try {
      await axios.put(`/benchmarks/${id}`, {
        llm_model_provider: provider,
        llm_model_name: modelName,
        llm_api_url: apiUrl,
        llm_temperature_min: temperatureMin,
        llm_temperature_max: temperatureMax,
        llm_temperature_step: temperatureStep,
        llm_top_p_min: topPMin,
        llm_top_p_max: topPMax,
        llm_top_p_step: topPStep,
        llm_max_tokens: maxTokens,
        llm_frequency_penalty: frequencyPenalty,
        llm_presence_penalty: presencePenalty,
        llm_system_prompt: systemPrompt,
        llm_user_prompt_template: userPromptTemplate,
        llm_mcq_questions: JSON.stringify(mcqQuestions),
        linked_retrieval_benchmark_id: linkedRetrievalBenchmarkId
      });
      
      alert('Configuration saved successfully!');
    } catch (err) {
      console.error('Save error:', err);
      setError(err.response?.data?.detail || 'Failed to save configuration');
    } finally {
      setSaving(false);
    }
  };

  const handleMcqFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const questions = JSON.parse(event.target.result);
        setMcqQuestions(questions);
        setMcqJsonText(JSON.stringify(questions, null, 2));
        alert(`Loaded ${questions.length} MCQ questions`);
      } catch (err) {
        alert('Failed to parse MCQ file. Please ensure it\'s valid JSON.');
      }
    };
    reader.readAsText(file);
  };

  const handleJsonTextInput = () => {
    try {
      const questions = JSON.parse(mcqJsonText);
      setMcqQuestions(questions);
      setShowJsonInput(false);
      alert(`Loaded ${questions.length} MCQ questions`);
    } catch (err) {
      alert('Failed to parse JSON. Please check your syntax.');
    }
  };

  const handleRunBenchmark = async () => {
    setRunning(true);
    setError(null);
    setRunResult(null);
    
    try {
      // Validate MCQ questions exist
      if (mcqQuestions.length === 0) {
        setError('Please load MCQ questions before running the benchmark');
        setRunning(false);
        return;
      }
      
      // First save the configuration
      await handleSaveConfig();
      
      // Wait a bit to ensure database commit completes
      await new Promise(resolve => setTimeout(resolve, 500));
      
      // Create and run a new benchmark run
      const runConfig = {
        config: {}  // Config is already saved in benchmark
      };
      
      const response = await benchmarkAPI.createRun(id, runConfig);
      setRunResult(response.data);
      
      // Refresh to get updated run
      setTimeout(() => {
        fetchLatestRun();
      }, 2000);
      
    } catch (err) {
      console.error('Benchmark error:', err);
      console.error('Error response:', err.response?.data);
      const errorMsg = err.response?.data?.detail || err.message || 'Failed to run benchmark';
      setError(errorMsg);
    } finally {
      setRunning(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600"></div>
      </div>
    );
  }

  if (!benchmark) {
    return (
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="bg-red-50 border border-red-200 rounded-lg p-4">
          <p className="text-red-800">Benchmark not found</p>
        </div>
      </div>
    );
  }

  const totalConfigs = Math.ceil((temperatureMax - temperatureMin) / temperatureStep + 1) * 
                       Math.ceil((topPMax - topPMin) / topPStep + 1);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
      {/* Header */}
      <div className="mb-8">
        <div className="flex items-center gap-3 mb-2">
          <div className="p-3 bg-gradient-to-br from-purple-500 to-purple-600 rounded-xl shadow-lg">
            <Bot className="w-8 h-8 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-gray-900">LLM Optimization</h1>
            <p className="text-gray-600">Configure and benchmark language model parameters</p>
          </div>
        </div>
        <p className="text-sm text-gray-500 mt-2">
          Benchmark: <span className="font-semibold text-gray-700">{benchmark.name}</span>
        </p>
      </div>

      {error && (
        <div className="mb-6 bg-red-50 border border-red-200 rounded-lg p-4 flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
          <p className="text-red-800">{error}</p>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Left Column - Configuration */}
        <div className="lg:col-span-2 space-y-6">
          {/* Model Configuration Card */}
          <div className="bg-white rounded-xl shadow-md border border-gray-200 overflow-hidden">
            <div className="bg-gradient-to-r from-purple-50 to-purple-100 px-6 py-4 border-b border-purple-200">
              <div className="flex items-center gap-2">
                <Settings className="w-5 h-5 text-purple-600" />
                <h2 className="text-lg font-semibold text-gray-900">Model Configuration</h2>
              </div>
            </div>
            
            <div className="p-6 space-y-6">
              {/* Provider Selection */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  LLM Provider
                </label>
                <select
                  value={provider}
                  onChange={(e) => setProvider(e.target.value)}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                >
                  <option value="huggingface">Hugging Face</option>
                  <option value="local">Local (Ollama/LM Studio)</option>
                </select>
              </div>

              {/* Model Name */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Model Name
                </label>
                <input
                  type="text"
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  placeholder={provider === 'local' ? 'e.g., llama3.2, mistral, gemma2' : 'e.g., mistralai/Mistral-7B-Instruct-v0.2'}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                />
                <p className="mt-1 text-xs text-gray-500">
                  {provider === 'huggingface' && 'Examples: mistralai/Mistral-7B-Instruct-v0.2 (7B), google/flan-t5-base (250M), TinyLlama/TinyLlama-1.1B-Chat-v1.0 (1.1B)'}
                  {provider === 'local' && 'Ollama model name (e.g., llama3.2, mistral, gemma2)'}
                </p>
              </div>

              {/* API URL for local provider */}
              {provider === 'local' && (
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    API URL
                  </label>
                  <input
                    type="text"
                    value={apiUrl}
                    onChange={(e) => setApiUrl(e.target.value)}
                    placeholder="http://localhost:11434"
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                  <p className="mt-1 text-xs text-gray-500">
                    Ollama or LM Studio API endpoint (default: http://localhost:11434)
                  </p>
                </div>
              )}

              {/* Temperature Range */}
              <div className="grid grid-cols-3 gap-4">
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Temperature Min
                  </label>
                  <input
                    type="number"
                    value={temperatureMin}
                    onChange={(e) => setTemperatureMin(parseFloat(e.target.value))}
                    min="0"
                    max="2"
                    step="0.1"
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Temperature Max
                  </label>
                  <input
                    type="number"
                    value={temperatureMax}
                    onChange={(e) => setTemperatureMax(parseFloat(e.target.value))}
                    min="0"
                    max="2"
                    step="0.1"
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Step
                  </label>
                  <input
                    type="number"
                    value={temperatureStep}
                    onChange={(e) => setTemperatureStep(parseFloat(e.target.value))}
                    min="0.1"
                    max="1"
                    step="0.1"
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                </div>
              </div>

              {/* Top-P Range */}
              <div className="grid grid-cols-3 gap-4">
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Top-P Min
                  </label>
                  <input
                    type="number"
                    value={topPMin}
                    onChange={(e) => setTopPMin(parseFloat(e.target.value))}
                    min="0"
                    max="1"
                    step="0.1"
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Top-P Max
                  </label>
                  <input
                    type="number"
                    value={topPMax}
                    onChange={(e) => setTopPMax(parseFloat(e.target.value))}
                    min="0"
                    max="1"
                    step="0.1"
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Step
                  </label>
                  <input
                    type="number"
                    value={topPStep}
                    onChange={(e) => setTopPStep(parseFloat(e.target.value))}
                    min="0.05"
                    max="0.5"
                    step="0.05"
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                </div>
              </div>

              {/* Other Parameters */}
              <div className="grid grid-cols-3 gap-4">
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Max Tokens
                  </label>
                  <input
                    type="number"
                    value={maxTokens}
                    onChange={(e) => setMaxTokens(parseInt(e.target.value))}
                    min="50"
                    max="4000"
                    step="50"
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Frequency Penalty
                  </label>
                  <input
                    type="number"
                    value={frequencyPenalty}
                    onChange={(e) => setFrequencyPenalty(parseFloat(e.target.value))}
                    min="-2"
                    max="2"
                    step="0.1"
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Presence Penalty
                  </label>
                  <input
                    type="number"
                    value={presencePenalty}
                    onChange={(e) => setPresencePenalty(parseFloat(e.target.value))}
                    min="-2"
                    max="2"
                    step="0.1"
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-purple-500 focus:border-transparent"
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Prompt Configuration Card */}
          <div className="bg-white rounded-xl shadow-md border border-gray-200 overflow-hidden">
            <div className="bg-gradient-to-r from-blue-50 to-blue-100 px-6 py-4 border-b border-blue-200">
              <div className="flex items-center gap-2">
                <MessageSquare className="w-5 h-5 text-blue-600" />
                <h2 className="text-lg font-semibold text-gray-900">Prompt Templates</h2>
              </div>
            </div>
            
            <div className="p-6 space-y-6">
              {/* System Prompt */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  System Prompt
                </label>
                <textarea
                  value={systemPrompt}
                  onChange={(e) => setSystemPrompt(e.target.value)}
                  rows={3}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent font-mono text-sm"
                  placeholder="Define the role and behavior of the assistant..."
                />
              </div>

              {/* User Prompt Template */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  User Prompt Template
                </label>
                <textarea
                  value={userPromptTemplate}
                  onChange={(e) => setUserPromptTemplate(e.target.value)}
                  rows={6}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent font-mono text-sm"
                  placeholder="Use {context}, {question}, and {options} placeholders..."
                />
                <p className="mt-2 text-xs text-gray-500">
                  Available placeholders: <code className="bg-gray-100 px-1 rounded">{'{context}'}</code>, 
                  <code className="bg-gray-100 px-1 rounded ml-1">{'{question}'}</code>, 
                  <code className="bg-gray-100 px-1 rounded ml-1">{'{options}'}</code>
                </p>
              </div>
            </div>
          </div>

          {/* MCQ Questions Card */}
          <div className="bg-white rounded-xl shadow-md border border-gray-200 overflow-hidden">
            <div className="bg-gradient-to-r from-green-50 to-green-100 px-6 py-4 border-b border-green-200">
              <div className="flex items-center gap-2">
                <FileText className="w-5 h-5 text-green-600" />
                <h2 className="text-lg font-semibold text-gray-900">MCQ Test Questions</h2>
              </div>
            </div>
            
            <div className="p-6 space-y-4">
              <div className="flex items-center gap-4 flex-wrap">
                <label className="btn-primary cursor-pointer flex items-center gap-2">
                  <Upload className="w-4 h-4" />
                  Upload MCQ JSON
                  <input
                    type="file"
                    accept=".json"
                    onChange={handleMcqFileUpload}
                    className="hidden"
                  />
                </label>
                
                <button
                  onClick={() => setShowJsonInput(!showJsonInput)}
                  className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors flex items-center gap-2"
                >
                  <FileText className="w-4 h-4" />
                  {showJsonInput ? 'Hide' : 'Paste'} JSON Text
                </button>
                
                {mcqQuestions.length > 0 && (
                  <div className="flex items-center gap-2 text-green-600">
                    <CheckCircle className="w-5 h-5" />
                    <span className="font-medium">{mcqQuestions.length} questions loaded</span>
                  </div>
                )}
              </div>

              {/* JSON Text Input */}
              {showJsonInput && (
                <div className="space-y-2">
                  <label className="block text-sm font-medium text-gray-700">
                    Paste MCQ JSON
                  </label>
                  <textarea
                    value={mcqJsonText}
                    onChange={(e) => setMcqJsonText(e.target.value)}
                    rows={12}
                    className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent font-mono text-sm"
                    placeholder='[{"question": "What is...?", "options": ["A", "B", "C", "D"], "correct_answer": 1}]'
                  />
                  <div className="flex gap-2">
                    <button
                      onClick={handleJsonTextInput}
                      className="px-4 py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 transition-colors flex items-center gap-2"
                    >
                      <CheckCircle className="w-4 h-4" />
                      Load Questions
                    </button>
                    <button
                      onClick={() => setMcqJsonText('')}
                      className="px-4 py-2 bg-gray-300 text-gray-700 rounded-lg hover:bg-gray-400 transition-colors flex items-center gap-2"
                    >
                      <XCircle className="w-4 h-4" />
                      Clear
                    </button>
                  </div>
                </div>
              )}

              {/* Display Loaded MCQ Questions */}
              {mcqQuestions.length > 0 && (
                <div className="space-y-3 max-h-96 overflow-y-auto border border-gray-200 rounded-lg p-4 bg-gray-50">
                  <div className="flex items-center justify-between mb-3 sticky top-0 bg-gray-50 pb-2 border-b border-gray-300">
                    <h3 className="text-sm font-semibold text-gray-900">
                      Loaded Questions ({mcqQuestions.length})
                    </h3>
                    <button
                      onClick={() => setMcqQuestions([])}
                      className="text-xs text-red-600 hover:text-red-800 flex items-center gap-1"
                    >
                      <XCircle className="w-3 h-3" />
                      Clear All
                    </button>
                  </div>
                  {mcqQuestions.map((q, idx) => (
                    <div key={idx} className="bg-white border border-gray-300 rounded-lg p-3 space-y-2">
                      <div className="flex items-start justify-between">
                        <p className="text-sm font-medium text-gray-900">
                          <span className="inline-block bg-green-100 text-green-800 px-2 py-0.5 rounded text-xs font-bold mr-2">
                            Q{idx + 1}
                          </span>
                          {q.question}
                        </p>
                      </div>
                      <div className="space-y-1 ml-2">
                        {q.options && q.options.map((opt, optIdx) => (
                          <div 
                            key={optIdx} 
                            className={`text-xs px-2 py-1 rounded ${
                              q.correct_answer === optIdx 
                                ? 'bg-green-50 border border-green-300 text-green-900 font-semibold' 
                                : 'bg-gray-50 text-gray-700'
                            }`}
                          >
                            <span className="font-bold mr-2">{String.fromCharCode(65 + optIdx)}.</span>
                            {opt}
                            {q.correct_answer === optIdx && (
                              <CheckCircle className="w-3 h-3 inline ml-2 text-green-600" />
                            )}
                          </div>
                        ))}
                      </div>
                      {q.explanation && (
                        <div className="mt-2 pt-2 border-t border-gray-200">
                          <p className="text-xs text-gray-600 italic">
                            <span className="font-semibold text-gray-700">Explanation:</span> {q.explanation}
                          </p>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}

              <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
                <p className="text-sm text-blue-800 font-medium mb-2">Expected JSON Format:</p>
                <pre className="text-xs bg-white p-3 rounded border border-blue-200 overflow-x-auto">
{`[
  {
    "question": "What is...?",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "correct_answer": 1,
    "explanation": "Because..."
  }
]`}
                </pre>
              </div>

              {/* Link to Retrieval Benchmark */}
              <div>
                <label className="block text-sm font-medium text-gray-700 mb-2">
                  Link to Retrieval Benchmark (for context)
                </label>
                <select
                  value={linkedRetrievalBenchmarkId || ''}
                  onChange={(e) => setLinkedRetrievalBenchmarkId(e.target.value ? parseInt(e.target.value) : null)}
                  className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent"
                >
                  <option value="">None (No retrieval context)</option>
                  {availableBenchmarks.map(b => (
                    <option key={b.id} value={b.id}>{b.name}</option>
                  ))}
                </select>
                <p className="mt-1 text-xs text-gray-500">
                  Select a retrieval benchmark to use its results as context for LLM evaluation
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Right Column - Actions & Results */}
        <div className="space-y-6">
          {/* Actions Card */}
          <div className="bg-white rounded-xl shadow-md border border-gray-200 overflow-hidden sticky top-4">
            <div className="bg-gradient-to-r from-indigo-50 to-indigo-100 px-6 py-4 border-b border-indigo-200">
              <div className="flex items-center gap-2">
                <Zap className="w-5 h-5 text-indigo-600" />
                <h2 className="text-lg font-semibold text-gray-900">Actions</h2>
              </div>
            </div>
            
            <div className="p-6 space-y-4">
              <button
                onClick={handleSaveConfig}
                disabled={saving}
                className="btn-secondary w-full flex items-center justify-center gap-2"
              >
                {saving ? (
                  <>
                    <div className="animate-spin rounded-full h-4 w-4 border-b-2 border-gray-600"></div>
                    Saving...
                  </>
                ) : (
                  <>
                    <Save className="w-4 h-4" />
                    Save Configuration
                  </>
                )}
              </button>

              <button
                onClick={handleRunBenchmark}
                disabled={running || mcqQuestions.length === 0}
                className="btn-primary w-full flex items-center justify-center gap-2"
              >
                {running ? (
                  <>
                    <div className="animate-spin rounded-full h-4 w-4 border-b-2 border-white"></div>
                    Running...
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4" />
                    Run Benchmark
                  </>
                )}
              </button>

              {mcqQuestions.length === 0 && (
                <p className="text-xs text-amber-600 text-center">
                  Upload MCQ questions to run benchmark
                </p>
              )}

              {/* Configuration Summary */}
              <div className="pt-4 border-t border-gray-200 space-y-2">
                <h3 className="text-sm font-semibold text-gray-700 mb-3">Configuration Summary</h3>
                <div className="space-y-2 text-sm">
                  <div className="flex justify-between">
                    <span className="text-gray-600">Provider:</span>
                    <span className="font-medium text-gray-900">{provider}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Model:</span>
                    <span className="font-medium text-gray-900">{modelName}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Temperature:</span>
                    <span className="font-medium text-gray-900">
                      {temperatureMin} - {temperatureMax}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Top-P:</span>
                    <span className="font-medium text-gray-900">
                      {topPMin} - {topPMax}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Test Questions:</span>
                    <span className="font-medium text-gray-900">{mcqQuestions.length}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Total Configs:</span>
                    <span className="font-medium text-gray-900">{totalConfigs}</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Results Card */}
          {runResult && runResult.results && (() => {
            const results = typeof runResult.results === 'string' ? JSON.parse(runResult.results) : runResult.results;
            const bestResult = results.best_result || {};
            
            return (
              <div className="bg-white rounded-xl shadow-md border border-gray-200 overflow-hidden">
                <div className="bg-gradient-to-r from-emerald-50 to-emerald-100 px-6 py-4 border-b border-emerald-200">
                  <div className="flex items-center gap-2">
                    <TrendingUp className="w-5 h-5 text-emerald-600" />
                    <h2 className="text-lg font-semibold text-gray-900">Benchmark Results</h2>
                  </div>
                </div>
                
                <div className="p-6 space-y-6">
                  {/* Best Score */}
                  <div className="text-center">
                    <div className="inline-flex items-center justify-center w-20 h-20 bg-gradient-to-br from-emerald-500 to-emerald-600 rounded-full mb-4">
                      <BarChart3 className="w-10 h-10 text-white" />
                    </div>
                    <p className="text-4xl font-bold text-gray-900 mb-2">
                      {(bestResult.accuracy * 100).toFixed(1)}%
                    </p>
                    <p className="text-sm text-gray-600 mb-4">Best Accuracy</p>
                    
                    {/* Best Configuration */}
                    <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-4 text-left">
                      <p className="text-sm font-semibold text-emerald-900 mb-2">Optimal Configuration:</p>
                      <div className="grid grid-cols-2 gap-2 text-sm">
                        <div>
                          <span className="text-gray-600">Temperature:</span>{' '}
                          <span className="font-medium">{bestResult.config?.temperature}</span>
                        </div>
                        <div>
                          <span className="text-gray-600">Top-P:</span>{' '}
                          <span className="font-medium">{bestResult.config?.top_p}</span>
                        </div>
                        <div>
                          <span className="text-gray-600">Correct:</span>{' '}
                          <span className="font-medium text-green-600">{bestResult.correct_answers} / {bestResult.total_questions}</span>
                        </div>
                        <div>
                          <span className="text-gray-600">Avg Latency:</span>{' '}
                          <span className="font-medium">{bestResult.avg_latency_ms?.toFixed(0)}ms</span>
                        </div>
                      </div>
                    </div>
                  </div>
                  
                  {/* All Configurations */}
                  {results.all_results && results.all_results.length > 1 && (
                    <div>
                      <h3 className="font-semibold text-gray-900 mb-3">All Configurations Tested</h3>
                      <div className="space-y-2 max-h-64 overflow-y-auto">
                        {results.all_results
                          .sort((a, b) => b.accuracy - a.accuracy)
                          .map((result, idx) => (
                            <div 
                              key={idx} 
                              className={`p-3 rounded-lg border ${
                                result === bestResult 
                                  ? 'bg-emerald-50 border-emerald-300' 
                                  : 'bg-gray-50 border-gray-200'
                              }`}
                            >
                              <div className="flex items-center justify-between mb-1">
                                <span className="text-sm font-medium">
                                  T={result.config.temperature} | P={result.config.top_p}
                                </span>
                                <span className={`text-lg font-bold ${
                                  result === bestResult ? 'text-emerald-600' : 'text-gray-900'
                                }`}>
                                  {(result.accuracy * 100).toFixed(1)}%
                                </span>
                              </div>
                              <div className="flex items-center gap-4 text-xs text-gray-600">
                                <span>✓ {result.correct_answers}/{result.total_questions}</span>
                                <span>⚡ {result.avg_latency_ms?.toFixed(0)}ms</span>
                                <span>🔢 {result.total_tokens} tokens</span>
                              </div>
                            </div>
                          ))}
                      </div>
                    </div>
                  )}
                  
                  {/* Summary Stats */}
                  <div className="grid grid-cols-2 gap-4 pt-4 border-t border-gray-200">
                    <div className="text-center p-3 bg-blue-50 rounded-lg">
                      <p className="text-sm text-gray-600 mb-1">Total Configs</p>
                      <p className="text-2xl font-bold text-blue-600">{results.total_configurations}</p>
                    </div>
                    <div className="text-center p-3 bg-purple-50 rounded-lg">
                      <p className="text-sm text-gray-600 mb-1">Provider</p>
                      <p className="text-lg font-bold text-purple-600">{results.provider}</p>
                    </div>
                  </div>
                </div>
              </div>
            );
          })()}
        </div>
      </div>
    </div>
  );
}
