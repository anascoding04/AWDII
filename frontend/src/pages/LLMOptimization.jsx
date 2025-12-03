import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import axios from '../api/axios';
import { benchmarkAPI } from '../api/endpoints';
import { 
  Bot, Save, Play, Upload, XCircle, BarChart3, Settings, 
  Zap, MessageSquare, FileText, CheckCircle, AlertCircle, TrendingUp,
  ChevronDown, ChevronUp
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
    "You are a helpful assistant. Answer the following question based on the provided context. Provide a clear, concise, and accurate answer."
  );
  const [userPromptTemplate, setUserPromptTemplate] = useState(
    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
  );
  const [mcqQuestions, setMcqQuestions] = useState([]);
  const [mcqFile, setMcqFile] = useState(null);
  const [mcqJsonText, setMcqJsonText] = useState('');
  const [showJsonInput, setShowJsonInput] = useState(false);
  const [linkedRetrievalBenchmarkId, setLinkedRetrievalBenchmarkId] = useState(null);
  const [useRagasForQA, setUseRagasForQA] = useState(true); // Toggle between RAGAS and custom MCQ
  const [ragasNumQuestions, setRagasNumQuestions] = useState(10);

  // Available benchmarks for linking
  const [availableBenchmarks, setAvailableBenchmarks] = useState([]);
  
  // State for expanded results
  const [expandedConfigs, setExpandedConfigs] = useState({});
  const [expandedQuestions, setExpandedQuestions] = useState({});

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
      // Load RAGAS configuration
      if (data.ragas_num_questions !== null && data.ragas_num_questions !== undefined) {
        setRagasNumQuestions(data.ragas_num_questions);
      }
      
      // Determine if using RAGAS or custom MCQ questions
      if (data.llm_mcq_questions) {
        try {
          const questions = JSON.parse(data.llm_mcq_questions);
          if (questions && questions.length > 0) {
            setUseRagasForQA(false);
            setMcqQuestions(questions);
          } else {
            setUseRagasForQA(true);
            setMcqQuestions([]);
          }
        } catch (e) {
          console.error("Failed to parse MCQ questions:", e);
          setUseRagasForQA(true);
        }
      } else {
        setUseRagasForQA(true);
        setMcqQuestions([]);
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
        llm_mcq_questions: useRagasForQA ? null : (mcqQuestions.length > 0 ? JSON.stringify(mcqQuestions) : null),
        linked_retrieval_benchmark_id: linkedRetrievalBenchmarkId,
        ragas_num_questions: useRagasForQA ? ragasNumQuestions : null,
        ragas_model: useRagasForQA ? (modelName.includes(':') ? modelName.split(':')[0] : modelName) : null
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
      // Validate: either MCQ questions exist OR RAGAS is enabled
      if (!useRagasForQA && mcqQuestions.length === 0) {
        setError('Please load MCQ questions before running the benchmark, or enable RAGAS auto-generation');
        setRunning(false);
        return;
      }
      
      if (useRagasForQA && mcqQuestions.length === 0) {
        // RAGAS will generate questions - this is fine
        console.log('RAGAS will auto-generate questions when benchmark runs');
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
                  <code className="bg-gray-100 px-1 rounded ml-1">{'{options}'}</code> (optional - add for MCQ, ignored for open-ended Q/A)
                </p>
                <p className="mt-1 text-xs text-blue-600">
                  💡 Default template works for open-ended Q/A (RAGAS). Add <code className="bg-blue-50 px-1 py-0.5 rounded">{'{options}'}</code> placeholder if using MCQ format. The <code className="bg-blue-50 px-1 py-0.5 rounded">{'{options}'}</code> will be automatically removed when using RAGAS-generated questions.
                </p>
              </div>
            </div>
          </div>

          {/* MCQ Questions Card */}
          <div className="bg-white rounded-xl shadow-md border border-gray-200 overflow-hidden">
            <div className="bg-gradient-to-r from-green-50 to-green-100 px-6 py-4 border-b border-green-200">
              <div className="flex items-center gap-2">
                <FileText className="w-5 h-5 text-green-600" />
                <h2 className="text-lg font-semibold text-gray-900">Test Questions & Answers</h2>
              </div>
            </div>
            
            <div className="p-6 space-y-4">
              {/* Toggle between RAGAS and Custom Questions */}
              <div className="mb-6 p-4 bg-white border-2 border-purple-200 rounded-lg">
                <h3 className="font-medium mb-3">QA Generation Method</h3>
                <div className="flex gap-4">
                  <label className="flex items-center cursor-pointer">
                    <input
                      type="radio"
                      name="qaMethod"
                      value="ragas"
                      checked={useRagasForQA}
                      onChange={() => {
                        setUseRagasForQA(true);
                        setMcqQuestions([]);
                        setShowJsonInput(false);
                        setMcqJsonText('');
                      }}
                      className="mr-2 h-4 w-4 text-primary-600 focus:ring-primary-500"
                    />
                    <div>
                      <span className="font-medium text-gray-900">Automatic (RAGAS)</span>
                      <span className="ml-2 px-2 py-0.5 bg-green-100 text-green-700 text-xs font-bold rounded-full">RECOMMENDED</span>
                      <p className="text-xs text-gray-600 mt-1">RAGAS automatically generates QA pairs from your documents</p>
                    </div>
                  </label>
                  <label className="flex items-center cursor-pointer">
                    <input
                      type="radio"
                      name="qaMethod"
                      value="custom"
                      checked={!useRagasForQA}
                      onChange={() => setUseRagasForQA(false)}
                      className="mr-2 h-4 w-4 text-primary-600 focus:ring-primary-500"
                    />
                    <div>
                      <span className="font-medium text-gray-900">Custom MCQ Questions</span>
                      <p className="text-xs text-gray-600 mt-1">Manually add your own multiple choice questions</p>
                    </div>
                  </label>
                </div>
              </div>

              {/* RAGAS Configuration - Only show when RAGAS is enabled */}
              {useRagasForQA && (
                <div className="mb-6 p-4 bg-blue-50 border border-blue-200 rounded-lg">
                  <h3 className="font-medium mb-3">RAGAS Configuration</h3>
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-2">
                      Number of QA Pairs to Generate
                    </label>
                    <input
                      type="number"
                      min="1"
                      max="100"
                      value={ragasNumQuestions}
                      onChange={(e) => setRagasNumQuestions(parseInt(e.target.value) || 10)}
                      className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                    />
                    <p className="text-xs text-gray-500 mt-1">
                      RAGAS will generate this many question-answer pairs from your document for evaluation (default: 10, range: 1-100).
                      More questions provide better statistical confidence but take longer to generate and evaluate.
                    </p>
                  </div>
                </div>
              )}

              {/* Custom MCQ Questions Section - Only show when RAGAS is disabled */}
              {!useRagasForQA && (
                <>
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

                </>
              )}

              {/* Link to Retrieval Benchmark - Available for both RAGAS and Custom MCQ */}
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
          <div className={`bg-white rounded-xl shadow-md border border-gray-200 overflow-hidden ${runResult && runResult.results ? '' : 'sticky top-4 self-start'} z-10`}>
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
                disabled={running || (!useRagasForQA && mcqQuestions.length === 0)}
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

              {!useRagasForQA && mcqQuestions.length === 0 && (
                <p className="text-xs text-amber-600 text-center">
                  Upload MCQ questions to run benchmark
                </p>
              )}
              {useRagasForQA && (
                <p className="text-xs text-green-600 text-center">
                  RAGAS will auto-generate {ragasNumQuestions} QA pairs when you run the benchmark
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
                    <span className="font-medium text-gray-900">
                      {useRagasForQA ? `RAGAS (${ragasNumQuestions} to generate)` : `${mcqQuestions.length} custom`}
                    </span>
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
              <div className="bg-white rounded-xl shadow-md border border-gray-200 overflow-hidden relative z-0">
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
                      {(() => {
                        // Use quality_score from bestResult if available, otherwise from runResult, otherwise fallback to accuracy
                        let qualityScore = null;
                        
                        // First try: quality_score in bestResult (new format)
                        if (bestResult.quality_score !== undefined && bestResult.quality_score !== null) {
                          qualityScore = bestResult.quality_score;
                        }
                        // Second try: llm_quality_score from runResult (database field)
                        else if (runResult.llm_quality_score !== null && runResult.llm_quality_score !== undefined) {
                          qualityScore = runResult.llm_quality_score;
                        }
                        // Fallback: compute from accuracy (old format)
                        else {
                          qualityScore = bestResult.accuracy * 100;
                        }
                        
                        return qualityScore.toFixed(1);
                      })()}%
                    </p>
                    <p className="text-sm text-gray-600 mb-4">
                      Quality Score
                      {bestResult.quality_score !== undefined && (
                        <span className="block text-xs text-gray-500 mt-1">
                          (includes Accuracy + RAGAS metrics)
                        </span>
                      )}
                    </p>
                    
                    {/* Accuracy Breakdown */}
                    <div className="mt-4 p-3 bg-blue-50 border border-blue-200 rounded-lg text-left">
                      <p className="text-xs font-semibold text-blue-900 mb-2">Accuracy: {(bestResult.accuracy * 100).toFixed(1)}%</p>
                      {bestResult.avg_semantic_similarity !== undefined && bestResult.avg_semantic_similarity > 0 && (
                        <div className="text-xs text-gray-700 space-y-1">
                          <div className="flex justify-between">
                            <span>Semantic Similarity:</span>
                            <span className="font-medium">{(bestResult.avg_semantic_similarity * 100).toFixed(1)}%</span>
                          </div>
                          {bestResult.avg_faithfulness !== undefined && bestResult.avg_faithfulness > 0 && (
                            <div className="flex justify-between">
                              <span>Faithfulness:</span>
                              <span className="font-medium">{(bestResult.avg_faithfulness * 100).toFixed(1)}%</span>
                            </div>
                          )}
                          {bestResult.avg_answer_relevancy !== undefined && bestResult.avg_answer_relevancy > 0 && (
                            <div className="flex justify-between">
                              <span>Answer Relevancy:</span>
                              <span className="font-medium">{(bestResult.avg_answer_relevancy * 100).toFixed(1)}%</span>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                    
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
                  
                  {/* Detailed Results - Q/A Pairs */}
                  {bestResult.detailed_results && bestResult.detailed_results.length > 0 && (
                    <div className="mt-6 pt-6 border-t border-gray-200">
                      <h3 className="font-semibold text-gray-900 mb-4">
                        <FileText className="w-4 h-4 inline mr-1" />
                        Detailed Q/A Results ({bestResult.detailed_results.length} questions)
                      </h3>
                      <div className="space-y-3">
                        {bestResult.detailed_results.map((qaResult, qIdx) => {
                          const questionKey = `question_${qIdx}`;
                          const isExpanded = expandedQuestions[questionKey];
                          const isMcq = qaResult.is_mcq || false;
                          const hasRagasMetrics = qaResult.faithfulness !== undefined || 
                                                 qaResult.answer_relevancy !== undefined || 
                                                 qaResult.semantic_similarity !== undefined;
                          
                          return (
                            <div key={qIdx} className="border border-gray-300 rounded-lg overflow-hidden">
                              {/* Question Header - Clickable */}
                              <button
                                onClick={() => setExpandedQuestions(prev => ({ ...prev, [questionKey]: !prev[questionKey] }))}
                                className="w-full p-4 bg-gradient-to-r from-blue-50 to-indigo-50 hover:from-blue-100 hover:to-indigo-100 flex items-center justify-between transition-colors text-left"
                              >
                                <div className="flex-1">
                                  <div className="flex items-center gap-2 mb-1">
                                    <span className="font-bold text-gray-700">Q{qIdx + 1}</span>
                                    {isMcq && (
                                      <span className="text-xs px-2 py-0.5 bg-purple-200 text-purple-800 rounded-full font-medium">
                                        MCQ
                                      </span>
                                    )}
                                    {!isMcq && hasRagasMetrics && (
                                      <span className="text-xs px-2 py-0.5 bg-green-200 text-green-800 rounded-full font-medium">
                                        RAGAS
                                      </span>
                                    )}
                                    {qaResult.is_correct ? (
                                      <span className="text-xs px-2 py-0.5 bg-green-200 text-green-800 rounded-full font-medium">
                                        ✓ Correct
                                      </span>
                                    ) : (
                                      <span className="text-xs px-2 py-0.5 bg-red-200 text-red-800 rounded-full font-medium">
                                        ✗ Incorrect
                                      </span>
                                    )}
                                  </div>
                                  <p className="font-medium text-gray-900 text-sm">
                                    {qaResult.question.length > 100 
                                      ? `${qaResult.question.substring(0, 100)}...` 
                                      : qaResult.question}
                                  </p>
                                  <div className="flex items-center gap-4 mt-2 text-xs text-gray-600">
                                    {qaResult.latency_ms !== undefined && (
                                      <span>⚡ {qaResult.latency_ms.toFixed(0)}ms</span>
                                    )}
                                    {qaResult.tokens_used !== undefined && (
                                      <span>🔢 {qaResult.tokens_used} tokens</span>
                                    )}
                                    {hasRagasMetrics && (
                                      <span className="text-green-700">
                                        {qaResult.semantic_similarity !== undefined && (
                                          <span>Similarity: {(qaResult.semantic_similarity * 100).toFixed(1)}%</span>
                                        )}
                                      </span>
                                    )}
                                  </div>
                                </div>
                                {isExpanded ? <ChevronUp className="w-5 h-5 flex-shrink-0 ml-2" /> : <ChevronDown className="w-5 h-5 flex-shrink-0 ml-2" />}
                              </button>

                              {/* Expanded Question Details */}
                              {isExpanded && (
                                <div className="p-4 bg-white border-t border-gray-300">
                                  {/* Full Question */}
                                  <div className="mb-4 space-y-3">
                                    <div>
                                      <p className="text-xs font-semibold text-gray-700 mb-1">❓ Question:</p>
                                      <p className="text-sm text-gray-900 bg-gray-50 p-2 rounded border">{qaResult.question}</p>
                                    </div>
                                    
                                    {/* Ground Truth Answer */}
                                    <div>
                                      <p className="text-xs font-semibold text-gray-700 mb-1">✅ Ground Truth Answer:</p>
                                      <p className="text-sm text-gray-700 bg-green-50 p-2 rounded border border-green-200">
                                        {qaResult.correct_answer || 'N/A'}
                                      </p>
                                    </div>
                                    
                                    {/* LLM Response */}
                                    <div>
                                      <p className="text-xs font-semibold text-gray-700 mb-1">🤖 LLM Response:</p>
                                      <p className={`text-sm p-2 rounded border ${
                                        qaResult.is_correct 
                                          ? 'bg-green-50 border-green-200 text-gray-900' 
                                          : 'bg-red-50 border-red-200 text-gray-900'
                                      }`}>
                                        {qaResult.llm_response || qaResult.predicted_answer || 'No response'}
                                      </p>
                                    </div>
                                    
                                    {/* Error if any */}
                                    {qaResult.error && (
                                      <div>
                                        <p className="text-xs font-semibold text-red-700 mb-1">⚠️ Error:</p>
                                        <p className="text-xs text-red-600 bg-red-50 p-2 rounded border border-red-200">
                                          {qaResult.error}
                                        </p>
                                      </div>
                                    )}
                                  </div>

                                  {/* RAGAS Metrics */}
                                  {hasRagasMetrics && (
                                    <div className="mb-4 p-3 bg-green-50 rounded-lg border-2 border-green-200">
                                      <div className="flex items-center gap-2 mb-2">
                                        <span className="text-sm font-semibold text-green-900">🎯 RAGAS Evaluation Scores</span>
                                        <span className="text-xs px-2 py-0.5 bg-green-200 text-green-800 rounded-full font-medium">RAGAS</span>
                                      </div>
                                      <div className="grid grid-cols-3 gap-3">
                                        {qaResult.semantic_similarity !== undefined && (
                                          <div>
                                            <p className="text-xs text-gray-600 mb-1">Answer Similarity</p>
                                            <p className="text-xl font-bold text-green-600">
                                              {(qaResult.semantic_similarity * 100).toFixed(1)}%
                                            </p>
                                          </div>
                                        )}
                                        {qaResult.faithfulness !== undefined && (
                                          <div>
                                            <p className="text-xs text-gray-600 mb-1">Faithfulness</p>
                                            <p className="text-xl font-bold text-green-600">
                                              {(qaResult.faithfulness * 100).toFixed(1)}%
                                            </p>
                                          </div>
                                        )}
                                        {qaResult.answer_relevancy !== undefined && (
                                          <div>
                                            <p className="text-xs text-gray-600 mb-1">Answer Relevancy</p>
                                            <p className="text-xl font-bold text-green-600">
                                              {(qaResult.answer_relevancy * 100).toFixed(1)}%
                                            </p>
                                          </div>
                                        )}
                                      </div>
                                    </div>
                                  )}

                                  {/* Performance Metrics */}
                                  <div className="p-3 bg-blue-50 rounded-lg border border-blue-200">
                                    <p className="text-xs font-semibold text-gray-700 mb-2">📊 Performance Metrics:</p>
                                    <div className="grid grid-cols-2 md:grid-cols-3 gap-2 text-xs">
                                      {qaResult.latency_ms !== undefined && (
                                        <div>
                                          <span className="text-gray-600">Latency:</span>{' '}
                                          <span className="font-semibold">{qaResult.latency_ms.toFixed(1)} ms</span>
                                        </div>
                                      )}
                                      {qaResult.tokens_used !== undefined && (
                                        <div>
                                          <span className="text-gray-600">Tokens:</span>{' '}
                                          <span className="font-semibold">{qaResult.tokens_used}</span>
                                        </div>
                                      )}
                                      <div>
                                        <span className="text-gray-600">Correct:</span>{' '}
                                        <span className={`font-semibold ${qaResult.is_correct ? 'text-green-600' : 'text-red-600'}`}>
                                          {qaResult.is_correct ? 'Yes' : 'No'}
                                        </span>
                                      </div>
                                    </div>
                                  </div>
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                  
                  {/* All Configurations with Detailed Results */}
                  {results.all_results && results.all_results.length > 1 && (
                    <div className="mt-6 pt-6 border-t border-gray-200">
                      <h3 className="font-semibold text-gray-900 mb-4">
                        <BarChart3 className="w-4 h-4 inline mr-1" />
                        All Configurations - Detailed Results ({results.all_results.length} configs)
                      </h3>
                      <div className="space-y-4">
                        {results.all_results
                          .sort((a, b) => b.accuracy - a.accuracy)
                          .map((result, idx) => {
                            const configKey = `config_${idx}`;
                            const isExpanded = expandedConfigs[configKey];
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
                                        T={result.config.temperature} • P={result.config.top_p}
                                        {result === bestResult && (
                                          <span className="ml-2 px-2 py-0.5 bg-emerald-200 text-emerald-800 rounded-full text-xs font-semibold">
                                            BEST
                                          </span>
                                        )}
                                      </div>
                                      <div className="text-sm text-gray-600">
                                        Accuracy: {(result.accuracy * 100).toFixed(1)}% • 
                                        Correct: {result.correct_answers}/{result.total_questions} • 
                                        Latency: {result.avg_latency_ms?.toFixed(0)}ms
                                      </div>
                                    </div>
                                  </div>
                                  {isExpanded ? <ChevronUp className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
                                </button>

                                {/* Expanded Configuration Details */}
                                {isExpanded && (
                                  <div className="p-4 bg-white border-t border-gray-300">
                                    {/* Configuration Metrics */}
                                    <div className="mb-4 p-3 bg-blue-50 rounded border border-blue-200">
                                      <h4 className="font-semibold text-blue-900 mb-2">📊 Configuration Metrics</h4>
                                      <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-sm">
                                        <div>
                                          <strong>Accuracy:</strong> <span className="text-emerald-600 font-semibold">{(result.accuracy * 100).toFixed(1)}%</span>
                                        </div>
                                        <div>
                                          <strong>Correct:</strong> {result.correct_answers}/{result.total_questions}
                                        </div>
                                        <div>
                                          <strong>Avg Latency:</strong> {result.avg_latency_ms?.toFixed(1)} ms
                                        </div>
                                        <div>
                                          <strong>Total Tokens:</strong> {result.total_tokens}
                                        </div>
                                        {result.avg_semantic_similarity !== undefined && (
                                          <div>
                                            <strong>Avg Similarity:</strong> {(result.avg_semantic_similarity * 100).toFixed(1)}%
                                          </div>
                                        )}
                                        {result.avg_faithfulness !== undefined && (
                                          <div>
                                            <strong>Avg Faithfulness:</strong> {(result.avg_faithfulness * 100).toFixed(1)}%
                                          </div>
                                        )}
                                        {result.avg_answer_relevancy !== undefined && (
                                          <div>
                                            <strong>Avg Relevancy:</strong> {(result.avg_answer_relevancy * 100).toFixed(1)}%
                                          </div>
                                        )}
                                      </div>
                                    </div>

                                    {/* Q/A Results for this Configuration */}
                                    {detailedResults.length > 0 && (
                                      <div>
                                        <h4 className="font-semibold text-gray-900 mb-3">🔍 Q/A Results ({detailedResults.length} questions)</h4>
                                        <div className="space-y-2 max-h-96 overflow-y-auto">
                                          {detailedResults.map((qaResult, qIdx) => {
                                            const questionKey = `${configKey}_q_${qIdx}`;
                                            const isQExpanded = expandedQuestions[questionKey];
                                            const isMcq = qaResult.is_mcq || false;
                                            const hasRagasMetrics = qaResult.faithfulness !== undefined || 
                                                                   qaResult.answer_relevancy !== undefined || 
                                                                   qaResult.semantic_similarity !== undefined;
                                            
                                            return (
                                              <div key={qIdx} className="border border-gray-200 rounded-lg overflow-hidden">
                                                <button
                                                  onClick={() => setExpandedQuestions(prev => ({ ...prev, [questionKey]: !prev[questionKey] }))}
                                                  className="w-full p-2 bg-gray-50 hover:bg-gray-100 flex items-center justify-between text-left text-sm"
                                                >
                                                  <div className="flex items-center gap-2">
                                                    <span className="font-bold">Q{qIdx + 1}</span>
                                                    {qaResult.is_correct ? (
                                                      <span className="text-xs px-1.5 py-0.5 bg-green-200 text-green-800 rounded">✓</span>
                                                    ) : (
                                                      <span className="text-xs px-1.5 py-0.5 bg-red-200 text-red-800 rounded">✗</span>
                                                    )}
                                                    <span className="text-xs text-gray-600">
                                                      {qaResult.question.length > 60 
                                                        ? `${qaResult.question.substring(0, 60)}...` 
                                                        : qaResult.question}
                                                    </span>
                                                  </div>
                                                  {isQExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                                                </button>
                                                
                                                {isQExpanded && (
                                                  <div className="p-3 bg-white border-t border-gray-200 text-xs space-y-2">
                                                    <div>
                                                      <strong>Question:</strong> {qaResult.question}
                                                    </div>
                                                    <div>
                                                      <strong>Ground Truth:</strong> {qaResult.correct_answer}
                                                    </div>
                                                    <div>
                                                      <strong>LLM Response:</strong> {qaResult.llm_response || qaResult.predicted_answer || 'N/A'}
                                                    </div>
                                                    {hasRagasMetrics && (
                                                      <div className="flex gap-4">
                                                        {qaResult.semantic_similarity !== undefined && (
                                                          <span>Similarity: {(qaResult.semantic_similarity * 100).toFixed(1)}%</span>
                                                        )}
                                                        {qaResult.faithfulness !== undefined && (
                                                          <span>Faithfulness: {(qaResult.faithfulness * 100).toFixed(1)}%</span>
                                                        )}
                                                        {qaResult.answer_relevancy !== undefined && (
                                                          <span>Relevancy: {(qaResult.answer_relevancy * 100).toFixed(1)}%</span>
                                                        )}
                                                      </div>
                                                    )}
                                                  </div>
                                                )}
                                              </div>
                                            );
                                          })}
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
                  )}
                </div>
              </div>
            );
          })()}
        </div>
      </div>
    </div>
  );
}
