import { useState, useEffect, useRef } from 'react';
import { chatAPI, benchmarkAPI } from '../api/endpoints';

const Chatbot = () => {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [benchmarks, setBenchmarks] = useState([]);
  const [selectedBenchmark, setSelectedBenchmark] = useState('');
  const [fetchingBenchmarks, setFetchingBenchmarks] = useState(true);
  const [error, setError] = useState(null);
  const messagesEndRef = useRef(null);

  useEffect(() => {
    // Add welcome message
    setMessages([{
      role: 'bot',
      content: 'Hello! Select an LLM benchmark and start chatting. I will use the configured LLM model to respond to your questions.',
      timestamp: new Date()
    }]);
    fetchBenchmarks();
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const fetchBenchmarks = async () => {
    try {
      setFetchingBenchmarks(true);
      setError(null);
      const response = await benchmarkAPI.getAll();
      // Filter for LLM benchmarks only
      const llmBenchmarks = response.data.filter(b => b.benchmark_type === 'llm');
      setBenchmarks(llmBenchmarks);
      if (llmBenchmarks.length > 0) {
        setSelectedBenchmark(llmBenchmarks[0].id.toString());
      }
    } catch (err) {
      console.error('Failed to load benchmarks:', err);
      setError('Failed to load LLM benchmarks. Please try refreshing the page.');
      // Don't redirect, just show error
    } finally {
      setFetchingBenchmarks(false);
    }
  };

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!input.trim() || !selectedBenchmark) return;

    const messageText = input.trim(); // Store the message before clearing input
    const userMessage = {
      role: 'user',
      content: messageText,
      timestamp: new Date()
    };

    setMessages(prev => [...prev, userMessage]);
    setInput(''); // Clear input after storing the message
    setLoading(true);

    try {
      const response = await chatAPI.sendMessage({
        benchmark_id: parseInt(selectedBenchmark),
        message: messageText // Use the stored message
      });

      const botMessage = {
        role: 'bot',
        content: response.data.reply,
        sources: response.data.sources || [],
        timestamp: new Date()
      };

      setMessages(prev => [...prev, botMessage]);
    } catch (err) {
      const errorMessage = {
        role: 'bot',
        content: 'Sorry, I encountered an error. Please try again.',
        timestamp: new Date(),
        error: true
      };
      setMessages(prev => [...prev, errorMessage]);
      console.error('Chat error:', err);
    } finally {
      setLoading(false);
    }
  };

  if (fetchingBenchmarks) {
    return (
      <div className="container mx-auto px-4 py-8 max-w-4xl">
        <div className="flex items-center justify-center min-h-[50vh]">
          <div className="text-center">
            <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600 mx-auto"></div>
            <p className="mt-4 text-gray-600">Loading benchmarks...</p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="container mx-auto px-4 py-8 max-w-4xl h-[calc(100vh-8rem)]">
      <div className="flex flex-col h-full">
        {/* Header */}
        <div className="card mb-4">
          <div className="flex justify-between items-center">
            <div>
              <h1 className="text-2xl font-bold text-gray-900">LLM Chat Assistant</h1>
              <p className="text-gray-600 text-sm">Chat with your configured LLM benchmarks</p>
              {error && (
                <div className="mt-2 p-2 bg-red-50 border border-red-200 rounded text-red-700 text-sm">
                  {error}
                </div>
              )}
            </div>
            <div className="flex items-center gap-4">
              <label className="text-sm font-medium text-gray-700">Benchmark:</label>
              <select
                value={selectedBenchmark}
                onChange={(e) => setSelectedBenchmark(e.target.value)}
                className="input w-64"
                disabled={benchmarks.length === 0}
              >
                {benchmarks.length === 0 ? (
                  <option>No LLM benchmarks available</option>
                ) : (
                  benchmarks.map((b) => (
                    <option key={b.id} value={b.id}>
                      {b.name}
                    </option>
                  ))
                )}
              </select>
            </div>
          </div>
        </div>

        {/* Messages */}
        <div className="flex-1 card overflow-y-auto mb-4">
          <div className="space-y-4">
            {messages.map((message, index) => (
              <div
                key={index}
                className={`flex ${message.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                <div className="max-w-[80%]">
                  <div className={`${
                    message.role === 'user' ? 'chat-bubble-user' : 
                    message.error ? 'bg-red-100 text-red-900 rounded-lg px-4 py-2' :
                    'chat-bubble-bot'
                  }`}>
                    {message.content}
                  </div>
                  {message.sources && message.sources.length > 0 && (
                    <div className="mt-2 text-xs text-gray-500">
                      Sources: {message.sources.join(', ')}
                    </div>
                  )}
                  <div className="text-xs text-gray-400 mt-1">
                    {message.timestamp.toLocaleTimeString()}
                  </div>
                </div>
              </div>
            ))}
            {loading && (
              <div className="flex justify-start">
                <div className="chat-bubble-bot">
                  <div className="flex items-center gap-2">
                    <div className="animate-bounce">●</div>
                    <div className="animate-bounce" style={{ animationDelay: '0.2s' }}>●</div>
                    <div className="animate-bounce" style={{ animationDelay: '0.4s' }}>●</div>
                  </div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* Input */}
        <form onSubmit={handleSubmit} className="card">
          <div className="flex gap-4">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={
                benchmarks.length === 0
                  ? 'Create an LLM benchmark first to start chatting'
                  : 'Type your message...'
              }
              className="input flex-1"
              disabled={loading || benchmarks.length === 0}
            />
            <button
              type="submit"
              disabled={loading || !input.trim() || benchmarks.length === 0}
              className="btn btn-primary px-8"
            >
              {loading ? 'Sending...' : 'Send'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};

export default Chatbot;
