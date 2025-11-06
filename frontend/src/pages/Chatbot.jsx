import { useState, useEffect, useRef } from 'react';
import { chatAPI, benchmarkAPI } from '../api/endpoints';

const Chatbot = () => {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [benchmarks, setBenchmarks] = useState([]);
  const [selectedBenchmark, setSelectedBenchmark] = useState('');
  const messagesEndRef = useRef(null);

  useEffect(() => {
    fetchBenchmarks();
    // Add welcome message
    setMessages([{
      role: 'bot',
      content: 'Hello! Select a benchmark and ask me anything about your RAG system.',
      timestamp: new Date()
    }]);
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const fetchBenchmarks = async () => {
    try {
      const response = await benchmarkAPI.getAll();
      setBenchmarks(response.data);
      if (response.data.length > 0) {
        setSelectedBenchmark(response.data[0].id.toString());
      }
    } catch (err) {
      console.error('Failed to load benchmarks:', err);
    }
  };

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!input.trim() || !selectedBenchmark) return;

    const userMessage = {
      role: 'user',
      content: input,
      timestamp: new Date()
    };

    setMessages(prev => [...prev, userMessage]);
    setInput('');
    setLoading(true);

    try {
      const response = await chatAPI.sendMessage({
        benchmark_id: parseInt(selectedBenchmark),
        message: input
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

  return (
    <div className="container mx-auto px-4 py-8 max-w-4xl h-[calc(100vh-8rem)]">
      <div className="flex flex-col h-full">
        {/* Header */}
        <div className="card mb-4">
          <div className="flex justify-between items-center">
            <div>
              <h1 className="text-2xl font-bold text-gray-900">RAG Assistant</h1>
              <p className="text-gray-600 text-sm">Chat with your benchmarked RAG system</p>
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
                  <option>No benchmarks available</option>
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
                  ? 'Create a benchmark first to start chatting'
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
