import { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { documentAPI } from '../api/endpoints';
import { 
  FolderOpen, Upload, FileText, File, Trash2, Eye, 
  AlertCircle, Loader, ChevronRight, Clock, Database,
  FileCheck, Dna, Search, Bot
} from 'lucide-react';

const Documents = () => {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);

  useEffect(() => {
    fetchDocuments();
  }, []);

  const fetchDocuments = async () => {
    try {
      setLoading(true);
      const response = await documentAPI.getAll();
      setDocuments(response.data);
      setError('');
    } catch (err) {
      setError('Failed to load documents');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    try {
      setUploading(true);
      setUploadProgress(50);
      
      await documentAPI.upload(file);
      
      setUploadProgress(100);
      await fetchDocuments();
      
      // Reset
      event.target.value = '';
      setError('');
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to upload document');
      console.error(err);
    } finally {
      setUploading(false);
      setUploadProgress(0);
    }
  };

  const handleDelete = async (docId, filename) => {
    if (!window.confirm(`Delete "${filename}" and all its benchmarks?`)) {
      return;
    }

    try {
      await documentAPI.delete(docId);
      await fetchDocuments();
      setError('');
    } catch (err) {
      setError('Failed to delete document');
      console.error(err);
    }
  };

  const formatFileSize = (bytes) => {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(2) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
  };

  const formatDate = (dateString) => {
    return new Date(dateString).toLocaleDateString('en-US', {
      year: 'numeric',
      month: 'short',
      day: 'numeric'
    });
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="text-center">
          <Loader className="animate-spin h-12 w-12 text-primary-600 mx-auto" />
          <p className="mt-4 text-gray-600">Loading documents...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-6xl mx-auto">
      {/* Header */}
      <div className="mb-8">
        <div className="flex items-center gap-2 mb-4 text-sm">
          <Link to="/dashboard" className="text-primary-600 hover:text-primary-700 font-medium">
            Dashboard
          </Link>
          <ChevronRight className="w-4 h-4 text-gray-400" />
          <span className="text-gray-600 font-medium">Documents</span>
        </div>
        <div className="flex items-center gap-3 mb-2">
          <div className="p-3 bg-gradient-to-br from-blue-500 to-blue-600 rounded-xl shadow-lg">
            <FolderOpen className="w-8 h-8 text-white" />
          </div>
          <div>
            <h1 className="text-3xl font-bold text-gray-900">My Documents</h1>
            <p className="text-gray-600 mt-1">
              Upload documents and create benchmarks to find optimal configurations
            </p>
          </div>
        </div>
      </div>

      {/* Error Message */}
      {error && (
        <div className="bg-red-50 border border-red-200 rounded-xl p-4 mb-6 flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
          <p className="text-red-800">{error}</p>
        </div>
      )}

      {/* Upload Section */}
      <div className="bg-white rounded-xl shadow-md border border-gray-200 overflow-hidden mb-8">
        <div className="bg-gradient-to-r from-indigo-50 to-indigo-100 px-6 py-4 border-b border-indigo-200">
          <div className="flex items-center gap-2">
            <Upload className="w-5 h-5 text-indigo-600" />
            <h2 className="text-lg font-semibold text-gray-900">Upload New Document</h2>
          </div>
        </div>
        
        <div className="p-6">
          <p className="text-gray-600 mb-4 flex items-center gap-2">
            <FileCheck className="w-4 h-4 text-gray-500" />
            Supported formats: PDF, DOCX, TXT
          </p>

          <div className="flex items-center gap-4">
            <label className="btn-primary cursor-pointer flex items-center gap-2">
              <input
                type="file"
                accept=".pdf,.txt,.docx"
                onChange={handleFileUpload}
                disabled={uploading}
                className="hidden"
              />
              {uploading ? (
                <>
                  <Loader className="w-4 h-4 animate-spin" />
                  Uploading...
                </>
              ) : (
                <>
                  <Upload className="w-4 h-4" />
                  Choose File
                </>
              )}
            </label>
            
            {uploading && (
              <div className="flex-1">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-sm text-gray-600">Uploading and processing...</span>
                  <span className="text-sm font-medium text-gray-700">{uploadProgress}%</span>
                </div>
                <div className="w-full bg-gray-200 rounded-full h-2.5 overflow-hidden">
                  <div 
                    className="bg-gradient-to-r from-primary-500 to-primary-600 h-2.5 rounded-full transition-all duration-300"
                    style={{ width: `${uploadProgress}%` }}
                  ></div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Documents List */}
      <div className="space-y-4">
        {documents.length === 0 ? (
          <div className="bg-white rounded-xl shadow-md border border-gray-200 text-center py-16">
            <div className="inline-flex items-center justify-center w-20 h-20 bg-gray-100 rounded-full mb-4">
              <FileText className="w-10 h-10 text-gray-400" />
            </div>
            <h3 className="text-xl font-semibold text-gray-700 mb-2">
              No Documents Yet
            </h3>
            <p className="text-gray-600">
              Upload your first document to get started with benchmarking
            </p>
          </div>
        ) : (
          documents.map((doc) => {
            const totalBenchmarks = 
              (doc.benchmark_count?.embedding || 0) +
              (doc.benchmark_count?.retrieval || 0) +
              (doc.benchmark_count?.llm || 0);

            // Determine file icon
            const FileIcon = doc.file_type.includes('pdf') ? File : 
                            doc.file_type.includes('doc') ? File : FileText;

            return (
              <div key={doc.id} className="bg-white rounded-xl shadow-md border border-gray-200 hover:shadow-lg transition-all duration-200">
                <div className="p-6">
                  <div className="flex items-start justify-between">
                    <div className="flex-1">
                      <div className="flex items-center gap-4 mb-4">
                        <div className={`p-3 rounded-xl ${
                          doc.file_type.includes('pdf') ? 'bg-red-100' : 
                          doc.file_type.includes('doc') ? 'bg-blue-100' : 'bg-gray-100'
                        }`}>
                          <FileIcon className={`w-8 h-8 ${
                            doc.file_type.includes('pdf') ? 'text-red-600' : 
                            doc.file_type.includes('doc') ? 'text-blue-600' : 'text-gray-600'
                          }`} />
                        </div>
                        <div className="flex-1">
                          <h3 className="text-xl font-semibold text-gray-900 mb-1">
                            {doc.filename}
                          </h3>
                          <div className="flex items-center gap-3 text-sm text-gray-500">
                            <span className="flex items-center gap-1">
                              <Database className="w-3.5 h-3.5" />
                              {formatFileSize(doc.file_size)}
                            </span>
                            <span>•</span>
                            <span className="flex items-center gap-1">
                              <FileText className="w-3.5 h-3.5" />
                              {doc.character_count?.toLocaleString()} characters
                            </span>
                            <span>•</span>
                            <span className="flex items-center gap-1">
                              <Clock className="w-3.5 h-3.5" />
                              {formatDate(doc.created_at)}
                            </span>
                          </div>
                        </div>
                      </div>

                      {/* Benchmark Counts */}
                      <div className="flex flex-wrap gap-3 mb-4">
                        <div className="flex items-center gap-2 px-3 py-1.5 bg-blue-50 border border-blue-200 text-blue-700 rounded-2xl text-sm font-medium">
                          <Dna className="w-4 h-4" />
                          <span>{doc.benchmark_count?.embedding || 0} Embedding</span>
                        </div>
                        <div className="flex items-center gap-2 px-3 py-1.5 bg-green-50 border border-green-200 text-green-700 rounded-2xl text-sm font-medium">
                          <Search className="w-4 h-4" />
                          <span>{doc.benchmark_count?.retrieval || 0} Retrieval</span>
                        </div>
                        <div className="flex items-center gap-2 px-3 py-1.5 bg-purple-50 border border-purple-200 text-purple-700 rounded-2xl text-sm font-medium">
                          <Bot className="w-4 h-4" />
                          <span>{doc.benchmark_count?.llm || 0} LLM</span>
                        </div>
                      </div>

                      {/* Actions */}
                      <div className="flex gap-3">
                        <Link
                          to={`/documents/${doc.id}`}
                          className="btn-primary text-sm flex items-center gap-2"
                        >
                          <Eye className="w-4 h-4" />
                          View Benchmarks ({totalBenchmarks})
                        </Link>
                        <button
                          onClick={() => handleDelete(doc.id, doc.filename)}
                          className="px-5 py-2.5 text-sm border border-red-300 text-red-600 rounded-full hover:bg-red-50 transition-colors inline-flex items-center justify-center gap-2"
                        >
                          <Trash2 className="w-4 h-4" />
                          Delete
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};

export default Documents;
