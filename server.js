const express = require('express');
const multer = require('multer');
const cors = require('cors');
const path = require('path');
const fs = require('fs');
const pdfParse = require('pdf-parse');
const { GoogleGenerativeAI } = require('@google/generative-ai');
require('dotenv').config();

const app = express();
const PORT = process.env.PORT || 3001;

// Middleware
app.use(cors());
app.use(express.json());
app.use('/uploads', express.static('uploads'));

// Create uploads directory if it doesn't exist
if (!fs.existsSync('uploads')) {
  fs.mkdirSync('uploads');
}

// Configure multer for file uploads
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, 'uploads/');
  },
  filename: (req, file, cb) => {
    const uniqueSuffix = Date.now() + '-' + Math.round(Math.random() * 1E9);
    cb(null, file.fieldname + '-' + uniqueSuffix + path.extname(file.originalname));
  }
});

const upload = multer({ 
  storage: storage,
  limits: {
    fileSize: 50 * 1024 * 1024 // 50MB limit
  },
  fileFilter: (req, file, cb) => {
    if (file.mimetype === 'application/pdf') {
      cb(null, true);
    } else {
      cb(new Error('Only PDF files are allowed'));
    }
  }
});

// Initialize Google Generative AI
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

// Store for processed documents (in production, use a database)
const documentStore = new Map();

// Helper function to chunk text with memory optimization
function chunkText(text, maxChunkSize = 1000, overlap = 200) {
  // Limit total text size to prevent memory issues
  const maxTextSize = 500000; // 500KB limit
  if (text.length > maxTextSize) {
    console.log(`Text too large (${text.length} chars), truncating to ${maxTextSize} chars`);
    text = text.substring(0, maxTextSize);
  }

  const chunks = [];
  let start = 0;
  
  while (start < text.length) {
    let end = Math.min(start + maxChunkSize, text.length);
    
    // Try to find a sentence boundary near the end
    if (end < text.length) {
      const lastSentence = text.lastIndexOf('.', end);
      const lastNewline = text.lastIndexOf('\n', end);
      const boundary = Math.max(lastSentence, lastNewline);
      
      if (boundary > start + maxChunkSize * 0.7) {
        end = boundary + 1;
      }
    }
    
    const chunk = text.slice(start, end).trim();
    if (chunk.length > 0) {
      chunks.push({
        text: chunk,
        startIndex: start,
        endIndex: end
      });
    }
    
    start = end - overlap;
    if (start >= text.length) break;
    
    // Prevent too many chunks
    if (chunks.length > 100) {
      console.log(`Limiting chunks to 100 to prevent memory issues`);
      break;
    }
  }
  
  return chunks;
}

// Helper function to estimate page number from text position
function estimatePageNumber(position, totalLength, totalPages) {
  const percentage = position / totalLength;
  return Math.max(1, Math.ceil(percentage * totalPages));
}

// Helper function to create embeddings using Gemini with memory management
async function createEmbeddings(texts) {
  try {
    const model = genAI.getGenerativeModel({ model: "embedding-001" });
    const embeddings = [];
    const batchSize = 10; // Process in smaller batches
    
    console.log(`Processing ${texts.length} chunks in batches of ${batchSize}`);
    
    // Process embeddings in small batches to avoid memory issues
    for (let i = 0; i < texts.length; i += batchSize) {
      const batch = texts.slice(i, i + batchSize);
      console.log(`Processing batch ${Math.floor(i/batchSize) + 1}/${Math.ceil(texts.length/batchSize)}`);
      
      for (const text of batch) {
        try {
          // Limit text size for embedding to prevent memory issues
          const truncatedText = text.length > 2000 ? text.substring(0, 2000) : text;
          const result = await model.embedContent(truncatedText);
          embeddings.push(result.embedding.values);
        } catch (embeddingError) {
          console.warn('Failed to create embedding for chunk, using empty array:', embeddingError.message);
          embeddings.push(new Array(768).fill(0)); // Default embedding size
        }
        
        // Small delay to respect rate limits and reduce memory pressure
        await new Promise(resolve => setTimeout(resolve, 200));
      }
      
      // Force garbage collection between batches if available
      if (global.gc) {
        global.gc();
      }
      
      // Additional delay between batches
      await new Promise(resolve => setTimeout(resolve, 500));
    }
    
    return embeddings;
  } catch (error) {
    console.error('Error creating embeddings:', error);
    throw error;
  }
}

// Helper function to calculate cosine similarity
function cosineSimilarity(a, b) {
  let dotProduct = 0;
  let normA = 0;
  let normB = 0;
  
  for (let i = 0; i < a.length; i++) {
    dotProduct += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  
  return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

// Helper function to find relevant chunks using simple keyword matching as fallback
function findRelevantChunksByKeywords(query, chunks, topK = 3) {
  const queryWords = query.toLowerCase().split(/\s+/);
  
  const scoredChunks = chunks.map((chunk, index) => {
    const chunkText = chunk.text.toLowerCase();
    let score = 0;
    
    // Count keyword matches
    queryWords.forEach(word => {
      const matches = (chunkText.match(new RegExp(word, 'g')) || []).length;
      score += matches;
    });
    
    // Boost score for exact phrase matches
    if (chunkText.includes(query.toLowerCase())) {
      score += 10;
    }
    
    return {
      index,
      chunk,
      similarity: score,
      keywordScore: score
    };
  });
  
  return scoredChunks
    .filter(item => item.similarity > 0)
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, topK);
}

// Helper function to find relevant chunks using embeddings
async function findRelevantChunks(query, documentData, topK = 3) {
  try {
    // Try using embeddings first
    if (documentData.embeddings && documentData.embeddings.length > 0) {
      const model = genAI.getGenerativeModel({ model: "embedding-001" });
      const result = await model.embedContent(query);
      const queryVector = result.embedding.values;
      
      // Calculate similarities with all chunks
      const similarities = documentData.chunks.map((chunk, index) => ({
        index,
        chunk,
        similarity: cosineSimilarity(queryVector, documentData.embeddings[index])
      }));
      
      // Sort by similarity and return top K
      const results = similarities
        .sort((a, b) => b.similarity - a.similarity)
        .slice(0, topK);
      
      // If we have good similarity scores, return them
      if (results[0] && results[0].similarity > 0.3) {
        return results;
      }
    }
    
    // Fallback to keyword-based search
    console.log('Using keyword-based search as fallback');
    return findRelevantChunksByKeywords(query, documentData.chunks, topK);
    
  } catch (error) {
    console.error('Error finding relevant chunks, using keyword fallback:', error);
    // Fallback to keyword-based search
    return findRelevantChunksByKeywords(query, documentData.chunks, topK);
  }
}

// Routes

// Health check
app.get('/api/health', (req, res) => {
  res.json({ 
    status: 'OK', 
    message: 'Server is running with Google Gemini AI',
    timestamp: new Date().toISOString()
  });
});

// Upload and process PDF with memory optimization
app.post('/api/upload', upload.single('pdf'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No file uploaded' });
    }

    const filePath = req.file.path;
    const fileName = req.file.originalname;
    
    console.log(`Processing PDF: ${fileName}`);
    
    // Read and parse PDF
    const dataBuffer = fs.readFileSync(filePath);
    const pdfData = await pdfParse(dataBuffer);
    
    let text = pdfData.text;
    const totalPages = pdfData.numpages;
    
    // Clean up text to reduce memory usage
    text = text.replace(/\s+/g, ' ').trim();
    
    console.log(`Extracted text: ${text.length} characters from ${totalPages} pages`);
    
    // Chunk the text with memory limits
    const chunks = chunkText(text);
    console.log(`Created ${chunks.length} chunks from PDF`);
    
    // Add page number estimation to chunks
    const enhancedChunks = chunks.map(chunk => ({
      ...chunk,
      page: estimatePageNumber(chunk.startIndex, text.length, totalPages)
    }));
    
    let embeddings = [];
    let embeddingError = null;
    
    try {
      // Only create embeddings if we have a reasonable number of chunks
      if (enhancedChunks.length <= 50) {
        console.log('Creating embeddings...');
        const chunkTexts = enhancedChunks.map(chunk => chunk.text);
        embeddings = await createEmbeddings(chunkTexts);
        console.log(`Created ${embeddings.length} embeddings`);
      } else {
        console.log('Too many chunks for embeddings, will use keyword-based search only');
        embeddingError = 'Too many chunks - using keyword search';
      }
    } catch (error) {
      embeddingError = error.message;
      console.warn('Failed to create embeddings, will use keyword-based search:', error.message);
      // Continue without embeddings - keyword search will be used
    }
    
    // Store processed document
    documentStore.set(fileName, {
      fileName,
      filePath,
      totalPages,
      fullText: text.length > 100000 ? text.substring(0, 100000) : text, // Limit stored text
      chunks: enhancedChunks,
      embeddings,
      processedAt: new Date().toISOString(),
      embeddingError
    });
    
    // Clean up the original file to save memory
    try {
      fs.unlinkSync(filePath);
    } catch (cleanupError) {
      console.warn('Could not delete uploaded file:', cleanupError.message);
    }
    
    // Force garbage collection if available
    if (global.gc) {
      global.gc();
    }
    
    res.json({
      success: true,
      message: 'PDF processed successfully',
      fileName,
      totalPages,
      chunksCreated: chunks.length,
      embeddingsCreated: embeddings.length,
      searchMethod: embeddings.length > 0 ? 'semantic + keyword' : 'keyword only',
      warning: embeddingError ? `Embeddings disabled: ${embeddingError}` : null
    });
    
  } catch (error) {
    console.error('Error processing PDF:', error);
    
    // Clean up file if it exists
    if (req.file && req.file.path) {
      try {
        fs.unlinkSync(req.file.path);
      } catch (cleanupError) {
        console.warn('Could not delete file after error:', cleanupError.message);
      }
    }
    
    // Force garbage collection if available
    if (global.gc) {
      global.gc();
    }
    
    res.status(500).json({ 
      error: 'Failed to process PDF',
      details: error.message,
      suggestion: 'Try uploading a smaller PDF or restart the server'
    });
  }
});

// Chat with PDF using Gemini
app.post('/api/chat', async (req, res) => {
  try {
    const { message, fileName } = req.body;
    
    if (!message || !fileName) {
      return res.status(400).json({ error: 'Message and fileName are required' });
    }
    
    const documentData = documentStore.get(fileName);
    if (!documentData) {
      return res.status(404).json({ error: 'Document not found. Please upload the PDF again.' });
    }
    
    console.log(`Processing query: "${message}" for document: ${fileName}`);
    
    // Find relevant chunks
    const relevantChunks = await findRelevantChunks(message, documentData, 4);
    
    if (relevantChunks.length === 0) {
      return res.json({
        response: "I couldn't find relevant information in the document to answer your question. Could you try rephrasing or asking about something else?",
        citations: []
      });
    }
    
    // Prepare context for Gemini
    const context = relevantChunks
      .map((item, index) => `[Context ${index + 1} - Page ${item.chunk.page}]: ${item.chunk.text}`)
      .join('\n\n');
    
    const prompt = `You are an AI assistant helping users understand a PDF document. Answer the user's question based on the provided context from the document.

Context from the document:
${context}

User's question: ${message}

Please provide a comprehensive answer based on the context above. If the context doesn't contain enough information to fully answer the question, say so and provide what information is available. Keep your response concise but informative. Do not make up information that is not in the provided context.`;

    // Call Gemini API
    const model = genAI.getGenerativeModel({ 
      model: "gemini-1.5-flash",
      generationConfig: {
        maxOutputTokens: 500,
        temperature: 0.3,
      }
    });

    const result = await model.generateContent(prompt);
    const response = result.response.text();

    // Extract citations from relevant chunks
    const citations = relevantChunks.map(item => ({
      page: item.chunk.page,
      similarity: item.similarity || item.keywordScore || 0,
      preview: item.chunk.text.substring(0, 100) + '...'
    }));

    res.json({
      response,
      citations,
      relevantChunks: relevantChunks.length,
      searchMethod: relevantChunks[0]?.similarity ? 'semantic' : 'keyword'
    });

  } catch (error) {
    console.error('Error in chat:', error);
    res.status(500).json({
      error: 'Failed to process chat message',
      details: error.message
    });
  }
});

// Get document info
app.get('/api/document/:fileName', (req, res) => {
  const { fileName } = req.params;
  const documentData = documentStore.get(fileName);
  
  if (!documentData) {
    return res.status(404).json({ error: 'Document not found' });
  }
  
  res.json({
    fileName: documentData.fileName,
    totalPages: documentData.totalPages,
    chunksCreated: documentData.chunks.length,
    embeddingsCreated: documentData.embeddings.length,
    processedAt: documentData.processedAt
  });
});

// List all documents
app.get('/api/documents', (req, res) => {
  const documents = Array.from(documentStore.values()).map(doc => ({
    fileName: doc.fileName,
    totalPages: doc.totalPages,
    chunksCreated: doc.chunks.length,
    embeddingsCreated: doc.embeddings.length,
    processedAt: doc.processedAt
  }));
  
  res.json({ documents });
});

// Error handling middleware
app.use((error, req, res, next) => {
  if (error instanceof multer.MulterError) {
    if (error.code === 'LIMIT_FILE_SIZE') {
      return res.status(400).json({ error: 'File too large. Maximum size is 50MB.' });
    }
  }
  
  console.error('Unhandled error:', error);
  res.status(500).json({ error: 'Internal server error' });
});

// 404 handler
app.use((req, res) => {
  res.status(404).json({ error: 'Route not found' });
});

// Start server
app.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
  console.log(`Health check: http://localhost:${PORT}/api/health`);
  console.log(`Using Google Gemini AI`);
  
  if (!process.env.GEMINI_API_KEY) {
    console.warn('WARNING: GEMINI_API_KEY not found in environment variables');
    console.warn('Please add your Google AI API key to the .env file');
  } else {
    console.log('Gemini API key loaded successfully');
  }
});