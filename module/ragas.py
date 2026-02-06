from langchain.prompts import ChatPromptTemplate
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import pickle

import os

class RAGEval:
    def __init__(self, llm_model, vector_dir):
        self.llm_model = llm_model
        self.vector_dir = vector_dir
        self._initialized = False
        
        # Inisialisasi variabel untuk mencegah error
        self.vector_store = None
        self.vector_retriever = None
        self.bm25_retriever = None
        self.hybrid_retriever = None
        self.text_prompt_template = None
        self.img_prompt_template = None
    
    def _ensure_initialized(self):
        """Lazy initialization - hanya load saat dibutuhkan"""
        if self._initialized:
            return
        
        # EMBEDDING_NAME = "LazarusNLP/all-indobert-base-v2"
        EMBEDDING_NAME = "text-embedding-3-small"
        COLLECTION_NAME = "grape_vector_store"
        BM25_INDEX_PATH = "./bm25_index_openai_small.pkl"
        
        if not os.path.exists(self.vector_dir):
            print(f"Vector store directory '{self.vector_dir}' not found. RAG chatbot will not be available.")
            self._initialized = True  # Set true untuk menghindari loop
            return
        
        print(f"Vector store directory '{self.vector_dir}' found.")
        
        if os.path.exists(BM25_INDEX_PATH):
            with open(BM25_INDEX_PATH, "rb") as f:
                self.bm25_retriever = pickle.load(f)
            # print("BM25 index loaded from file.")
        else:
            print(f"Warning: BM25 index file not found at {BM25_INDEX_PATH}. BM25 retriever will not be available.")
            self.bm25_retriever = None
        
        try:
            embedding_model = OpenAIEmbeddings(
                model=EMBEDDING_NAME,
                openai_api_key=os.getenv("OPENAI_API_KEY")
            )

            vector_store = Chroma(
                persist_directory=self.vector_dir,
                embedding_function=embedding_model,
                # collection_name=COLLECTION_NAME
            )

            self.vector_store = vector_store
            print("RAG chatbot initialized successfully.")
            # print(f"Loaded existing vectorstore with {vector_store._collection.count()} documents")
            
            # Setup retrievers
            self.vector_retriever = vector_store.as_retriever(
                search_kwargs={"k": 5}
            )
            
            if self.bm25_retriever:
                self.hybrid_retriever = EnsembleRetriever(
                    retrievers=[self.vector_retriever, self.bm25_retriever],
                    weights=[0.7, 0.3]
                )
            else:
                # Fallback hanya ke vector retriever jika BM25 gagal dimuat
                self.hybrid_retriever = self.vector_retriever
                print("Warning: Using only vector retriever as fallback.")
                
            self.text_prompt_template = ChatPromptTemplate.from_template("""
Anda adalah AI asisten yang membahas mengenai tanaman anggur di Indonesia.
Gunakan data berikut untuk menjawab:

=== KONTEN DOKUMEN ===
{context}

=== PERTANYAAN PENGGUNA ===
{question}

Berikan jawaban:
- Akurat
- Bahasa Indonesia
- Singkat dan mudah dipahami oleh semua kalangan
- Jangan membuat jawaban yang tidak ada di konteks (jika tidak ada, katakan 'Maaf, saya tidak menemukan informasi yang relevan, silakan bertanya pada sumber lain.')
""")
            self._initialized = True
            
        except Exception as e:
            print(f"Error initializing RAG chatbot: {e}")
            self.vector_store = None
            self._initialized = True  # Set true untuk menghindari loop inisialisasi

    def hybrid_search(self, user_message):
            """Perform hybrid search dengan RAG"""
            # Ensure initialized sebelum digunakan
            self._ensure_initialized()
            
            # Cek apakah RAG berhasil diinisialisasi
            if self.hybrid_retriever is None:
                return "Maaf, sistem RAG belum tersedia. Silakan coba lagi nanti."
            
            try:
                docs = self.hybrid_retriever.invoke(user_message)
                context = "\n\n".join([d.page_content for d in docs])

                chain = self.text_prompt_template | self.llm_model
                response = chain.invoke({
                    "context": context,
                    "question": user_message,
                })
                ai_response_text = response.content
                
                return ai_response_text
                
            except Exception as e:
                print(f"Error in hybrid search: {e}")
                return "Maaf, terjadi kesalahan saat memproses pertanyaan Anda. Silakan coba lagi."