import os
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from fastapi import FastAPI
from pydantic import BaseModel
import requests
from dotenv import load_dotenv
import mysql.connector
import json
import re
import random
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import threading

load_dotenv()

app = FastAPI()

# Configuration
GEMINI_API_KEY = os.getenv("GOOGLE_GEMINI_API_KEY")
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1/models/gemini-1.5-flash:generateContent?key=" + GEMINI_API_KEY

# Multilingual query preprocessing
def translate_query_to_english(query: str) -> str:
    """Translate non-English queries to English using Gemini"""
    # Check if query contains non-English characters (Hindi, etc.)
    has_non_english = any('\u0900' <= char <= '\u097F' for char in query)  # Hindi range
    
    if not has_non_english:
        return query  # Already English
    
    try:
        # Use Gemini to translate to English
        translation_prompt = f"""Translate this query to clear, concise English for a tender database search. 
        Keep technical terms and tender-related vocabulary accurate.
        
        Query: {query}
        
        English translation:"""
        
        translated = call_gemini_api_sync(translation_prompt)
        print(f"ORIGINAL QUERY: {query}", flush=True)
        print(f"TRANSLATED QUERY: {translated}", flush=True)
        return translated.strip()
        
    except Exception as e:
        print(f"TRANSLATION ERROR: {e}", flush=True)
        return query  # Fallback to original

def translate_response_to_original(response: str, original_query: str) -> str:
    """Translate response back to the original query language"""
    # Check if original query was non-English
    has_non_english = any('\u0900' <= char <= '\u097F' for char in original_query)
    
    if not has_non_english:
        return response  # Already English
    
    try:
        # Use Gemini to translate response back
        translation_prompt = f"""Translate this response back to the same language as the original query.
        Keep the response natural and accurate.
        
        Original query: {original_query}
        Response to translate: {response}
        
        Translated response:"""
        
        translated = call_gemini_api_sync(translation_prompt)
        print(f"ORIGINAL RESPONSE: {response}", flush=True)
        print(f"TRANSLATED RESPONSE: {translated}", flush=True)
        return translated.strip()
        
    except Exception as e:
        print(f"RESPONSE TRANSLATION ERROR: {e}", flush=True)
        return response  # Fallback to original

# MySQL connection config (single connection approach)
MYSQL_CONFIG = {
    'host': os.getenv("MYSQL_ADDON_HOST"),
    'user': os.getenv("MYSQL_ADDON_USER"),
    'password': os.getenv("MYSQL_ADDON_PASSWORD"),
    'database': os.getenv("MYSQL_ADDON_DB"),
    'port': int(os.getenv("MYSQL_ADDON_PORT", 3306)),
    'autocommit': True,
    'connection_timeout': 10,
    'sql_mode': 'TRADITIONAL'
}

# Thread-safe connection management
connection_lock = threading.Lock()
_connection = None

def get_db_connection():
    """Get a single reusable database connection with proper error handling"""
    global _connection
    
    with connection_lock:
        try:
            # Check if connection exists and is alive
            if _connection and _connection.is_connected():
                _connection.ping(reconnect=True, attempts=1, delay=0)
                return _connection
            
            # Create new connection if needed
            if _connection:
                try:
                    _connection.close()
                except:
                    pass
            
            _connection = mysql.connector.connect(**MYSQL_CONFIG)
            print("New MySQL connection established", flush=True)
            return _connection
            
        except mysql.connector.Error as e:
            print(f"MySQL connection error: {e}", flush=True)
            _connection = None
            raise e

# Simple in-memory cache to reduce DB calls
cache = {}
CACHE_TTL = 1800  # 30 minutes

def get_cached_or_compute(key: str, compute_func, ttl: int = CACHE_TTL):
    """Simple cache with TTL"""
    now = time.time()
    
    if key in cache:
        value, timestamp = cache[key]
        if now - timestamp < ttl:
            return value
    
    # Compute new value
    value = compute_func()
    cache[key] = (value, now)
    return value

# Initialize embedding model and Chroma client once
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize ChromaDB with error handling
try:
    chroma_client = chromadb.PersistentClient(path="chroma_db")
    print("ChromaDB connected successfully")
except Exception as e:
    print(f"ChromaDB error: {e}")
    chroma_client = None

# Thread pool for concurrent operations (reduced size)
executor = ThreadPoolExecutor(max_workers=2)

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: list[Message]

@lru_cache(maxsize=1)
def get_database_schema_cached():
    """Cache database schema since it rarely changes"""
    def compute_schema():
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            
            cursor.execute("SHOW TABLES")
            tables = [row[0] for row in cursor.fetchall()]
            
            schema = ""
            for table in tables:
                cursor.execute(f"DESCRIBE {table}")
                columns = cursor.fetchall()
                schema += f"Table: {table}\n"
                for col in columns:
                    schema += f"  {col[0]}: {col[1]}\n"
            
            cursor.close()
            return schema
            
        except Exception as e:
            print("SCHEMA ERROR:", e, flush=True)
            return ""

    return get_cached_or_compute("db_schema", compute_schema, ttl=3600)

def retrieve_relevant_context_fast(query: str, k: int = 20):
    """Universal retrieval with caching - works for ANY category and language"""
    # Translate query to English for better retrieval
    english_query = translate_query_to_english(query)
    cache_key = f"retrieval_{hash(english_query)}_{k}"
    
    def compute_retrieval():
        if not chroma_client:
            return []
        
        try:
            collection = chroma_client.get_collection("tenders")
            query_embedding = model.encode(english_query).tolist()
            
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"]
            )
            
            context = []
            for i, doc in enumerate(results['documents'][0]):
                metadata = results['metadatas'][0][i]
                distance = results['distances'][0][i]
                context.append({
                    'document': doc,
                    'metadata': metadata,
                    'relevance_score': 1 - distance
                })
            
            return context
            
        except Exception as e:
            print(f"RETRIEVAL ERROR: {e}", flush=True)
            return []
    
    return get_cached_or_compute(cache_key, compute_retrieval, ttl=900)

def classify_query_fast(query: str) -> str:
    """Fast query classification with caching"""
    cache_key = f"classify_{hash(query)}"
    
    def compute_classification():
        sql_indicators = [
            'count', 'how many', 'total', 'sum', 'average', 'list all', 'show all', 'statistics',
            'highest', 'most expensive', 'expensive', 'cheapest', 'lowest', 'top', 'bottom',
            'june', 'july', 'august', 'september', 'october', 'november', 'december', 'january', 'february', 'march', 'april', 'may',
            'starts', 'starting', 'due', 'closing', 'ending', 'bid', 'tender', 'date', 'dates'
        ]
        query_lower = query.lower()
        sql_score = sum(2 if indicator in query_lower else 0 for indicator in sql_indicators)
        return "sql" if sql_score > 0 else "retrieval"
    
    return get_cached_or_compute(cache_key, compute_classification)

def call_gemini_api_sync(prompt: str) -> str:
    """Synchronous Gemini API call with timeout"""
    try:
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        response = requests.post(GEMINI_API_URL, json=payload, timeout=15)
        return response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        print(f"GEMINI API ERROR: {e}", flush=True)
        raise e

def execute_sql_safe(sql: str):
    """Safe SQL execution with single connection"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(buffered=True)
        
        # Add LIMIT if not present and it's a SELECT without LIMIT
        if sql.lower().startswith('select') and 'limit' not in sql.lower():
            sql += " LIMIT 10"
        
        cursor.execute(sql)
        result = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        cursor.close()
        
        return result, columns
        
    except Exception as e:
        print("SQL ERROR:", e, flush=True)
        raise e

@app.post("/chat")
async def chat(req: ChatRequest):
    start_time = time.time()
    
    # Get the latest user message for processing (not the first one!)
    user_messages = [m.content for m in req.messages if m.role == "user"]
    if not user_messages:
        return {"response": "No user message provided."}
    
    user_message = user_messages[-1]  # Get the LAST user message, not the first
    
    print(f"USER QUERY: {user_message}", flush=True)
    print(f"TOTAL MESSAGES RECEIVED: {len(req.messages)}", flush=True)
    print(f"USER MESSAGES: {user_messages}", flush=True)
    
    # Store original query for response translation
    original_query = user_message
    
    # Create a conversation context for better chat retention
    conversation_context = ""
    if len(req.messages) > 1:
        # Include previous messages for context
        previous_messages = [m.content for m in req.messages[:-1] if m.role == "user"]
        if previous_messages:
            conversation_context = f"Previous conversation context: {' | '.join(previous_messages[-3:])} | "
            print(f"CONVERSATION CONTEXT: {conversation_context}", flush=True)
    
    # Enhanced query processing for follow-up queries
    enhanced_user_message = user_message
    if conversation_context:
        # Check if this is a follow-up query (contains specific follow-up patterns)
        follow_up_patterns = [
            'show me', 'show', 'list', 'get', 'find', 'display',
            'latest', 'recent', 'newest', 'oldest',
            'top', 'bottom', 'first', 'last',
            'them', 'those', 'these', 'it', 'that', 'this',
            'of them', 'from them', 'among them',
            '5 of', '10 of', '3 of', 'some of', 'few of'
        ]
        is_follow_up = any(pattern in user_message.lower() for pattern in follow_up_patterns)
        
        if is_follow_up:
            enhanced_user_message = f"{conversation_context}Current query: {user_message}"
            print(f"ENHANCED QUERY (follow-up): {enhanced_user_message}", flush=True)
        else:
            print(f"REGULAR QUERY: {user_message}", flush=True)
    
    # Check cache for complete response first
    # Only cache based on the actual user message, not conversation context
    # This prevents the same query from getting different results
    response_cache_key = f"response_{hash(user_message)}"
    
    def get_cached_response():
        return cache.get(response_cache_key, (None, 0))[0]
    
    cached_response = get_cached_response()
    if cached_response:
        print(f"CACHE HIT - Response time: {time.time() - start_time:.2f}s", flush=True)
        return {"response": cached_response}
    
    try:
        # Step 1: Get relevant context first (for ANY category/keyword matching)
        # Use conversation context to enhance the query if available
        enhanced_query = enhanced_user_message
        if conversation_context:
            enhanced_query = f"{conversation_context}Current query: {user_message}"
        
        relevant_context = retrieve_relevant_context_fast(enhanced_query, k=20)
        print(f"RETRIEVED CONTEXT COUNT: {len(relevant_context)}", flush=True)
        if relevant_context:
            print(f"FIRST CONTEXT: {relevant_context[0]['document'][:200]}...", flush=True)
            print(f"RELEVANT TENDER IDs: {[ctx['metadata'].get('tender_id', 'N/A') for ctx in relevant_context[:5]]}", flush=True)
        
        # Step 2: Determine if this needs SQL processing (dates, counts, prices)
        # Multilingual keywords for SQL detection
        sql_keywords = [
            'count', 'how many', 'total', 'sum', 'average', 'highest', 'most expensive', 
            'expensive', 'cheapest', 'lowest', 'top', 'bottom', 'june', 'july', 'august', 
            'september', 'october', 'november', 'december', 'january', 'february', 
            'march', 'april', 'may', 'starts', 'starting', 'due', 'closing', 'ending',
            # Show/list keywords that should trigger SQL
            'show me', 'show all', 'list', 'list all', 'all', 'every', 'each',
            # Hindi equivalents
            'कितने', 'कुल', 'सबसे', 'महंगा', 'सस्ता', 'ऊपर', 'नीचे', 'जून', 'जुलाई', 'अगस्त',
            'सितंबर', 'अक्टूबर', 'नवंबर', 'दिसंबर', 'जनवरी', 'फरवरी', 'मार्च', 'अप्रैल', 'मई',
            'शुरू', 'बंद', 'समाप्त', 'दिखाओ', 'सभी', 'हर', 'प्रत्येक'
        ]
        
        needs_sql = any(keyword in user_message.lower() for keyword in sql_keywords)
        
        print(f"NEEDS SQL: {needs_sql}", flush=True)
        
        if needs_sql:
            # Universal approach: Use semantic search results, then apply filters
            schema = get_database_schema_cached()
            if not schema:
                return {"response": "Database schema unavailable."}
            
            # Get tender IDs from relevant context for filtering
            relevant_tender_ids = []
            if relevant_context:
                for ctx in relevant_context:
                    if 'tender_id' in ctx['metadata']:
                        relevant_tender_ids.append(ctx['metadata']['tender_id'])
            
            context_text = "\n".join([ctx['document'] for ctx in relevant_context[:3]]) if relevant_context else ""
            
            # Universal SQL generation - works for ANY category
            if relevant_tender_ids:
                # Use the tender IDs found by semantic search
                tender_ids_str = ",".join(relevant_tender_ids)
                sql_prompt = f"""Schema: {schema}
Context: {context_text}
Conversation Context: {conversation_context}
Relevant tender IDs from semantic search: {tender_ids_str}
Question: {user_message}

Generate a SQL query that:
1. Filters by the relevant tender IDs found through semantic search: WHERE id IN ({tender_ids_str})
2. Applies date/price filters as needed (e.g., MONTH(bid_due_date) = 7 for July)
3. Returns the exact information requested

IMPORTANT: If this is a follow-up query (contains words like "them", "latest", "recent", "5 of them"), 
use the conversation context to understand what "them" refers to. For example:
- If previous context mentions "tribal welfare tenders", then "show me 5 of them" means "show me 5 tribal welfare tenders"
- If previous context mentions "medical tenders", then "latest 3" means "latest 3 medical tenders"

For count queries (how many), use COUNT(*).
For show/list queries (show me all), use SELECT * or SELECT specific columns.
For date queries, use MONTH() or DATE() functions appropriately.
For price queries, use ORDER BY estimated_value DESC.
For "latest" or "recent" queries, use ORDER BY created_at DESC or bid_due_date DESC.

Provide only the SQL query:"""
            else:
                # Fallback: use broader search if no specific tenders found
                sql_prompt = f"""Schema: {schema}
Context: {context_text}
Conversation Context: {conversation_context}
Question: {user_message}

Generate a SQL query that:
1. Uses semantic keywords from the question to filter tenders
2. Applies date/price filters as needed
3. Returns the exact information requested

IMPORTANT: If this is a follow-up query (contains words like "them", "latest", "recent", "5 of them"), 
use the conversation context to understand what "them" refers to.

For count queries (how many), use COUNT(*).
For show/list queries (show me all), use SELECT * or SELECT specific columns.
For date queries, use MONTH() or DATE() functions appropriately.
For price queries, use ORDER BY estimated_value DESC.
For "latest" or "recent" queries, use ORDER BY created_at DESC or bid_due_date DESC.

Provide only the SQL query:"""
            
            sql = await asyncio.get_event_loop().run_in_executor(
                executor, call_gemini_api_sync, sql_prompt
            )
            
            # Clean SQL
            sql = re.sub(r"^```[a-zA-Z]*", "", sql).strip()
            sql = re.sub(r"```$", "", sql).strip()
            sql = sql.split(";\n")[0].strip()
            
            if sql.lower().startswith("sql query:"):
                sql = sql[len("sql query:"):].strip()
            
            if not sql.lower().startswith("select"):
                return {"response": "Only SELECT queries are allowed."}
            
            print(f"GENERATED SQL: {sql}", flush=True)
            
            # Execute SQL
            result, columns = await asyncio.get_event_loop().run_in_executor(
                executor, execute_sql_safe, sql
            )
            
            print(f"SQL RESULT COUNT: {len(result) if result else 0}", flush=True)
            if result:
                print(f"FIRST ROW: {result[0]}", flush=True)
            
            # Debug: Check what months the relevant tenders actually close in
            if relevant_tender_ids and not result:
                debug_sql = f"SELECT id, tender_name, bid_due_date FROM ts_tenders WHERE id IN ({','.join(relevant_tender_ids[:5])}) ORDER BY bid_due_date;"
                print(f"DEBUG SQL: {debug_sql}", flush=True)
                try:
                    debug_result, debug_columns = await asyncio.get_event_loop().run_in_executor(
                        executor, execute_sql_safe, debug_sql
                    )
                    print(f"DEBUG RESULT: {debug_result}", flush=True)
                except Exception as e:
                    print(f"DEBUG ERROR: {e}", flush=True)
            
            if not result:
                response = "No data found for your query."
            else:
                # Format results based on query type
                query_lower = user_message.lower()
                is_count_query = any(word in query_lower for word in ['count', 'how many', 'total', 'कितने', 'कुल'])
                is_show_query = any(word in query_lower for word in ['show', 'list', 'all', 'दिखाओ', 'सभी'])
                
                if len(result) == 1 and len(result[0]) == 1 and is_count_query:
                    # Single count result
                    count_value = result[0][0]
                    response = f"Found {count_value} tenders matching your criteria."
                elif is_show_query:
                    # Show/list query - display detailed results with better formatting
                    response = f"Found {len(result)} tenders:\n\n"
                    for i, row in enumerate(result[:10], 1):  # Limit to 10 rows
                        response += f"**{i}. Tender Details:**\n"
                        
                        # Format each column with better labels
                        for col, val in zip(columns, row):
                            # Clean up column names and format values
                            clean_col = col.replace('_', ' ').title()
                            
                            # Format specific fields
                            if col == 'estimated_value' and val:
                                formatted_val = f"₹{val:,.2f}" if isinstance(val, (int, float)) else str(val)
                            elif col in ['bid_start_date', 'bid_due_date', 'bid_open_date', 'created_at'] and val:
                                # Format dates
                                try:
                                    if isinstance(val, str):
                                        formatted_val = val.split()[0] if ' ' in val else val
                                    else:
                                        formatted_val = str(val).split()[0] if ' ' in str(val) else str(val)
                                except:
                                    formatted_val = str(val)
                            elif col == 'tender_name' and val:
                                # Truncate long tender names
                                formatted_val = str(val)[:100] + "..." if len(str(val)) > 100 else str(val)
                            else:
                                formatted_val = str(val) if val else "N/A"
                            
                            response += f"  • {clean_col}: {formatted_val}\n"
                        
                        response += "\n"  # Add space between tenders
                    
                    if len(result) > 10:
                        response += f"\n... and {len(result) - 10} more tenders."
                else:
                    # Default formatting with better structure
                    response = f"Found {len(result)} results:\n\n"
                    for i, row in enumerate(result[:5], 1):  # Limit to 5 rows
                        response += f"**{i}. Tender:**\n"
                        for col, val in zip(columns, row):
                            clean_col = col.replace('_', ' ').title()
                            formatted_val = str(val) if val else "N/A"
                            response += f"  • {clean_col}: {formatted_val}\n"
                        response += "\n"
        
        else:
            # Pure retrieval approach for general questions about ANY category
            if not relevant_context:
                response = "I couldn't find relevant information for your query."
            else:
                context_text = "\n".join([ctx['document'] for ctx in relevant_context[:5]])
                
                prompt = f"""Based on this context, answer the question:

Context: {context_text}
Conversation Context: {conversation_context}

Question: {user_message}

Provide a detailed answer using the context information:"""
                
                response = await asyncio.get_event_loop().run_in_executor(
                    executor, call_gemini_api_sync, prompt
                )
        
        # Step 3: Translate response back to original language if needed
        final_response = translate_response_to_original(response, original_query)
        
        # Cache the response
        cache[response_cache_key] = (final_response, time.time())
        
        elapsed_time = time.time() - start_time
        print(f"RESPONSE TIME: {elapsed_time:.2f}s", flush=True)
        
        return {"response": final_response}
        
    except Exception as e:
        print(f"ERROR: {e}", flush=True)
        return {"response": "Sorry, I encountered an error processing your request."}

@app.get("/health")
async def health():
    """Health check endpoint"""
    try:
        # Test database connection
        conn = get_db_connection()
        db_status = "connected" if conn and conn.is_connected() else "disconnected"
        
        # Test ChromaDB
        chroma_status = "connected" if chroma_client else "disconnected"
        
        return {
            "status": "healthy",
            "database": db_status,
            "chromadb": chroma_status,
            "cache_size": len(cache)
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.on_event("shutdown")
def shutdown_event():
    """Clean up connections on shutdown"""
    global _connection
    if _connection and _connection.is_connected():
        _connection.close()
        print("Database connection closed")

if __name__ == "__main__":
    print("🔥 Starting connection-optimized server...", flush=True)
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")