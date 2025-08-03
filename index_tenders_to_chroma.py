import mysql.connector
import chromadb
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv
import uuid
import numpy as np
from tqdm import tqdm
import multiprocessing as mp
from functools import partial
import json

load_dotenv()

# Configuration for large scale processing
BATCH_SIZE = 1000  # Process in batches
EMBEDDING_DIMENSION = 384  # for all-MiniLM-L6-v2
NUM_PROCESSES = min(8, mp.cpu_count())  # Parallel processing

def process_batch(batch_data, model_name="all-MiniLM-L6-v2"):
    """Process a batch of records and return documents with embeddings"""
    model = SentenceTransformer(model_name)
    
    documents = []
    embeddings = []
    metadatas = []
    ids = []
    
    for row in batch_data:
        # Unpack all relevant fields
        (
            tender_id, tender_name, description, department_id, estimated_value, tender_fee, emd,
            bid_start_date, bid_due_date, bid_open_date, bid_doc_submission_end_date
        ) = row
        
        # Create focused document (single representation for speed)
        text = (
            f"Tender: {tender_name}. "
            f"Description: {description[:500]}. "
            f"Dept: {department_id}. "
            f"Estimated Value: {estimated_value}. "
            f"Tender Fee: {tender_fee}. "
            f"EMD: {emd}. "
            f"Bid Start Date: {bid_start_date}. "
            f"Bid Due Date: {bid_due_date}. "
            f"Bid Open Date: {bid_open_date}. "
            f"Bid Doc Submission End Date: {bid_doc_submission_end_date}."
        )
        
        # Generate embedding
        embedding = model.encode(text, normalize_embeddings=True)
        
        documents.append(text)
        embeddings.append(embedding.tolist())
        ids.append(f"tender_{tender_id}")
        metadatas.append({
            "tender_id": str(tender_id),
            "tender_name": tender_name,
            "description": (description or "")[:1000],
            "department_id": str(department_id),
            "estimated_value": str(estimated_value),
            "tender_fee": str(tender_fee),
            "emd": str(emd),
            "bid_start_date": str(bid_start_date),
            "bid_due_date": str(bid_due_date),
            "bid_open_date": str(bid_open_date),
            "bid_doc_submission_end_date": str(bid_doc_submission_end_date)
        })
    
    return {
        'documents': documents,
        'embeddings': embeddings,
        'ids': ids,
        'metadatas': metadatas
    }

def fetch_data_in_batches(batch_size=BATCH_SIZE):
    """Generator to fetch data in batches"""
    conn = mysql.connector.connect(
        host=os.getenv("MYSQL_ADDON_HOST"),
        user=os.getenv("MYSQL_ADDON_USER"),
        password=os.getenv("MYSQL_ADDON_PASSWORD"),
        database=os.getenv("MYSQL_ADDON_DB"),
        port=int(os.getenv("MYSQL_ADDON_PORT", 3306))
    )
    cursor = conn.cursor()
    
    # Get total count first
    cursor.execute("SELECT COUNT(*) FROM ts_tenders WHERE tender_name IS NOT NULL")
    total_rows = cursor.fetchone()[0]
    print(f"Total rows to process: {total_rows:,}")
    
    # Fetch in batches using LIMIT and OFFSET
    offset = 0
    while True:
        cursor.execute(f"""
            SELECT id, tender_name, description, department_id, estimated_value, tender_fee, emd, bid_start_date, bid_due_date, bid_open_date, bid_doc_submission_end_date
            FROM ts_tenders 
            WHERE tender_name IS NOT NULL
            LIMIT {batch_size} OFFSET {offset}
        """)
        
        batch = cursor.fetchall()
        if not batch:
            break
            
        yield batch
        offset += batch_size
    
    conn.close()

def main():
    print("🚀 Starting optimized indexing for million+ rows...")
    
    # Setup ChromaDB with optimized settings
    chroma_client = chromadb.PersistentClient(path="chroma_db")
    
    # Delete existing collection
    if "tenders" in [c.name for c in chroma_client.list_collections()]:
        print("Deleting existing collection...")
        chroma_client.delete_collection("tenders")
    
    # Create collection with metadata for better performance
    collection = chroma_client.create_collection(
        name="tenders",
        metadata={
            "description": "Optimized tender documents for million+ rows",
            "embedding_dimension": EMBEDDING_DIMENSION
        }
    )
    
    total_processed = 0
    
    # Process data in batches
    print("Processing batches...")
    for batch_data in tqdm(fetch_data_in_batches(), desc="Processing batches"):
        try:
            # Process batch (can be parallelized further if needed)
            result = process_batch(batch_data)
            
            # Add to ChromaDB in batch
            collection.add(
                documents=result['documents'],
                embeddings=result['embeddings'],
                ids=result['ids'],
                metadatas=result['metadatas']
            )
            
            total_processed += len(batch_data)
            
            if total_processed % 10000 == 0:
                print(f"Processed {total_processed:,} records...")
                
        except Exception as e:
            print(f"Error processing batch: {e}")
            continue
    
    print(f"✅ Successfully indexed {total_processed:,} documents")
    
    # Test retrieval performance
    print("\n🧪 Testing retrieval performance...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    test_queries = [
        "software development",
        "construction project", 
        "IT services"
    ]
    
    import time
    for query in test_queries:
        start_time = time.time()
        
        query_embedding = model.encode(query, normalize_embeddings=True).tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3,
            include=["documents", "distances"]
        )
        
        end_time = time.time()
        print(f"Query '{query}': {end_time - start_time:.3f}s")
    
    print("\n✅ Indexing complete! Your system is optimized for million+ rows.")

if __name__ == "__main__":
    main()