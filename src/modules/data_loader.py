"""
data_loader.py

Enhanced data loader for multiple QA datasets with document management
"""

import json
import os
from typing import Dict, List, Tuple, Optional
from datasets import load_dataset
import pickle
from tqdm import tqdm

class DataLoader:
    def __init__(self, data_dir: str = "src/data"):
        """
        Initialize DataLoader with data directory path.
        """
        self.data_dir = data_dir
        self.documents = {}  # doc_id -> text mapping
        self.doc_index = {}  # for reverse lookup
        self.dataset_cache = {}
        
        # Create data directory if it doesn't exist
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(os.path.join(data_dir, "indexes"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "cache"), exist_ok=True)

    def load_qa_dataset(self, dataset_name: str, split: str = "validation", 
                       sample_size: Optional[int] = None) -> List[Dict]:
        """
        Load QA dataset from HuggingFace with caching support.
        Returns list of {'question': str, 'answers': list, 'context': str}
        """
        cache_key = f"{dataset_name}_{split}_{sample_size}"
        cache_path = os.path.join(self.data_dir, "cache", f"{cache_key}.pkl")
        
        # Check cache first
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        
        # Load dataset with appropriate config
        if dataset_name == "trivia_qa":
            dataset = load_dataset(dataset_name, "rc", split=split)  # Use 'rc' config for TriviaQA
        else:
            dataset = load_dataset(dataset_name, split=split)
        
        # Process based on dataset format
        processed_data = []
        
        if dataset_name == "squad_v2":
            for idx, item in enumerate(tqdm(dataset, desc=f"Processing {dataset_name}")):
                if sample_size and idx >= sample_size:
                    break
                    
                processed_item = {
                    'question': item['question'],
                    'answers': item['answers']['text'] if item['answers']['text'] else [],
                    'context': item['context'],
                    'id': item['id'],
                    'is_impossible': item.get('is_impossible', False)
                }
                processed_data.append(processed_item)
                
        elif dataset_name == "natural_questions":
            for idx, item in enumerate(tqdm(dataset, desc=f"Processing {dataset_name}")):
                if sample_size and idx >= sample_size:
                    break
                    
                # Extract short answers safely
                short_answers = []
                try:
                    annotations = item.get('annotations', {})
                    if isinstance(annotations, dict) and 'short_answers' in annotations:
                        short_answers_data = annotations['short_answers']
                        if isinstance(short_answers_data, list) and len(short_answers_data) > 0:
                            # Get the first annotation's short answers
                            first_annotation = short_answers_data[0] if isinstance(short_answers_data[0], dict) else {}
                            if 'start_token' in first_annotation and first_annotation['start_token'] >= 0:
                                tokens = item['document']['tokens']['token']
                                answer = ' '.join(tokens[first_annotation['start_token']:first_annotation['end_token']])
                                short_answers.append(answer)
                except Exception as e:
                    # Skip problematic entries
                    pass
                
                # Extract context safely
                context = ""
                try:
                    if 'document' in item and 'tokens' in item['document']:
                        tokens = item['document']['tokens']['token']
                        context = ' '.join(tokens[:500])  # First 500 tokens
                except:
                    context = ""
                
                processed_item = {
                    'question': item.get('question', {}).get('text', ''),
                    'answers': short_answers,
                    'context': context,
                    'id': str(item.get('id', idx))
                }
                
                # Only add if we have a valid question
                if processed_item['question']:
                    processed_data.append(processed_item)
                
        elif dataset_name == "trivia_qa":
            for idx, item in enumerate(tqdm(dataset, desc=f"Processing {dataset_name}")):
                if sample_size and idx >= sample_size:
                    break
                    
                # Extract answers
                answers = []
                if 'answer' in item and item['answer']:
                    answers.append(item['answer']['value'])
                    if 'aliases' in item['answer']:
                        answers.extend(item['answer']['aliases'])
                
                # Extract context from search results
                context = ""
                if 'search_results' in item and item['search_results']:
                    contexts = item['search_results'].get('search_context', [])
                    if contexts:
                        context = ' '.join(contexts[:3])  # Use first 3 search results
                
                processed_item = {
                    'question': item.get('question', ''),
                    'answers': answers,
                    'context': context,
                    'id': item.get('question_id', str(idx))
                }
                
                # Only add if we have a valid question
                if processed_item['question']:
                    processed_data.append(processed_item)
        
        # Cache processed data
        with open(cache_path, 'wb') as f:
            pickle.dump(processed_data, f)
            
        return processed_data

    def build_document_collection(self, qa_data: List[Dict]) -> None:
        """
        Build document collection from QA dataset contexts.
        """
        print("Building document collection...")
        doc_id = 0
        
        for item in tqdm(qa_data):
            if item['context'] and item['context'] not in self.doc_index:
                self.documents[doc_id] = {
                    'text': item['context'],
                    'doc_id': doc_id
                }
                self.doc_index[item['context']] = doc_id
                doc_id += 1
        
        print(f"Built collection with {len(self.documents)} unique documents")
        
        # Save document collection
        doc_path = os.path.join(self.data_dir, "documents.json")
        with open(doc_path, 'w', encoding='utf-8') as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)

    def load_documents(self, filename: str = "documents.json") -> None:
        """
        Load pre-built document collection from file.
        """
        filepath = os.path.join(self.data_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                self.documents = json.load(f)
                # Convert string keys back to int
                self.documents = {int(k): v for k, v in self.documents.items()}
                # Rebuild reverse index
                for doc_id, doc_data in self.documents.items():
                    if isinstance(doc_data, dict) and 'text' in doc_data:
                        self.doc_index[doc_data['text']] = doc_id
                    else:
                        self.doc_index[doc_data] = doc_id
            print(f"Loaded {len(self.documents)} documents")
        else:
            print(f"Document file {filepath} not found")

    def get_document_text(self, doc_id: int) -> str:
        """
        Retrieve document text by ID.
        """
        doc = self.documents.get(doc_id, {})
        if isinstance(doc, dict):
            return doc.get('text', '')
        return str(doc)  # For backward compatibility
    
    def get_all_documents(self) -> Dict[int, str]:
        """
        Get all documents in the collection.
        """
        return self.documents
    
    def save_embeddings(self, embeddings, filename: str = "embeddings.pkl"):
        """
        Save document embeddings for FAISS index.
        """
        emb_path = os.path.join(self.data_dir, "indexes", filename)
        with open(emb_path, 'wb') as f:
            pickle.dump(embeddings, f)
    
    def load_embeddings(self, filename: str = "embeddings.pkl"):
        """
        Load document embeddings.
        """
        emb_path = os.path.join(self.data_dir, "indexes", filename)
        if os.path.exists(emb_path):
            with open(emb_path, 'rb') as f:
                return pickle.load(f)
        return None
