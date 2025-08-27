"""
FAISS 검색 테스트 스크립트
기존 인덱스를 사용해서 검색이 정상 작동하는지 확인
"""

import sys
import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Add src to path
sys.path.append('src')

def test_faiss_index(index_path, passages_path):
    """FAISS 인덱스와 passage 검색 테스트"""
    print(f"🔍 Testing FAISS index: {index_path}")
    
    try:
        # 1. 인덱스 로드
        print("📖 Loading FAISS index...")
        index = faiss.read_index(index_path)
        print(f"✅ Index loaded successfully - {index.ntotal} vectors")
        
        # 2. Passages 로드
        print(f"📚 Loading passages from {passages_path}...")
        with open(passages_path, 'r', encoding='utf-8') as f:
            passages = json.load(f)
        print(f"✅ Loaded {len(passages)} passages")
        
        # 3. SentenceTransformer 로드
        print("🤖 Loading SentenceTransformer...")
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        print("✅ Model loaded")
        
        # 4. 테스트 쿼리들
        test_queries = [
            "What is machine learning?",
            "What is the capital of France?", 
            "How does artificial intelligence work?",
            "Explain neural networks",
            "What is Python programming?"
        ]
        
        print("\n" + "="*60)
        print("🧪 Running FAISS Search Tests")
        print("="*60)
        
        for i, query in enumerate(test_queries):
            print(f"\n📝 Query {i+1}: {query}")
            
            try:
                # 쿼리 임베딩
                query_emb = model.encode([query]).astype('float32')
                faiss.normalize_L2(query_emb)
                
                # 검색 수행
                distances, indices = index.search(query_emb, 5)
                
                print(f"   🔍 Top 5 results:")
                for j, (idx, score) in enumerate(zip(indices[0], distances[0])):
                    if idx < len(passages) and idx >= 0:
                        passage = passages[idx]
                        if isinstance(passage, dict):
                            text = passage.get('text', str(passage))
                        else:
                            text = str(passage)
                        print(f"      {j+1}. Score: {score:.3f} - {text[:100]}...")
                    else:
                        print(f"      {j+1}. Invalid index: {idx}")
                        
            except Exception as e:
                print(f"   ❌ Error during search: {e}")
                return False
                
        print("\n✅ All FAISS searches completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ FAISS test failed: {e}")
        return False

def main():
    """메인 테스트 함수"""
    print("🚀 FAISS 검색 테스트 시작")
    
    # 사용 가능한 인덱스와 패시지 파일들
    test_cases = [
        ("data/faiss_indexes/squad_index_backup.faiss", "data/processed/squad/passages.json"),
        ("src/data/faiss.index", "data/processed/squad/passages.json"),
        ("src/data/indexes/faiss_squad_v2.index", "data/processed/squad/squad_v2_passages.json")
    ]
    
    success_count = 0
    
    for index_path, passages_path in test_cases:
        if os.path.exists(index_path) and os.path.exists(passages_path):
            print(f"\n{'='*80}")
            print(f"🧪 Testing: {index_path}")
            print(f"📚 Passages: {passages_path}")
            print('='*80)
            
            if test_faiss_index(index_path, passages_path):
                success_count += 1
                print(f"✅ Test PASSED for {index_path}")
            else:
                print(f"❌ Test FAILED for {index_path}")
        else:
            print(f"⚠️  Skipping {index_path} - file not found")
    
    print(f"\n🎯 결과: {success_count}/{len(test_cases)} tests passed")
    
    if success_count > 0:
        print("🎉 FAISS 검색이 정상 작동합니다!")
        return True
    else:
        print("💥 모든 FAISS 테스트가 실패했습니다.")
        return False

if __name__ == "__main__":
    main() 