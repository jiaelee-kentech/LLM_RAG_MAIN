"""
build_squad_index.py

SQuAD v2 passages에 대한 FAISS 인덱스 생성
"""

import os
import sys
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm
import gc

# Add parent directory to path
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)


def build_faiss_index(passages_file: str, output_path: str):
    """FAISS 인덱스 빌드 (메모리 효율적인 방식)"""
    print("🔧 Building FAISS index for SQuAD v2 passages...")

    # 1. Passages 로드
    print(f"📚 Loading passages from {passages_file}...")
    with open(passages_file, "r", encoding="utf-8") as f:
        passages = json.load(f)
    print(f"✅ Loaded {len(passages)} passages")

    # 2. Sentence-BERT 모델 로드
    print("🤖 Loading Sentence-BERT model...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print("✅ Model loaded")

    # 3. 첫 번째 배치로 차원 확인
    sample_embedding = model.encode(passages[0], convert_to_tensor=False)
    dimension = len(sample_embedding)
    print(f"📏 Embedding dimension: {dimension}")

    # 4. FAISS 인덱스 생성 (메모리 효율적인 방식)
    print("🏗️ Creating FAISS index...")
    
    # IndexFlatIP 대신 IndexIVFFlat 사용 (더 메모리 효율적)
    # 먼저 양자화기 생성
    quantizer = faiss.IndexFlatIP(dimension)
    
    # nlist는 클러스터 수 (보통 sqrt(N)을 사용)
    nlist = int(np.sqrt(len(passages)))
    nlist = min(nlist, 4096)  # 최대 4096개로 제한
    
    # IVF 인덱스 생성
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
    
    # 5. 훈련 데이터 준비 (샘플링)
    print(f"🎯 Training index with {min(len(passages), 10000)} samples...")
    train_size = min(len(passages), 10000)
    train_indices = np.random.choice(len(passages), train_size, replace=False)
    train_passages = [passages[i] for i in train_indices]
    
    # 훈련 데이터 임베딩
    train_embeddings = []
    batch_size = 32
    
    for i in tqdm(range(0, len(train_passages), batch_size), desc="Encoding training data"):
        batch = train_passages[i : i + batch_size]
        batch_embeddings = model.encode(
            batch, convert_to_tensor=False, show_progress_bar=False
        )
        train_embeddings.extend(batch_embeddings)
    
    train_embeddings = np.array(train_embeddings).astype("float32")
    faiss.normalize_L2(train_embeddings)
    
    # 인덱스 훈련
    index.train(train_embeddings)
    print("✅ Index trained")
    
    # 메모리 정리
    del train_embeddings
    del train_passages
    gc.collect()

    # 6. 모든 벡터를 배치로 추가
    print("🔄 Adding all vectors to index...")
    batch_size = 1000  # 더 큰 배치 크기 사용
    
    for i in tqdm(range(0, len(passages), batch_size), desc="Adding vectors"):
        batch_passages = passages[i : i + batch_size]
        
        # 임베딩 생성
        batch_embeddings = model.encode(
            batch_passages, 
            convert_to_tensor=False, 
            show_progress_bar=False,
            batch_size=32  # 내부 배치 크기
        )
        
        # 정규화
        batch_embeddings = np.array(batch_embeddings).astype("float32")
        faiss.normalize_L2(batch_embeddings)
        
        # 인덱스에 추가
        index.add(batch_embeddings)
        
        # 메모리 정리
        del batch_embeddings
        gc.collect()
    
    print(f"✅ Added {index.ntotal} vectors to index")

    # 7. 인덱스 저장
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    faiss.write_index(index, output_path)
    print(f"💾 Saved index to {output_path}")

    # 8. 검증
    print("\n🔍 Verifying index...")
    test_query = "What is the capital of France?"
    test_embedding = model.encode([test_query]).astype("float32")
    faiss.normalize_L2(test_embedding)
    
    # 검색 시 nprobe 설정 (검색 정확도 향상)
    index.nprobe = 10
    D, I = index.search(test_embedding, 5)
    
    print(f"✅ Test search successful. Top 5 results:")
    for i, (idx, score) in enumerate(zip(I[0], D[0])):
        if idx != -1:  # 유효한 결과인 경우
            print(f"  {i+1}. Score: {score:.3f}, Passage: {passages[idx][:100]}...")

    return index


def main():
    """메인 함수"""
    print("=" * 80)
    print("Building FAISS Index for SQuAD v2")
    print("=" * 80)

    # 경로 설정
    passages_file = "data/processed/squad/passages.json"
    output_path = "data/faiss_indexes/squad_index.faiss"

    # 기존 인덱스 백업
    if os.path.exists(output_path):
        backup_path = output_path.replace(".faiss", "_backup.faiss")
        if os.path.exists(backup_path):
            os.remove(backup_path)
        os.rename(output_path, backup_path)
        print(f"📦 Backed up old index to {backup_path}")

    try:
        # 인덱스 빌드
        index = build_faiss_index(passages_file, output_path)
        
        print("\n✅ Index building completed!")
        print(f"📊 Index contains {index.ntotal} vectors")
        print(f"📏 Vector dimension: {index.d}")
        print(f"💾 Index saved to: {output_path}")
        
        # src/data/faiss.index에도 복사
        alt_path = "src/data/faiss.index"
        if os.path.exists(output_path):
            import shutil
            os.makedirs(os.path.dirname(alt_path), exist_ok=True)
            shutil.copy(output_path, alt_path)
            print(f"📋 Also copied to: {alt_path}")
        
        # 평가 스크립트 다시 실행 안내
        print("\n💡 Now you can run the real RAG evaluation!")
        
    except Exception as e:
        print(f"\n❌ Error building index: {e}")
        print("Trying alternative approach...")
        
        # 대안: 작은 인덱스로 시작
        print("\n🔄 Building smaller index for testing...")
        with open(passages_file, "r", encoding="utf-8") as f:
            passages = json.load(f)
        
        # 처음 5000개만 사용
        small_passages = passages[:5000]
        small_passages_file = "data/processed/squad/passages_small.json"
        
        with open(small_passages_file, "w", encoding="utf-8") as f:
            json.dump(small_passages, f)
        
        print(f"Created smaller dataset with {len(small_passages)} passages")
        print("Please try building index with smaller dataset first")


if __name__ == "__main__":
    main()
