"""
extract_squad_passages_FIXED.py

🔒 데이터 누출 문제 해결된 SQuAD 패세지 추출기
TRAIN 데이터만 사용하여 FAISS 인덱스 구축

⚠️ 중요: Validation 데이터는 평가에만 사용하고 인덱스 구축에 포함하지 않음
"""

import json
import os
from typing import List, Dict, Tuple, Any
from datasets import load_dataset
from tqdm import tqdm


def extract_squad_passages_train_only() -> Tuple[List[str], Dict[str, List[str]]]:
    """
    SQuAD v2 TRAIN 데이터만에서 고유한 passage들을 추출
    
    ✅ 데이터 누출 방지: Train 데이터만 사용
    ❌ Validation 데이터 제외: 평가 전용으로 보존
    
    Returns:
        Tuple[passages_list, passage_to_questions_mapping]
    """
    print("🔒 Loading SQuAD v2 dataset (TRAIN ONLY - No Data Leakage)")
    print("=" * 60)
    
    # SQuAD v2 데이터셋 로드
    dataset = load_dataset("squad_v2")
    
    # 데이터 분할 정보 출력
    print(f"📊 Dataset splits available:")
    print(f"   - Train: {len(dataset['train'])} examples")
    print(f"   - Validation: {len(dataset['validation'])} examples")
    print()
    print("🔐 Using TRAIN split ONLY for index construction")
    print("🔒 Validation split reserved for evaluation ONLY")
    print()
    
    # 고유한 passage 저장을 위한 set
    unique_passages = set()
    passage_to_questions = {}  # passage와 관련된 질문들 매핑
    
    # ✅ TRAIN 데이터만 사용 (데이터 누출 방지)
    split = "train"
    print(f"🔍 Processing {split} split...")
    data = dataset[split]
    
    for item in tqdm(data, desc=f"Extracting from {split}"):
        context = item["context"]
        question = item["question"]
        
        # passage 추가
        unique_passages.add(context)
        
        # passage와 질문 매핑 저장
        if context not in passage_to_questions:
            passage_to_questions[context] = []
        passage_to_questions[context].append(question)
    
    # 리스트로 변환
    passages_list = list(unique_passages)
    
    print(f"\n✅ Extracted {len(passages_list)} unique passages from TRAIN data only")
    print(f"🔒 Validation data ({len(dataset['validation'])} examples) kept separate for evaluation")
    
    # 통계 출력
    print("\n📊 Training Data Statistics:")
    print(f"- Total unique passages: {len(passages_list)}")
    print(f"- Average passage length: {sum(len(p) for p in passages_list) / len(passages_list):.0f} characters")
    print(f"- Min passage length: {min(len(p) for p in passages_list)} characters")
    print(f"- Max passage length: {max(len(p) for p in passages_list)} characters")
    
    # 몇 개 예시 출력
    print("\n📝 Sample training passages:")
    for i, passage in enumerate(passages_list[:3]):
        print(f"\n[Training Passage {i+1}]")
        print(f"Length: {len(passage)} characters")
        print(f"Preview: {passage[:200]}...")
        print(f"Related questions: {len(passage_to_questions[passage])}")
        print(f"Sample question: {passage_to_questions[passage][0]}")
    
    return passages_list, passage_to_questions


def save_passages_with_metadata(passages: List[str], 
                               passage_questions: Dict[str, List[str]], 
                               output_dir: str = "data/processed/squad_fixed"):
    """
    패세지를 메타데이터와 함께 저장
    
    Args:
        passages: 패세지 리스트
        passage_questions: 패세지-질문 매핑
        output_dir: 출력 디렉토리
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 메인 패세지 파일 저장
    passages_path = os.path.join(output_dir, "train_passages_only.json")
    with open(passages_path, "w", encoding="utf-8") as f:
        json.dump(passages, f, ensure_ascii=False, indent=2)
    print(f"\n💾 Saved {len(passages)} train passages to {passages_path}")
    
    # 2. 메타데이터 저장
    metadata = {
        "dataset": "squad_v2",
        "split_used": "train_only",
        "data_leakage_prevention": True,
        "total_passages": len(passages),
        "extraction_date": __import__('datetime').datetime.now().isoformat(),
        "validation_data_excluded": True,
        "note": "This index contains ONLY training data to prevent data leakage. Validation data is kept separate for fair evaluation."
    }
    
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"📋 Saved metadata to {metadata_path}")
    
    # 3. 패세지-질문 매핑 저장 (디버깅용, 샘플만)
    mapping_sample = {
        passage: questions[:3]  # 각 passage당 최대 3개 질문만 저장
        for passage, questions in list(passage_questions.items())[:100]  # 처음 100개만
    }
    
    mapping_path = os.path.join(output_dir, "train_passage_question_mapping.json")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(mapping_sample, f, ensure_ascii=False, indent=2)
    print(f"🔗 Saved passage-question mapping sample to {mapping_path}")


def create_clean_faiss_index(passages: List[str], output_dir: str = "data/faiss_indexes"):
    """
    클린한 FAISS 인덱스 생성 (Train 데이터만 사용)
    
    Args:
        passages: 패세지 리스트 (Train만)
        output_dir: 출력 디렉토리
    """
    print("\n🔧 Creating CLEAN FAISS index (Train data only)...")
    
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
        import numpy as np
        
        # 1. SentenceTransformer 로드
        print("🤖 Loading SentenceTransformer...")
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
        # 2. 임베딩 생성 (배치 처리)
        print("🧮 Generating embeddings...")
        batch_size = 32
        all_embeddings = []
        
        for i in tqdm(range(0, len(passages), batch_size), desc="Encoding passages"):
            batch = passages[i:i+batch_size]
            embeddings = model.encode(batch, convert_to_tensor=False, show_progress_bar=False)
            all_embeddings.extend(embeddings)
        
        # 3. NumPy 배열로 변환
        embeddings_array = np.array(all_embeddings).astype('float32')
        
        # 4. L2 정규화
        faiss.normalize_L2(embeddings_array)
        
        # 5. FAISS 인덱스 생성
        dimension = embeddings_array.shape[1]
        print(f"📏 Embedding dimension: {dimension}")
        
        index = faiss.IndexFlatIP(dimension)  # Inner Product (코사인 유사도)
        index.add(embeddings_array)
        
        print(f"✅ Index created with {index.ntotal} vectors")
        
        # 6. 인덱스 저장
        os.makedirs(output_dir, exist_ok=True)
        index_path = os.path.join(output_dir, "squad_train_only_index.faiss")
        faiss.write_index(index, index_path)
        
        print(f"💾 Clean FAISS index saved to {index_path}")
        print("🔒 This index contains NO validation data - safe for evaluation!")
        
        return index_path
        
    except ImportError as e:
        print(f"⚠️ Missing dependencies for FAISS index creation: {e}")
        print("Install with: pip install sentence-transformers faiss-cpu")
        return None
    except Exception as e:
        print(f"❌ Error creating FAISS index: {e}")
        return None


def load_validation_questions_for_evaluation() -> List[Dict]:
    """
    평가용 validation 질문들 로드
    
    ⚠️ 주의: 이 데이터는 평가에만 사용하고 인덱스 구축에 사용하지 않음
    
    Returns:
        validation 질문 리스트
    """
    print("\n📋 Loading validation questions for evaluation...")
    print("🔒 These questions are NEVER used for index construction")
    
    dataset = load_dataset("squad_v2")
    validation_data = dataset["validation"]
    
    questions = []
    for item in tqdm(validation_data, desc="Processing validation questions"):
        if item['answers']['text']:  # 답변이 있는 질문만
            questions.append({
                'id': item['id'],
                'question': item['question'],
                'context': item['context'],  # 원본 context (참조용)
                'answers': item['answers']['text'],
                'is_impossible': item.get('is_impossible', False)
            })
    
    print(f"✅ Loaded {len(questions)} validation questions")
    print("🔒 Original contexts are included for reference but NOT in search index")
    
    return questions


def verify_data_separation(train_passages: List[str], validation_questions: List[Dict]) -> Dict[str, Any]:
    """
    데이터 분리가 올바르게 되었는지 검증
    
    Args:
        train_passages: 훈련 패세지들
        validation_questions: 검증 질문들
        
    Returns:
        검증 결과
    """
    print("\n🔍 Verifying data separation...")
    
    # 1. Train context set 생성
    train_contexts = set(train_passages)
    
    # 2. Validation context 확인
    validation_contexts = set()
    overlapping_contexts = []
    
    for q in validation_questions:
        val_context = q['context']
        validation_contexts.add(val_context)
        
        if val_context in train_contexts:
            overlapping_contexts.append({
                'question_id': q['id'],
                'question': q['question'][:100] + "...",
                'context_preview': val_context[:100] + "..."
            })
    
    # 3. 결과 분석
    overlap_count = len(overlapping_contexts)
    total_val_contexts = len(validation_contexts)
    
    verification_result = {
        'train_passages_count': len(train_contexts),
        'validation_contexts_count': total_val_contexts,
        'overlapping_contexts': overlap_count,
        'overlap_percentage': (overlap_count / total_val_contexts * 100) if total_val_contexts > 0 else 0,
        'data_leakage_detected': overlap_count > 0,
        'overlapping_examples': overlapping_contexts[:5]  # 처음 5개만
    }
    
    # 4. 결과 출력
    print(f"📊 Data Separation Verification:")
    print(f"   Train passages: {verification_result['train_passages_count']:,}")
    print(f"   Validation contexts: {verification_result['validation_contexts_count']:,}")
    print(f"   Overlapping contexts: {verification_result['overlapping_contexts']:,}")
    print(f"   Overlap percentage: {verification_result['overlap_percentage']:.2f}%")
    
    if verification_result['data_leakage_detected']:
        print("⚠️ WARNING: Data leakage detected!")
        print("❌ Some validation contexts are present in training data")
        print("🔧 This indicates SQuAD train/validation splits share contexts")
    else:
        print("✅ No data leakage detected - perfect separation!")
    
    return verification_result


def main():
    """메인 실행 함수"""
    print("🔒 FIXED SQuAD Passage Extraction - Data Leakage Prevention")
    print("=" * 80)
    print("🎯 Goal: Create clean training index without validation data leakage")
    print("=" * 80)
    
    # 1. Train 데이터만에서 패세지 추출
    train_passages, passage_questions = extract_squad_passages_train_only()
    
    # 2. 패세지와 메타데이터 저장
    save_passages_with_metadata(train_passages, passage_questions)
    
    # 3. 클린한 FAISS 인덱스 생성
    index_path = create_clean_faiss_index(train_passages)
    
    # 4. Validation 질문 로드 (평가용)
    validation_questions = load_validation_questions_for_evaluation()
    
    # 5. 데이터 분리 검증
    verification = verify_data_separation(train_passages, validation_questions)
    
    # 6. 결과 요약
    print(f"\n{'='*80}")
    print("🎉 FIXED EXTRACTION COMPLETED")
    print(f"{'='*80}")
    print(f"✅ Train passages extracted: {len(train_passages):,}")
    print(f"✅ Validation questions loaded: {len(validation_questions):,}")
    print(f"✅ FAISS index created: {index_path}")
    print(f"✅ Data leakage prevention: {'SUCCESS' if not verification['data_leakage_detected'] else 'NEEDS ATTENTION'}")
    
    print(f"\n📁 Output files:")
    print(f"   - Train passages: data/processed/squad_fixed/train_passages_only.json")
    print(f"   - Clean FAISS index: {index_path}")
    print(f"   - Metadata: data/processed/squad_fixed/metadata.json")
    
    if verification['data_leakage_detected']:
        print(f"\n⚠️ WARNING: {verification['overlapping_contexts']} overlapping contexts detected")
        print(f"   This is expected in SQuAD due to shared contexts between splits")
        print(f"   Consider using cross-validation or external corpus for evaluation")
    
    print(f"\n🔒 Next steps:")
    print(f"   1. Use train_passages_only.json for index construction")
    print(f"   2. Use validation questions for evaluation ONLY")  
    print(f"   3. Run fair evaluation without data leakage")


if __name__ == "__main__":
    main() 