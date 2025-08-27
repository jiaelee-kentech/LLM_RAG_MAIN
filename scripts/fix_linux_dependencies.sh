#!/bin/bash
# 리눅스 서버에서 의존성 문제 해결 스크립트

echo "🔧 Fixing dependency issues on Linux server..."
echo "==========================================="

# 1. 기존 문제가 되는 패키지 제거
echo "📦 Step 1: Removing conflicting packages..."
pip uninstall -y protobuf google-api-core google-auth googleapis-common-protos
pip uninstall -y google-generativeai google-ai-generativelanguage

# 2. protobuf 다운그레이드
echo ""
echo "📦 Step 2: Installing compatible protobuf version..."
pip install protobuf==3.20.3

# 3. Google 패키지 재설치 (순서 중요!)
echo ""
echo "📦 Step 3: Reinstalling Google packages in correct order..."
pip install google-auth==2.16.0
pip install googleapis-common-protos==1.58.0
pip install google-api-core==2.11.0
pip install google-generativeai==0.3.2

# 4. 다른 필수 패키지 확인
echo ""
echo "📦 Step 4: Verifying other dependencies..."
pip install --upgrade openai anthropic
pip install --upgrade sentence-transformers
pip install --upgrade faiss-cpu

# 5. 환경 변수 설정 (필요시)
echo ""
echo "🔧 Step 5: Setting environment variables..."
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# 6. 버전 확인
echo ""
echo "✅ Installed versions:"
python -c "import google.protobuf; print(f'Protobuf: {google.protobuf.__version__}')"
python -c "import google.generativeai; print(f'Google GenAI: Ready')"

echo ""
echo "✅ Fix complete! Try running your script again."
echo ""
echo "If issues persist, try:"
echo "  export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python"
echo "  python multi_dataset_experiment.py"