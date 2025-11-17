# 🌊 Tsunami Prediction with Deep Learning

지진 데이터를 기반으로 쓰나미 발생 여부를 예측하는 딥러닝 모델 프로젝트입니다.

## 📋 프로젝트 소개

이 프로젝트는 개인 학습 목적으로 제작된 쓰나미 예측 시스템입니다. 지진의 규모, 깊이, 위치 등의 특성을 분석하여 쓰나미 발생 가능성을 예측합니다.

### 주요 특징

- ✅ **높은 재현율(Recall)**: 실제 쓰나미의 100% 탐지
- ✅ **우수한 AUC**: 0.964의 높은 분류 성능
- ✅ **간단한 구조**: 3-layer MLP로 빠른 학습 및 추론
- ✅ **클래스 불균형 처리**: 가중치 기반 학습으로 소수 클래스 보호

## 🎯 성능 지표

| 지표 | 값 |
|------|-----|
| **Accuracy** | 88.5% |
| **Precision** | 78.6% |
| **Recall** | 100% 🎯 |
| **AUC-ROC** | 0.964 |
| **False Negative** | 0 |

### Confusion Matrix

```
               예측: No    예측: Yes
실제 No          73         18
실제 Yes          0         66
```

**핵심 성과**: False Negative = 0 (실제 쓰나미를 단 한 건도 놓치지 않음!)

## 🗂️ 데이터셋

- **출처**: [Kaggle - Earthquake Dataset](https://www.kaggle.com/)
- **샘플 수**: 782개
- **클래스 분포**: 
  - No Tsunami (0): 478개 (61.1%)
  - Tsunami (1): 304개 (38.9%)
- **특성(Features)**:
  - `magnitude`: 지진 규모
  - `depth`: 진원 깊이 (km)
  - `latitude`: 위도
  - `longitude`: 경도
  - `Year`: 발생 연도
  - `Month`: 발생 월

## 🏗️ 모델 아키텍처

```
Input Layer (6 features)
    ↓
Dense Layer (64 units) + ReLU + Dropout(0.3)
    ↓
Dense Layer (32 units) + ReLU
    ↓
Output Layer (2 classes - Binary Classification)
```

**특징**:
- Dropout을 통한 과적합 방지
- Class weights로 불균형 데이터 처리
- Adam optimizer (lr=0.001)
- CrossEntropyLoss with balanced weights

## 🚀 시작하기

### 필요 환경

```bash
Python 3.11+
PyTorch 2.0+
pandas
numpy
scikit-learn
matplotlib
seaborn
```

### 설치

```bash
# 1. 저장소 클론
git clone https://github.com/yourusername/tsunami-prediction.git
cd tsunami-prediction

# 2. 가상환경 생성 (선택사항)
conda create -n tsunami python=3.11 -y
conda activate tsunami

# 3. 필요한 패키지 설치
pip install torch pandas numpy scikit-learn matplotlib seaborn jupyter

# 또는 requirements.txt 사용
pip install -r requirements.txt
```

### 실행

```bash
# Jupyter Notebook 실행
jupyter notebook main.ipynb
```

또는 VSCode에서 `.ipynb` 파일을 직접 실행하세요.

## 📊 사용 방법

### 1. 데이터 로드 및 전처리

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 데이터 로드
quake = pd.read_csv('earthquake_data_tsunami.csv')

# 불필요한 열 제거
quake = quake.drop(['cdi','mmi','sig','nst','dmin','gap'], axis=1)

# Train/Test 분리
X = quake[['magnitude', 'depth', 'latitude', 'longitude', 'Year', 'Month']].values
y = quake['tsunami'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 정규화
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

### 2. 모델 학습

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 모델 정의
model = TsunamiPredictor()
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 학습
for epoch in range(50):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
```

### 3. 평가 및 예측

```python
from sklearn.metrics import classification_report, roc_auc_score

# 예측
model.eval()
with torch.no_grad():
    outputs = model(X_test_tensor)
    _, predictions = torch.max(outputs, 1)

# 평가
print(classification_report(y_test, predictions.numpy()))
```

## 📈 결과 시각화

### Training Loss & Accuracy
![Training Curves](images/training_curves.png)

### ROC Curve (AUC = 0.964)
![ROC Curve](images/roc_curve.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

## 🔧 하이퍼파라미터 튜닝

다음 파라미터들을 조정하여 성능을 개선할 수 있습니다:

```python
# 모델 구조
hidden_size = 64  # [32, 64, 128]
dropout = 0.3     # [0.2, 0.3, 0.5]

# 학습 설정
learning_rate = 0.001  # [0.0001, 0.001, 0.01]
batch_size = 32        # [16, 32, 64]
epochs = 50            # [30, 50, 100]
```

## 🎓 향후 개선 방향

- [ ] 더 많은 데이터 수집 (782 → 5,000+ 샘플)
- [ ] Feature Engineering
  - 해저 지진 여부 (`depth < 70km`)
  - 환태평양 화산대(Ring of Fire) 위치
  - 해안선까지의 거리
- [ ] 앙상블 모델 (XGBoost, Random Forest)
- [ ] Threshold 최적화 (Recall vs Precision 트레이드오프)
- [ ] SHAP을 통한 모델 해석가능성 향상
- [ ] 실시간 예측 API 구축 (FastAPI)

## 🤝 기여하기

이 프로젝트는 개인 학습용 프로젝트이지만, 누구나 자유롭게 수정하고 개선할 수 있습니다!

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### 기여 아이디어

- 새로운 Feature 추가
- 다른 모델 아키텍처 시도
- 더 나은 데이터 전처리 방법
- 문서화 개선
- 버그 수정

## 📝 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.

## 📧 연락처

프로젝트에 대한 질문이나 제안이 있으시면 이슈를 등록해주세요!

- **GitHub Issues**: [Issues Page](https://github.com/yourusername/tsunami-prediction/issues)

## 🙏 감사의 말

- [Kaggle](https://www.kaggle.com/) - 데이터셋 제공
- [PyTorch](https://pytorch.org/) - 딥러닝 프레임워크
- [Scikit-learn](https://scikit-learn.org/) - 전처리 및 평가 도구

## 📚 참고 자료

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Imbalanced Classification](https://machinelearningmastery.com/what-is-imbalanced-classification/)
- [ROC Curve Explained](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc)

---

⭐ 이 프로젝트가 도움이 되었다면 Star를 눌러주세요!
### 이 README 파일은 ai의 도움으로 작성되었습니다.
**Made with ❤️ for learning and sharing knowledge**