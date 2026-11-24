# CloudGPUFit

**AI 추론 워크로드의 GPU 메모리·실행시간·처리량을 예측하고, AWS GPU 인스턴스의 비용과 SLO 충족 여부를 비교하는 시뮬레이터입니다.**

Hugging Face 모델과 추론 조건을 입력하면 GPU별 VRAM 요구량과 OOM 가능성을 먼저 판단하고, 리전·예산에 맞는 인스턴스의 성능을 예측해 추천합니다. 사용자가 예측을 실행할 때 대상 GPU 인스턴스를 직접 빌릴 필요는 없습니다. 예측에는 사전에 수집한 GPU별 하드웨어·연산·메모리 프로필을 사용합니다.

VRAM의 할당기 시뮬레이션에는 [xMem](https://github.com/Stone-ResearchLife/xMem)을 사용합니다. 사용 범위와 MIT 라이선스 고지는 [xMem 출처 및 라이선스](#xmem-출처-및-라이선스)에 정리했습니다.

## 주요 기능

- **GPU별 VRAM·OOM 예측:** CPU 메모리 요청 기록, xMem 할당기 재생, GPU 라이브러리 작업 공간과 outside 보완.
- **추론 실행시간 예측:** 그래프의 연산별 Roofline·LightGBM 예측에 Host 비용과 CPU·GPU 실행 겹침을 반영.
- **처리량 산출:** 요청 전체 실행시간과 배치 크기로 req/s를 계산하고 배치 곡선을 구성.
- **인스턴스 추천:** 온라인 서빙·오프라인 일괄 처리 목적에 따라 지연·처리량 SLO를 평가.
- **비용·속도 순위:** AWS 리전별 온디맨드 가격과 사용자 가중치를 반영.
- **로컬 웹 UI:** Next.js 입력 마법사와 FastAPI 작업 큐, Docker 기반 VRAM 실행 환경 자동 준비.

## 지원 범위

현재 웹 UI의 예측 정밀도는 **FP16**입니다.

| 워크로드 | 입력 예시 | 예측 범위 |
|---|---|---|
| 디코더 LLM (`decoder_llm`) | 최대 배치, 입력 길이, 생성 토큰 수 | Prefill + Decode를 포함한 Generate 전체 |
| 텍스트 인코더-디코더 (`text_encdec`) | 최대 배치, 인코더 입력 길이, 생성 토큰 수 | 인코더 처리와 출력 생성을 포함한 Generate 전체 |
| 이미지 분류 (`vision_cls`) | 최대 배치, 이미지 해상도 | 단일 Forward |

입력 배치는 인스턴스별 **운영 배치의 상한**입니다. 추천기는 해당 값 이하의 배치 곡선에서 실제 운영 배치를 선택합니다. 텍스트 인코더-디코더의 `decoder_seq_len`은 호환용 입력이며, 현재 Generate 실행시간 경로는 시작 토큰 1개에서 `max_new_tokens`만큼 생성하는 범위를 사용합니다.

오디오, 학습 워크로드, 다중 GPU·다중 인스턴스 조합은 현재 공개 API의 추천 대상이 아닙니다. 같은 유형으로 분류되는 모델이라도 모델 구조·연산 지원 여부에 따라 예측이 실패하거나 검증 범위 밖으로 표시될 수 있습니다.

### AWS GPU 계열

| 계열 | GPU | 자체 실행시간 프로필의 기준 인스턴스 |
|---|---|---|
| g4dn | NVIDIA T4 | `g4dn.xlarge` |
| g5 | NVIDIA A10G | `g5.xlarge` |
| g6 | NVIDIA L4 | `g6.xlarge` |
| g6e | NVIDIA L40S | `g6e.xlarge` |
| g7 | NVIDIA RTX PRO 4500 Blackwell Server Edition | `g7.2xlarge` |
| g7e | NVIDIA RTX PRO 6000 Blackwell Server Edition | `g7e.2xlarge` |

지원 범위는 위 **6개 GPU 계열**입니다. 현재 코드에는 단일 GPU 인스턴스 24종이 등록되어 있으며, 자체 프로필이 없는 같은 계열의 크기는 기준 인스턴스의 성능 예측을 차용합니다. 이때 vCPU 수에 따른 성능 배율은 적용하지 않습니다. 해당 크기에서 독립적으로 실측·검증했다는 의미는 아닙니다.

실제 후보는 GPU 메모리 적합성, 리전별 가격 카탈로그, 예산, 프로필 지원 여부에 따라 달라집니다. `gr6`는 프로필 파일이 남아 있지만 추천 후보에서는 제외됩니다.

## 시스템 구성

| 구성 요소 | 역할 |
|---|---|
| `web/` | 모델 검색, 유형 판별, 조건·SLO 입력, 결과 및 가중치 순위 표시 |
| `orchestrator/` | 작업 큐, VRAM 호출, 가격 조회, 후보 필터, 실행시간·배치 곡선·추천 계산 |
| `vram_final/` | 현재 앱이 사용하는 CPU 요청 기록·xMem 재생 기반 VRAM 예측기 |
| `orchestrator/eager_runtime/` | GPU별 실행시간 예측기와 학습·보정 프로필 |
| `xmem-cpu` 컨테이너 | 모델 가중치를 CPU에 적재해 VRAM 예측 요청을 실행하는 환경 |

요청은 웹 UI → FastAPI 작업 큐 → VRAM 예측 → 후보 필터 → 배치별 실행시간·처리량 → SLO 판정 → 추천 순위 순서로 처리됩니다. 브라우저는 Next.js API를 통해 오케스트레이터에 접근합니다.

VRAM 작업은 한 번에 하나씩 실행합니다. 현재 작업 제출 경로는 이전 작업 결과의 캐시 적중 재사용을 비활성화해 두었으므로, 동일 조건을 다시 제출해도 VRAM 예측을 다시 수행합니다. AWS 가격 캐시와 실행시간 예측기의 그래프·단계 캐시는 별도로 사용합니다.

## 실행 방법

### 준비 사항

- Git
- Python 실행 환경 및 가상환경 기능 — 아래 예시는 Python 3.11 기준
- Node.js **20.9.0 이상**과 npm — `web/package-lock.json`의 Next.js 엔진 조건 기준
- Docker — Windows에서는 Docker Desktop의 Linux 컨테이너 환경 사용
- 모델 가중치·CPU 실행·Docker 이미지에 필요한 RAM과 디스크 공간

예측용 GPU와 AWS 액세스 키는 필요하지 않습니다. 최초 실행에는 Docker 이미지, Python 패키지, 모델 가중치와 AWS 가격 데이터를 내려받을 수 있는 네트워크 연결이 필요합니다.

```bash
git clone https://github.com/INUcloudwave/CloudGPUFit.git
cd CloudGPUFit
```

이미 저장소를 내려받았다면 저장소 루트에서 다음 단계를 진행합니다. Docker가 실행되는지 먼저 확인합니다.

```bash
docker info
```

### 1. 오케스트레이터 설치·실행

**Windows PowerShell — 첫 번째 터미널**

```powershell
cd orchestrator
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-runtime.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

**Linux — 첫 번째 터미널**

```bash
cd orchestrator
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt -r requirements-runtime.txt
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

실행 후 API 문서는 `http://localhost:8000/docs`에서 확인할 수 있습니다. Python·torch 등 일부 의존성은 전체 버전이 고정되어 있지 않으므로, 설치 환경이 실험 환경을 그대로 재현한다는 의미는 아닙니다.

### 2. 웹 실행

**저장소 루트에서 두 번째 터미널을 열어 실행합니다.**

```bash
cd web
npm ci
npm run dev
```

브라우저에서 `http://localhost:3000`에 접속합니다. 기본 오케스트레이터 주소는 `http://localhost:8000`입니다. 주소를 바꾸거나 웹 서버용 Hugging Face 토큰을 지정하려면 `web/.env.example`을 `web/.env.local`로 복사해 설정합니다.

웹에서 환경 준비를 요청하면 `orchestrator/setup_manager.py`가 `xmem-cpu` 컨테이너, 고정 커밋의 xMem, VRAM 예측 코드와 필요한 패키지를 준비합니다. 호스트의 Hugging Face 모델 캐시를 컨테이너에 연결해 가중치를 재사용합니다. 최초 준비에는 시간이 걸릴 수 있습니다.

### Ubuntu 서버에서 실행

저장소 루트에서 설치·웹 빌드·tmux 실행을 묶은 스크립트를 사용할 수 있습니다. 시스템 패키지 설치와 Docker 그룹 설정을 수행하므로 해당 서버에서 관리 권한이 필요합니다.

```bash
bash scripts/aws_demo_setup.sh
```

이후 시작·종료는 다음과 같습니다.

```bash
bash scripts/aws_demo_setup.sh start
bash scripts/aws_demo_setup.sh stop
```

서버 밖에서 접속하려면 노트북에서 SSH 터널을 연결합니다.

```bash
ssh -i <키파일.pem> -N -L 3000:127.0.0.1:3000 <사용자>@<서버주소>
```

터널을 유지한 상태에서 노트북 브라우저의 `http://localhost:3000`을 엽니다.

## 사용 흐름

1. Hugging Face 모델을 검색하고 선택합니다.
2. 직접 입력 또는 시나리오를 통해 최대 배치·입출력 길이·해상도, AWS 리전·예산을 정합니다.
3. 예측이 시작되면 온라인 서빙 또는 오프라인 일괄 처리 목적과 SLO를 입력합니다.
4. GPU별 VRAM·OOM과 인스턴스별 예측 결과를 확인합니다.
5. 비용·속도·균형 버튼 또는 가중치 슬라이더로 통과 후보의 순위를 비교합니다.

게이트 모델의 검색·설정 조회 권한과 실제 가중치 다운로드 권한은 모두 필요합니다. VRAM 컨테이너에서 가중치를 받는 데 사용할 `HF_TOKEN`은 **오케스트레이터 프로세스의 환경변수**에도 설정해야 합니다. 웹 화면에서 입력한 토큰만으로 컨테이너의 가중치 다운로드가 인증되는 구조는 아닙니다.

## 예측 및 추천 방식

### VRAM

1. 모델 체크포인트와 구조로 GPU 적재 단계의 할당 요청을 합성합니다.
2. CPU에서 입력 복사와 추론 1회를 실행하며 메모리 할당·해제를 기록합니다.
3. GPU 전용 cuBLAS·cuDNN 작업 공간 등을 보완하고 CPU 전용 합성곱 버퍼를 제거합니다.
4. 실행 요청을 워밍업 3회 + 측정 1회로 재생해 xMem 할당기의 reserved와 GPU별 OOM을 구합니다.
5. GPU별 outside 상수를 더해 프로세스의 VRAM 요구량을 계산합니다.

`VRAM = predicted reserved + outside(GPU)`

LLM·텍스트 인코더-디코더는 CPU가 FP16 명령을 지원하면 실제 FP16으로 실행하고, 그렇지 않으면 FP32 실행에서 FP16 요청 크기로 환산합니다. 이미지 분류는 현재 FP32 환산과 층 구분 경로를 사용합니다. 최종 앱의 진입점은 `vram_final/predict.py`이며 루트의 `predict_vram.py`는 이전 구현입니다.

세부 규칙·데이터 출처는 [VRAM 예측기 설명](vram_final/README_KO.md)을 참고하세요.

### 실행시간과 처리량

- Forward는 FX 그래프를 사용하며, 필요한 모델에는 `torch.export` 대체 경로를 적용합니다.
- Generate는 `torch.export`·FakeTensor로 Prefill과 cache 길이별 Decode 그래프를 구성합니다.
- 연산군별 Roofline 기준시간을 GPU별 LightGBM으로 보정하고 Host 비용과 CPU·GPU 겹침을 반영합니다.
- Generate의 Decode는 요청 범위의 첫·끝 cache 길이와 중간 2의 거듭제곱 기준점에서 예측해 보간합니다. 인코더-디코더에는 작은 cache 기준점도 사용합니다.
- 디코더 LLM의 Eager Decode에는 GPU 6종의 Ridge 보정을 적용합니다.
- 요청 전체 시간은 입력 H2D, 모델 실행, 출력 D2H와 마지막 동기화 호출 비용을 포함합니다.

`Throughput(req/s) = batch / (Request E2E median_ms / 1000)`

요청 1건은 이미지 1장 또는 시퀀스 1개입니다. 처리량은 예측한 실행시간에서 유도하며, 별도의 독립 처리량 ML 모델을 호출하지 않습니다. 웹의 기본 실행 모드는 Eager이며, 실행시간 API에는 Compiled 경로도 구현되어 있습니다.

Generate 그래프 추출·연산 처리가 실패해 Prefill만 예측된 결과는 불완전한 예측으로 표시하고 추천에 사용하지 않습니다.

### 현재 코드의 SLO·운영 배치 정책

배치 곡선은 `1, 8, 16, 32, 64, 128` 중 입력 상한 이하의 값과 입력 배치 자체로 구성합니다. 지연 SLO에는 예측 P90을 사용합니다. 생성형 모델의 토큰당 지연 입력은 생성 토큰 수를 곱해 요청 전체의 지연 예산으로 환산합니다.

| 구분 | 온라인 서빙 | 오프라인 일괄 처리 |
|---|---|---|
| 처리량 조건 | 요구 req/s를 감당해야 함 | 별도 처리량 SLO 없음 |
| 운영 배치 | 입력 배치부터 작은 배치 순서로 확인해 지연 SLO와 `처리량 ≥ 요구량`을 처음 함께 만족하는 배치 | 지연 SLO를 지키는 배치 중 처리량이 가장 큰 배치 |
| 처리 능력의 여유 제한 | 별도 비율 제한 없이 예측 처리량 전체로 판정 | 적용하지 않음 |
| 비용 기준 | 시간당 가격 | 요청 100만 건당 비용 |
| 속도 기준 | 운영 배치의 P90 처리 시간 | 요청 1건당 처리 시간 `1 / 처리량` |

온라인 서빙에서는 입력 배치가 두 SLO를 모두 만족하면 그대로 유지하고, 만족하지 못할 때만 배치를 낮춰 확인합니다. 배치가 작아질수록 처리량도 반드시 작아진다고 가정하지 않습니다. 목표 부하율 슬라이더는 제공하지 않으며, 결과에는 **요청량 비중 = 요구 req/s ÷ 지연 SLO 안에서의 최대 처리량**을 표시합니다. 이 값은 GPU 사용률이 아닙니다. 비용·속도 가중치 슬라이더는 그대로 사용합니다.

### 점수와 비용

SLO를 통과한 후보의 비용과 시간을 각각 최선값에 대한 배수로 바꾸고 가중합합니다.

`Score = w × (Cost / bestCost) + (1 − w) × (Time / bestTime)`

낮은 점수가 우선입니다. 비용 중시·속도 중시·균형은 각각 `w = 1, 0, 0.5`이고 슬라이더는 5% 단위입니다. 점수 계산은 `web/lib/weighting.ts`, SLO·운영 배치 계산은 `orchestrator/recommendation.py`에 있습니다.

가격은 공개 AWS Price List Bulk API에서 Linux·Shared 온디맨드 요금을 조회하고 기본 24시간 캐시합니다. 최초 리전 조회는 큰 가격 파일을 내려받아 시간이 걸릴 수 있습니다. 월 환산은 720시간 기준이며 스토리지·네트워크 등 부대 비용은 포함하지 않습니다.

## 환경변수

| 변수 | 설정 위치 | 용도 |
|---|---|---|
| `ORCHESTRATOR_URL` | 웹 서버 | FastAPI 주소. 기본 `http://localhost:8000` |
| `HF_TOKEN` | 웹 서버·오케스트레이터 각각 | Hugging Face 검색·설정 조회 및 가중치 다운로드 인증 |
| `CGF_VRAM_CPU_MODE` | 오케스트레이터 | `auto`, `fp16_real`, `fp32_shadow`. 이미지 분류는 현재 환산 경로 유지 |
| `CGF_THREADS` | 오케스트레이터 | VRAM CPU 실행의 PyTorch 스레드 수 |
| `CGF_VRAM_TIMEOUT_SECONDS` | 오케스트레이터 | VRAM 실행 제한 시간. 기본 1800초 |
| `CLOUDGPUFIT_DIR` | 오케스트레이터 | 저장소 루트. 기본 자동 탐지 |
| `XMEM_WORK_DIR` | 오케스트레이터 | xMem 작업 디렉터리. 기본 `~/xmem-work` |
| `HF_CACHE_DIR` | 오케스트레이터 | 컨테이너에 연결할 호스트 모델 캐시 |
| `AWS_PRICE_CACHE_DIR` | 오케스트레이터 | 리전별 가격 캐시 디렉터리 |
| `AWS_PRICE_CACHE_TTL_SECONDS` | 오케스트레이터 | 가격 캐시 유효 시간. 기본 86400초 |

토큰은 실제 값이 들어 있는 파일과 함께 저장소에 커밋하지 마세요.

## 결과 해석과 한계

- 실행시간은 CPU에 입력 텐서가 준비된 이후부터 결과를 CPU로 가져와 완료를 확인할 때까지입니다. 모델 다운로드·가중치 로딩, 토큰화·역토큰화, 네트워크 지연, 첫 컴파일 비용은 포함하지 않습니다.
- 처리량은 같은 배치를 연속 처리하는 상한 추정입니다. 요청 대기열, 배치를 모으는 시간, 동시 스트림·서빙 스케줄러, 지속 부하의 온도·전력 영향을 직접 시뮬레이션하지 않습니다.
- Generate P90은 연산별 P90 모델에서 구성한 **보정되지 않은 진단값**입니다. 실제 90% 커버리지와 P90 SLO 판정 적중률은 검증되지 않았습니다.
- 같은 GPU 계열의 다른 인스턴스 크기에서 프로필을 차용한 예측은 해당 크기의 독립 실측값이 아닙니다.
- VRAM은 CPU 실행 방식, attention·라이브러리 구현, GPU 프로필과 cuDNN 측정 표의 적용 범위에 영향을 받습니다. 표에 없는 합성곱 형태는 작업 공간을 0으로 두고 경고하므로 과소예측할 수 있습니다.
- 재시도 구간의 VRAM 숫자는 용량별 할당기 재생값입니다. 실제 GPU에서 같은 피크가 나온다는 보장은 없으므로 용량 근접 여부와 함께 해석해야 합니다.
- 큰 모델·배치·입출력은 CPU에서 오래 걸리거나 호스트 RAM 부족으로 실패할 수 있습니다. CPU의 예측 실패는 대상 GPU의 OOM 판정과 다릅니다.
- 최종 검증의 대표 조건은 FP16, 배치 `1·8·16·32·128`, 텍스트 입력·출력 `128·256·512`, CNN 해상도 `128·224·256·512`, ViT 해상도 `224`입니다. 다른 모델 구조·범위의 예측 정확도는 별도로 확인해야 합니다.

## 주요 파일

| 경로 | 내용 |
|---|---|
| `web/components/Wizard.tsx` | 입력 마법사와 작업 제출 |
| `web/components/JobFlow.tsx` | 진행 상태와 GPU별 VRAM 결과 |
| `web/components/RecommendationView.tsx` | 추천 결과와 가중치 UI |
| `web/lib/weighting.ts` | 비용·속도 배수 정규화와 점수 |
| `orchestrator/main.py` | 작업 API, 큐와 전체 파이프라인 |
| `orchestrator/setup_manager.py` | Docker·xMem 환경 준비와 예측 코드 동기화 |
| `orchestrator/xmem_runner.py` | 컨테이너의 최종 VRAM 예측기 호출 |
| `orchestrator/instance_filter.py` | 지원 인스턴스, VRAM·리전·예산 필터 |
| `orchestrator/runtime_adapter.py` | 실행시간 호출과 배치 곡선 |
| `orchestrator/recommendation.py` | SLO 판정과 운영 배치 선택 |
| `vram_final/cgf680/` | CPU 요청 기록·보완·할당기 재생 |
| `vram_final/data/` | GPU별 메모리 프로필과 cuDNN 표 |
| `tests/` | 예측·필터·추천 등의 회귀 테스트 |

## xMem 출처 및 라이선스

CloudGPUFit은 [xMem: A Cross-Architecture GPU Memory Estimator](https://github.com/Stone-ResearchLife/xMem)의 **CachingAllocator와 관련 구성 요소**를 GPU 메모리 예측에 사용합니다.

| 항목 | 내용 |
|---|---|
| 원본 프로젝트 | [Stone-ResearchLife/xMem](https://github.com/Stone-ResearchLife/xMem) |
| 고정 커밋 | [`1ee4bd08dda277a6248abee5b6d40e0d6067efaa`](https://github.com/Stone-ResearchLife/xMem/tree/1ee4bd08dda277a6248abee5b6d40e0d6067efaa) |
| 라이선스 | MIT License |
| 원본 저작권 고지 | `Copyright (c) 2025 Jiabo Shi` |
| 라이선스 전문 | [이 저장소에 보존한 원문](licenses/xMem-MIT.txt) · [고정 커밋의 원본 LICENSE](https://github.com/Stone-ResearchLife/xMem/blob/1ee4bd08dda277a6248abee5b6d40e0d6067efaa/LICENSE) |

설치 과정은 원본 xMem을 고정 커밋으로 내려받으며, 원본 저장소의 라이선스 파일을 유지합니다. 최종 VRAM 경로는 고정된 allocator 소스의 파일 해시를 검사하고, 인스턴스별 재생 설정과 입력 요청 목록을 보완해 사용합니다. CloudGPUFit은 추론용 CPU 요청 기록, 모델 적재 요청 합성, GPU 작업 공간 보완, GPU별 outside, 실행시간·비용·추천 흐름을 이 구성 요소와 연결합니다.

MIT 조건에 따라 xMem 코드의 복사본이나 상당 부분을 배포할 때 원래 저작권 고지와 허가문을 함께 유지해야 합니다. 이 저장소의 xMem에서 복제·파생된 부분에도 해당 원본 고지를 유지합니다. xMem 전체를 함께 재배포하는 경우에는 원본 저장소 안의 별도 제3자 코드에 붙은 라이선스 고지도 확인·유지해야 합니다.

**이 항목과 `licenses/xMem-MIT.txt`는 xMem에 대한 제3자 라이선스 고지이며, CloudGPUFit 전체를 MIT로 배포한다는 선언은 아닙니다.** 다른 의존성과 Hugging Face 모델 가중치는 각각의 라이선스·이용 조건을 따릅니다.
