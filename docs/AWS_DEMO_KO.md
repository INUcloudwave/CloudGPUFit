# AWS에서 실행해 노트북 브라우저로 시연하기

## 1. EC2 인스턴스

| 항목 | 권장 |
|---|---|
| 유형 | **m7i.2xlarge** (8 vCPU, 32 GiB, Sapphire Rapids). 큰 모델(T5-3B, Qwen 1.5B 이상)을 보여 줄 거면 r7i.2xlarge(64 GiB) |
| AMI | Ubuntu Server 24.04 LTS (x86_64) |
| 디스크 | gp3 100 GB (PyTorch 이미지 약 8 GB + 모델 캐시) |
| 보안 그룹 | 인바운드 **SSH(22)만, 내 IP**. 3000/8000은 열지 않는다 (SSH 터널로 접속) |
| GPU | 필요 없음. 예측기는 전부 CPU로 돈다 |

- m7i/r7i/c7i는 CPU에 FP16 명령이 있어 LLM·T5 VRAM 예측을 논문의 최종 방식(실제 FP16 실행)으로 한다. 다른 CPU면 FP32 실행 + FP16 환산으로 자동 전환된다.

## 2. 저장소 받기 (비공개 저장소)

```bash
ssh -i <키>.pem ubuntu@<EC2 공인 IP>
sudo apt-get update -y && sudo apt-get install -y gh git
gh auth login            # GitHub 계정으로 로그인 (브라우저 코드 방식)
gh repo clone kyj2001/CloudGPUFit -- -b integration/vram-latency-latest
cd CloudGPUFit
```

## 3. 설치·실행 (한 번에)

```bash
bash scripts/aws_demo_setup.sh
```

- 처음에 docker 그룹 안내가 나오면 `exit`로 나갔다가 다시 접속해서 같은 명령을 한 번 더 실행한다.
- 마지막 단계에서 `xmem-cpu` 컨테이너를 준비한다(최초 1회 수 분).
- 다시 켤 때는 `bash scripts/aws_demo_setup.sh start`, 끌 때는 `stop`.
- 게이트 모델(Llama 등)을 쓰려면 실행 전에 `export HF_TOKEN=hf_...`.

## 4. 노트북에서 접속

노트북 터미널에서 (창을 열어 둔 채로):

```bash
ssh -i <키>.pem -N -L 3000:localhost:3000 ubuntu@<EC2 공인 IP>
```

브라우저에서 **http://localhost:3000** 을 연다. Windows도 PowerShell에 같은 명령을 쓰면 된다.

## 5. 녹화 전 미리 해 둘 것

1. **리전 가격 캐시 데우기**: 리전별 AWS 가격 파일(약 200 MB)을 처음 한 번 받는다. 녹화 전에 같은 리전(예: 서울 ap-northeast-2)으로 한 번 예측을 돌려 두면 녹화 때 기다리지 않는다.
2. **모델 캐시 데우기**: 시연할 모델로 한 번 돌려 두면 가중치 다운로드가 빠진다.
3. 결과 화면이 잘 나오는지 확인

| 시연 예시 | 입력 | 확인할 것 |
|---|---|---|
| LLM (PPT 예시) | `facebook/opt-125m`, 배치 8, 입력 512, 생성 128, FP16 | GPU별 VRAM 표에서 g6 1,108 MiB (PPT의 g6 실측과 같음) |
| 이미지 분류 | `microsoft/resnet-18`, 배치 8, 해상도 224 | PyTorch 할당자 값이 g5만 80 MiB, 나머지 84 MiB (실측과 같음). g6 예측 VRAM 316 MiB |
| 인코더-디코더 | `google-t5/t5-small`, 배치 8, 인코더 256, 생성 128 | 6종 모두 reserved 292 MiB |

## 6. 문제 해결

| 증상 | 확인 |
|---|---|
| 접속이 안 됨 | SSH 터널 창이 열려 있는지, `tmux ls`에 `cgf-orch`·`cgf-web`이 있는지 |
| "VRAM 예측에 실패했습니다" | `tmux attach -t cgf-orch` 로그. 모델 다운로드 실패면 네트워크/HF_TOKEN |
| VRAM 예측이 오래 걸림 | 큰 모델·배치는 CPU 실행 시간이 길다. 시간 제한은 `CGF_VRAM_TIMEOUT_SECONDS`(기본 1800초) |
| 가격 조회 실패 | EC2에서 `curl -I https://pricing.us-east-1.amazonaws.com` 확인 |

녹화가 끝나면 인스턴스를 **중지(Stop)** 해서 요금이 계속 나가지 않게 한다.
