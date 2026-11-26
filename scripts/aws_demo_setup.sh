#!/usr/bin/env bash
# CloudGPUFit 시연 서버 준비 (Ubuntu 22.04/24.04 EC2, 저장소 루트에서 실행)
#   bash scripts/aws_demo_setup.sh          # 설치 + 빌드 + 실행 (tmux 세션 cgf-orch, cgf-web)
#   bash scripts/aws_demo_setup.sh start    # 설치 없이 실행만
#   bash scripts/aws_demo_setup.sh stop     # 두 세션 종료
# 실행 후 노트북에서:  ssh -i <키>.pem -L 3000:localhost:3000 ubuntu@<EC2 공인 IP>
#                      브라우저로 http://localhost:3000
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ACTION="${1:-all}"

stop() {
  tmux kill-session -t cgf-orch 2>/dev/null || true
  tmux kill-session -t cgf-web 2>/dev/null || true
}

install() {
  echo "[1/5] 시스템 패키지 (docker, git, python, tmux, node 20)"
  sudo apt-get update -y
  sudo apt-get install -y docker.io git tmux python3-venv python3-pip curl ca-certificates
  if ! command -v node >/dev/null || [ "$(node -v | cut -c2- | cut -d. -f1)" -lt 20 ]; then
    curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
    sudo apt-get install -y nodejs
  fi
  sudo systemctl enable --now docker
  if ! id -nG "$USER" | grep -qw docker; then
    sudo usermod -aG docker "$USER"
    echo "  docker 그룹에 추가했습니다. 'newgrp docker' 또는 재접속 후 이 스크립트를 다시 실행하세요."
    exit 0
  fi

  echo "[2/5] CPU 확인 (FP16 명령이 있으면 LLM VRAM 예측을 실제 FP16 실행으로 함)"
  if grep -qwE 'avx512_fp16|amx_fp16' /proc/cpuinfo; then echo "  FP16 지원 CPU: fp16_real"; else echo "  FP16 미지원 CPU: fp32_shadow로 자동 전환"; fi

  echo "[3/5] 오케스트레이터 가상환경"
  cd "$REPO/orchestrator"
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install -q -r requirements.txt -r requirements-runtime.txt

  echo "[4/5] 웹 빌드"
  cd "$REPO/web"
  npm ci --no-audit --no-fund
  npm run build
}

start() {
  stop
  echo "[5/5] 실행: 오케스트레이터 :8000, 웹 :3000 (둘 다 localhost에만 열림)"
  tmux new-session -d -s cgf-orch "cd '$REPO/orchestrator' && .venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000 2>&1 | tee -a '$REPO/orchestrator/orchestrator.log'"
  tmux new-session -d -s cgf-web "cd '$REPO/web' && ORCHESTRATOR_URL=http://127.0.0.1:8000 npx next start -H 127.0.0.1 -p 3000 2>&1 | tee -a '$REPO/web/web.log'"
  for i in $(seq 1 30); do curl -sf http://127.0.0.1:8000/docs >/dev/null && break; sleep 2; done
  echo "  xmem-cpu 컨테이너 준비 (최초 1회 이미지 pull·xMem clone·pip 설치로 수 분)"
  curl -s -X POST http://127.0.0.1:8000/setup || true
  echo
  echo "준비 완료. 로그: tmux attach -t cgf-orch / tmux attach -t cgf-web"
}

case "$ACTION" in
  all) install; start ;;
  start) start ;;
  stop) stop ;;
  *) echo "usage: $0 [all|start|stop]"; exit 1 ;;
esac
