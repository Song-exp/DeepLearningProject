# StoryWeaver-GPT — PyTorch 텐서만으로 구현한 GPT

> Decoder-only Transformer(GPT)를 `torch.nn` 계층과 자동 미분 없이 텐서 연산만으로 구현한 수업 프로젝트. 어텐션부터 역전파, Adam 옵티마이저, BPE 토크나이저까지 직접 만들고 셰익스피어 말뭉치로 학습했다.

| 형태 | 팀 |
|---|---|
| 경희대학교 '딥러닝(Deep Learning)' 수업 프로젝트 | 팀 프로젝트 |

## 문제

라이브러리의 완성된 계층을 호출해서는 Transformer가 실제로 어떻게 계산되고 학습되는지 보이지 않는다. 어텐션, 위치 인코딩, 피드포워드, 트랜스포머 블록을 텐서 수준에서 처음부터 다시 만들어 동작 원리를 확인하는 것이 목표였다.

처음에는 r/WritingPrompts로 GPT-2를 학습해 프롬프트에서 이야기를 생성하려 했다. 그러나 로컬 장비로 학습하기에는 모델이 너무 커서, 더 작은 Transformer와 셰익스피어 말뭉치로 범위를 줄였다. StoryWeaver-GPT라는 이름은 처음 목표를 기억하려고 그대로 두었다.

## 결과

- 선형 계층, ReLU/GeLU, 임베딩, 위치 인코딩, 멀티헤드 어텐션, LayerNorm, 피드포워드, 출력 투영을 순전파와 역전파까지 직접 구현했다. 모든 파라미터를 `requires_grad=False`로 두고 그래디언트를 손으로 계산한다.
- Adam 옵티마이저와 BPE 토크나이저(학습·인코딩·디코딩)도 직접 구현했다.
- 셰익스피어 말뭉치 학습 기록(`logs/config_shakesphere.json`): 1,500 에폭 동안 손실 4.80 → 1.06.
- 같은 구조의 `torch.nn` 버전(`src/transformer_torch.py`)을 따로 두어 비교할 수 있고, Gradio 웹 UI로 생성 결과를 확인한다.
- 생성 성능 자체는 PyTorch 기본 구현을 그대로 쓰는 것보다 낫다고 보기 어렵다. 목적은 성능이 아니라 구현을 통한 이해였다.

## 접근 방법

1. **수식 유도**: 계층별 그래디언트를 유도해 문서로 정리했다(`latex/backprop.tex`, `latex/transformer.tex`).
2. **구현**: `src/transformer.py`에 계층별 forward/backward를, `src/tokenizer.py`에 BPE 토크나이저를 작성했다.
3. **학습**: 로컬, Docker, 학교 HPC(Slurm)에서 학습했다.
4. **확인**: 샘플 생성, 토큰 확률 시각화, Gradio UI로 결과를 확인했다.

## 기술 스택

Python · PyTorch(텐서 연산) · Gradio · Docker · Slurm(HPC) · LaTeX

## 폴더 구조

```
├── src/                  # 최종 구현: transformer.py(직접 구현) · transformer_torch.py(torch.nn 비교본) · tokenizer.py(BPE)
├── model/                # 주석을 단 학습용 구현(transformer_study.py)과 토크나이저 파일
├── scripts/              # 구성 요소별 단계 구현 (attention, positional_encoding, feed_forward 등)
├── notebooks/            # 어텐션·임베딩·역전파·Adam·BPE 실험 노트북
├── latex/                # 수식 유도 문서와 발표 자료
├── logs/                 # 학습 손실 기록과 그래프 스크립트
├── hpc_demo/             # HPC 사용 예제
├── docker_demo/          # Docker 사용 예제
├── train_tokenizer.py · train_transformer.py · train_transformer_torch.py
└── generate_sample.py · gradio_webui.py · draw_token_prob.py
```

## 실행 방법

```bash
python -m venv venv && source ./venv/bin/activate     # Windows: .\venv\Scripts\Activate
pip install -r requirements.txt
python train_transformer.py                            # ./data/input.txt 필요
python gradio_webui.py                                 # 학습된 체크포인트(model/checkpoints/) 필요
```

- Windows이거나 CUDA 12.0 미만이면 [pytorch.org](https://pytorch.org/get-started/locally/)에서 맞는 버전을 설치한다.
- Docker: GPU를 쓰려면 NVIDIA 드라이버와 Docker를 설치하고, `Dockerfile`과 `docker-compose.yaml`의 CUDA 버전을 자기 환경에 맞춘다.
- HPC: `train_transformer.sh`가 Slurm 제출 예시다.
  ```bash
  sbatch -a 1 -p 24_Fall_Student_1 -G1 train_transformer.sh
  ```

## 데이터 & 라이선스

- 학습 말뭉치(`input.txt`, `test.wp_target`)와 학습된 체크포인트는 저장소에 포함하지 않는다.
- 노트북은 출력을 비운 상태다.
