# 🧗‍♂️ Pose-based Center of Mass Tracker for Climbing

![Main Demo](docs/demo_main.gif)

**Pose-based Center of Mass Tracker**는 **MediaPipe Pose**를 활용해 영상 속 사람의 관절 위치를 추출하고, **생체역학 분절 질량 비율(Dempster, 1955)**을 적용하여 **정확한 무게중심(CoM)**을 계산·시각화하는 Python 분석 툴입니다.  
특히 **클라이밍(볼더링/리드)** 환경에서 활용할 수 있도록 **벽 좌표계 보정**, **홀드 위치 매핑**, **CoM 히트맵 생성** 기능을 제공합니다.

---

## ✨ 주요 기능
- **사람 동작 인식** : MediaPipe Pose로 33개 관절 좌표 추출
- **생체역학 기반 CoM 계산** : 각 분절별 질량 비율 적용
- **동영상 주석화** : 스켈레톤, 무게중심, 궤적 표시
- **.mov → .mp4 자동 변환** : ffmpeg 사용 (macOS 호환)
- **클라이밍 특화 기능**
  - 벽 좌표계 보정(호모그래피)
  - 홀드 위치 매핑 및 영상 오버레이
  - 세션 CoM 히트맵 생성(PNG 저장)
  - 벽 그리드 표시 옵션
- **출력**
  - 주석 포함 분석 영상(MP4)
  - 프레임별 CoM 좌표 CSV
  - 벽 좌표계 CoM 히트맵 PNG

---

## 📂 프로젝트 구조
```
pose-com/
├─ src/pose_com/
│   ├─ analyzer.py      # 분석 파이프라인
│   ├─ cli.py           # 명령행 인터페이스
│   ├─ geometry.py      # 기하 유틸리티
│   ├─ heatmap.py       # 히트맵 생성/오버레이
│   ├─ holds.py         # 홀드 좌표 관리
│   ├─ io_utils.py      # 비디오 IO, CSV 로깅, MOV 변환
│   ├─ segments.py      # 분절 정의 및 무게중심 계산
│   ├─ visualize.py     # 시각화 도구
│   └─ wall.py          # 벽 좌표계 보정
├─ videos/              # 입력/출력 영상 폴더
├─ config/              # 설정 파일 폴더
│   ├─ calib_wall.json  # 벽 보정 데이터
│   └─ holds.json       # 홀드 좌표 데이터
├─ requirements.txt
└─ README.md
```

---

## ⚙️ 설치
```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
brew install ffmpeg   # macOS MOV 변환용
```

---

## 📝 설정 파일 예시

**`config/calib_wall.json`**
```json
{
  "image_points": [[320,120],[1600,110],[1620,980],[300,1000]],
  "wall_size": [300, 450]
}
```
- `image_points`: 영상 속 벽의 4개 코너(좌상, 우상, 우하, 좌하) 픽셀 좌표
- `wall_size`: 벽 실측 크기 (단위 cm)

**`config/holds.json`**
```json
{
  "unit": "cm",
  "holds": [
    {"x": 30.0, "y": 40.0, "label": "S-L"},
    {"x": 60.0, "y": 42.0, "label": "S-R"},
    {"x": 250.0, "y": 400.0, "label": "TOP"}
  ]
}
```
- 홀드 좌표는 `calib_wall.json`의 벽 좌표계 기준

---

## 🚀 실행 예시

### 1) 기본 분석
```bash
python -m pose_com.cli   --input videos/route1.mp4   --output videos/route1_annot.mp4
```

### 2) 클라이밍 보정/홀드/히트맵 포함 분석
```bash
python -m pose_com.cli   --input videos/route1.mov   --output videos/route1_annot.mp4   --calib config/calib_wall.json   --holds config/holds.json   --draw-grid   --heatmap-out videos/route1_heatmap.png   --heatmap-bins 80,120   --heatmap-sigma 2.5
```

**옵션 설명**
| 옵션 | 설명 |
|------|------|
| `--calib` | 벽 좌표계 보정 JSON |
| `--holds` | 홀드 좌표 JSON |
| `--draw-grid` | 벽 그리드 라인 표시 |
| `--heatmap-out` | 최종 히트맵 PNG 저장 경로 |
| `--heatmap-bins` | 히트맵 해상도 (nx,ny) |
| `--heatmap-sigma` | 히트맵 가우시안 블러 강도 |

---

## 📊 출력 예시

**분석 영상 예시**
![Annotated Video](docs/demo_video.gif)

**CoM 히트맵 예시**
![Heatmap Example](docs/heatmap_example.png)

---

## 📌 참고
- `.mov` 파일은 ffmpeg로 자동 변환되어 사용됩니다.
- 정확한 벽 좌표계 보정을 위해 **정면 촬영**과 **정확한 4점 캘리브**가 필요합니다.
- 히트맵은 같은 `calib_wall.json`을 사용하면 여러 세션 데이터를 합쳐 분석할 수 있습니다.

---

## 🛠 향후 확장 아이디어
- 루트별 CoM 히트맵 비교
- 다이나믹 무브(런치/점프) 시 CoM 속도·가속도 분석
- 벽 기울기(오버행 각도) 자동 추정
- 클라이밍 동작 인식 및 무브 분류
- 세션별 성과 리포트 자동 생성
