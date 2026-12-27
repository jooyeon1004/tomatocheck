# MATA 실행 안내

[프로젝트 소개](./README.md) · [기술 기록](./engineering.md)

## 1. 오프라인 집계와 테스트

압축을 푼 폴더에서 실행합니다. Python 3.10 이상을 권장합니다.

```bash
python firestore_sync.py
python -m unittest -v test_mata
```

첫 명령은 합성 라벨 5세트를 집계합니다. 테스트는 가짜 Firestore 클라이언트와 YOLO 객체로 함수 간 데이터 전달을 확인합니다. 실서버 쓰기, 모델 학습, 기기 성능 측정은 수행하지 않습니다.

## 2. Google Colab에서 토마토 모델 학습하기

Colab의 GPU 런타임에서 `tomato_model.py`와 데이터셋 설정 파일을 준비합니다. 이미지, 라벨, 실제 클래스 순서가 담긴 YAML과 가중치는 이 저장소에 포함하지 않았습니다. YAML의 학습·검증 경로와 클래스 이름을 먼저 확인합니다. 통계 모듈이 기대하는 라벨은 [매핑표](./engineering.md#mapping)에 있습니다. 학습 데이터의 클래스 인덱스 순서를 유지합니다.

```python
%pip install ultralytics onnx
!python tomato_model.py train --data tomato_dataset.yaml --device 0 --export
```

학습이 끝나면 해당 실행의 최적 가중치 경로로 변환합니다. ONNX 변환만 하려면 다음과 같이 실제 체크포인트 경로를 지정합니다.

```bash
python tomato_model.py export --weights tomato_project/yolov8n_tomato/weights/best.pt
```

학습을 여러 번 하면 결과 디렉터리가 달라질 수 있습니다. 출력된 경로를 사용하세요. 초기 가중치와 내보내기 도구는 처음 사용할 때 다운로드가 필요할 수 있습니다. 현재 코드에는 FP16 옵션이 없습니다. 실제 장치에서 호환성, 지연 시간과 메모리 사용량을 별도로 검증해야 합니다.

## 3. Firestore 연결 확인하기

실제 연결이 필요한 경우에만 아래 과정을 진행합니다. Firebase Admin SDK는 기본 애플리케이션 인증 정보(ADC)를 사용합니다. 접근 권한이 있는 개발용 프로젝트와 기본 Firestore 데이터베이스가 필요합니다. 서비스 계정 JSON을 사용하는 경우 파일은 저장소 밖에 보관하고, 경로는 실행 환경에만 설정합니다.

Windows PowerShell에서 아래 경로를 자신의 로컬 경로로 바꿉니다. 이미 ADC가 설정되어 있다면 환경 변수 지정은 생략합니다.

```powershell
python -m pip install firebase-admin
$env:GOOGLE_APPLICATION_CREDENTIALS = "C:\private\dev-service-account.json"
python -c "from firestore_sync import open_firestore, check_connection; print(check_connection(open_firestore()))"
```

읽기 한 번으로 `farm_data/Zone_A`의 존재 여부를 확인합니다. `True`는 문서 있음, `False`는 문서 없음입니다. 권한·인증·연결 오류는 예외로 나타납니다. 기존 통계 문서를 테스트 문구로 덮어쓰지 않습니다.

### 집계와 저장의 경계

```python
from firestore_sync import TomatoProjectConnector

zone = TomatoProjectConnector("Zone_A")
zone.collect_data(["ripe", "half_ripe", "mold"])
print(zone.summary())
```

실제 저장은 호출자가 `zone.aggregate_and_upload(db)`를 명시적으로 호출할 때만 수행합니다. 대상 구역의 최신 통계와 이력이 바뀌므로 실습 시에는 별도 개발용 DB를 사용합니다. 한 구역당 한 인스턴스를 쓰고 한 작업에서 순차 호출합니다. 시간 측정, 영상 입력, 구역 변경은 외부 수집 프로그램의 역할입니다.

제어 예제는 명령 문서의 형식을 보여줍니다. 실제 명령을 전송하는 시작 코드는 넣지 않았습니다. `python -m unittest -v test_mata`로 모의 객체에서 정지 상태, 속도 범위와 명령 기록을 확인할 수 있습니다.

## 4. 딸기 영상 실험

[strawberry_demo.py](./strawberry_demo.py)는 딸기 분류 모델을 위한 별도 예제입니다. `requirements.txt`는 이 예제용입니다. 같은 폴더에 `strawberry_best.onnx`와 입력 영상을 준비합니다.

```bash
python -m pip install -r requirements.txt
python strawberry_demo.py --video Strawberry_good.mp4
python strawberry_demo.py --video Strawberry_bad.mp4 --headless --limit 10
```

영상 창은 Q 또는 Esc로 닫습니다. 모델은 일곱 개의 병해 후보 중 하나를 선택하며 정상 라벨이 없습니다. 딸기 분류 점수를 토마토 건강 지수에 넣지 않습니다.

## 참고 자료

- [Firebase Admin SDK 초기화](https://firebase.google.com/docs/admin/setup)
- [Firestore 일괄 쓰기](https://firebase.google.com/docs/firestore/manage-data/transactions#batched-writes)
- [Ultralytics 학습](https://docs.ultralytics.com/modes/train/) · [ONNX 내보내기](https://docs.ultralytics.com/modes/export/)
