# WMZoo

**이미지 워터마킹 14가지 방식을 하나의 Python API로 사용합니다.** 기존 이미지에 워터마크를 삽입하는 11가지 방식과 이미지 생성 중에 삽입하는 3가지 방식을 제공합니다. 두 경우 모두 `detect()`로 결과를 확인합니다.

[English](README.md) · [모델별 비트 수와 설치 옵션](README.md#catalog) · [검증 범위](README.md#test-coverage)

## CPU에서 세 가지 방식 실행하기

Python 3.10 이상에서 다음 명령을 실행하세요. 예제가 입력 이미지를 만들기 때문에 사진이나 데이터셋을 미리 준비할 필요가 없습니다. `riva` 옵션은 PyTorch와 ONNX Runtime을 설치하며, RivaGAN 가중치는 패키지에 들어 있습니다.

```bash
git clone https://github.com/Bosung-Yang/WMZoo.git
cd WMZoo
python -m pip install -e '.[riva]'
python examples/roundtrip.py dwtdct dwtdctsvd rivagan
```

목록만 확인하려면 저장소에서 `python -m pip install .`을 실행한 다음 `python -m wmzoo`를 입력하세요. 모델 목록을 조회할 때는 가중치를 받지 않습니다.

## 내 사진에 워터마크 넣기

```python
import numpy as np
from PIL import Image
import wmzoo

rgb = np.asarray(Image.open("photo.jpg").convert("RGB"))
for name in ["dwtdct", "dwtdctsvd", "rivagan"]:
    model = wmzoo.load(name)
    message = model.random_message(seed=7)
    marked = model.embed(rgb, message)
    result = model.detect(marked)
    print(name, model.nbits, result.bit_accuracy(message))
```

- 이미지는 RGB 순서의 `uint8` NumPy 배열입니다. 위 세 방식은 픽셀이 65,536개 이상인 이미지를 받습니다.
- 직접 메시지를 지정하려면 길이가 `model.nbits`인 0과 1의 배열을 넣으세요.
- `result.bits`는 복원한 메시지입니다. `result.bit_accuracy(message)`는 원래 메시지와 일치하는 비트의 비율입니다. 사진 한 장의 복원율로 모델 순위나 워터마크 존재 여부를 판단할 수는 없습니다.

결과를 저장하려면 아래 명령을 실행하세요. 모델마다 PNG 이미지와 원래 메시지가 담긴 `.npy` 파일을 만듭니다. 같은 이름의 파일은 덮어씁니다.

```bash
python examples/roundtrip.py dwtdct rivagan --image photo.jpg --save-dir outputs
```

## 모델 선택하기

| 용도 | 모델 ID | 설치 옵션 |
|---|---|---|
| 기존 이미지에 삽입 | `dwtdct`, `dwtdctsvd`, `rivagan` | `.[riva]` |
| VideoSeal 기반 모델 | `videoseal`, `pixelseal`, `chunkyseal` | `.[seal]` |
| TorchScript 모델 | `hidden`, `trustmark`, `wam`, `mbrs`, `cin` | `.[seal]` |
| 생성 중 삽입 | `treering`, `gaussian_shading` | `.[sd]` |
| VideoSeal 검출기를 이용한 생성 | `guidance_vs` | `.[sd,seal]` |

`seal` 옵션을 사용하는 모델은 [VideoSeal 소스 설정](README.md#videoseal-and-torchscript-backends)이 한 번 필요합니다. 설정한 뒤에는 `wmzoo.load("hidden")`처럼 이름으로 불러옵니다. 첫 실행 시 필요한 가중치를 받습니다. VideoSeal도 이 패키지에서는 이미지 한 장씩 처리합니다.

## 생성형 모델 사용하기

`python -m pip install -e '.[sd]'`로 설치합니다. 기본 Stable Diffusion 모델은 처음 실행할 때 수 GB를 내려받을 수 있습니다. 로컬 모델이 있다면 `load`에 `model_id="/path/to/diffusers-pipeline"`을 지정하세요.

```python
import wmzoo

model = wmzoo.load("treering")
message = model.random_message(seed=7)
marked, clean = model.generate("A lighthouse at dusk", seed=42, msg=message)
result = model.detect(marked)
print(result.score if message is None else result.bit_accuracy(message))
```

`generate`는 워터마크를 넣은 이미지와 비교용 이미지를 반환합니다. Tree-Ring은 메시지가 없는 방식이라 `message`가 `None`이고, `result.score`가 높을수록 기준 패턴과 가깝습니다.

## 검증 범위와 라이선스

DWT-DCT, DWT-DCT-SVD, RivaGAN, HiDDeN은 CPU에서 실제 삽입과 검출을 확인했습니다. 나머지 방식은 무작위 초기화 모델이나 로더 수준에서 확인했습니다. [모델별 테스트 내역](README.md#test-coverage)을 참고하세요.

WMZoo 어댑터에는 [MIT 라이선스](LICENSE)가 적용됩니다. 외부 구현과 가중치에는 각각의 이용 조건이 적용됩니다.
