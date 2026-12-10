# vehicle-detection — 車輛分割辨識與跨幀追蹤

使用 Ultralytics **YOLO11-seg** 預訓練分割模型，在 CPU 上即可辨識圖片或影片中的 **汽車（car）、摩托車（motorcycle）、巴士（bus）、貨車（truck）**，繪製半透明彩色遮罩、輪廓線、類別與信心度標籤，並在影片中進行跨幀多目標追蹤（同一輛車全程維持相同顏色與追蹤 ID），同時在畫面左上角顯示各車種即時數量統計。

> **重要觀念：一般辨識車輛不需要自己訓練模型！**  
> Ultralytics 官方預訓練權重（預設 `yolo11n-seg.pt`）已在 COCO 資料集訓練過，本來就具備辨識 `car`、`motorcycle`、`bus`、`truck` 的能力，第一次執行時會自動下載權重並直接使用。只有在你想辨識預訓練模型原本沒有分的項目（例如特定車款、救護車、工程車、特定車牌外觀等）時，才需要透過本專案提供的 `auto_label.py` 與 `train.py` 進行微調訓練。

---

## 環境需求

- Python 3.12（支援 CPU 推論，無需 GPU）
- `ffmpeg`（選用，用於將輸出影片轉為相容性最高的 H.264 MP4 並保留原影片音訊；若未安裝仍可透過 OpenCV 輸出 MP4）

---

## 安裝步驟

```bash
# 1. 取得專案並進入目錄
git clone https://github.com/james941022/vehicle-detection.git
cd vehicle-detection

# 2. 建立並啟用 Python 3.12 虛擬環境
python3 -m venv .venv
source .venv/bin/activate

# 3. 安裝相依套件（包含 CPU 版 PyTorch、Ultralytics、OpenCV）
pip install -r requirements.txt
```

> Windows PowerShell 啟用虛擬環境請改用：`.venv\Scripts\Activate.ps1`

---

## 快速開始（`detect.py`）

第一次執行時會自動下載 `yolo11n-seg.pt` 模型權重。

### 1. 圖片辨識範例

```bash
python detect.py --source street.jpg --output outputs/street_detected.jpg --headless
```

### 2. 影片辨識與跨幀追蹤範例

```bash
python detect.py --source traffic.mp4 --output outputs/traffic_detected.mp4 --headless
```

若想先快速測試前 90 幀，或指定只辨識汽車與摩托車：

```bash
python detect.py --source traffic.mp4 --classes car,motorcycle --max-frames 90 --headless
```

### `detect.py` 常用參數說明

| 參數 | 預設值 | 說明 |
| --- | --- | --- |
| `--source` | （必填） | 輸入圖片（`.jpg`/`.png` 等）或影片（`.mp4`/`.mov` 等）路徑 |
| `--output` | `outputs/<檔名>_detected.<副檔名>` | 輸出檔案路徑（影片會輸出為 `.mp4`） |
| `--model` | `yolo11n-seg.pt` | 模型權重，可改用較精準的 `yolo11s-seg.pt` 或自行微調後的 `best.pt` |
| `--classes` | `car,motorcycle,bus,truck` | 要辨識的車輛類別，以逗號分隔 |
| `--conf` | `0.25` | 信心度門檻 |
| `--headless` | `False` | 加上此參數時不開啟即時預覽視窗（伺服器或終端機環境建議使用） |
| `--max-frames` | `0` | 影片僅處理前 N 幀（`0` 表示全部處理） |
| `--width` | `1080` | 輸出影像寬度（依比例縮放；設為 `0` 維持原始解析度） |

---

## 進階：微調訓練自己的模型（`auto_label.py` + `train.py`）

若你需要辨識預訓練模型未區分的特定車種或自訂目標，可以使用預訓練模型先自動產生標註初稿，再人工微調或直接微調訓練。

### 步驟 1：從影片自動抽幀與標註（`auto_label.py`）

```bash
python auto_label.py --source traffic.mp4 --output datasets/auto_labeled --classes car,motorcycle --interval 15
```

執行後會在 `datasets/auto_labeled/` 下產生 YOLO 分割格式的資料集（`images/train/`、`labels/train/`）與對應的 `data.yaml`。  
你也可以參考專案根目錄提供的範例設定檔 [`data.yaml`](data.yaml)（內含 `car`、`motorcycle` 兩類設定）。

### 步驟 2：微調訓練（`train.py`）

```bash
python train.py --data datasets/auto_labeled/data.yaml --model yolo11n-seg.pt --epochs 50 --imgsz 640
```

訓練完成後，權重會儲存在 `runs/segment/train/weights/best.pt`，即可帶入 `detect.py` 使用：

```bash
python detect.py --source traffic.mp4 --model runs/segment/train/weights/best.pt --classes car,motorcycle --headless
```

可使用 `python auto_label.py --help` 與 `python train.py --help` 查看完整參數說明。

---

## 常見問題（FAQ）

1. **第一次跑會很久或需要自己下載模型嗎？**  
   不需要手動下載。第一次執行 `detect.py`、`auto_label.py` 或 `train.py` 時，Ultralytics 會自動下載 `yolo11n-seg.pt`（約數 MB），之後都會直接讀取本地檔案。
2. **沒有 GPU 可以跑嗎？**  
   可以。`requirements.txt` 已設定安裝 CPU 版 PyTorch，程式會自動在沒有 CUDA GPU 時使用 CPU 執行。如果想加速影片測試，可搭配 `--width 720` 或 `--max-frames 60`。
3. **為什麼預設沒有辨識到腳踏車（bicycle）？**  
   預設 `--classes` 為 `car,motorcycle,bus,truck`。如果需要包含腳踏車，只要加上 `--classes car,motorcycle,bus,truck,bicycle` 即可。
4. **輸出影片在瀏覽器或手機播不出來怎麼辦？**  
   請確認系統已安裝 `ffmpeg`。當系統有 `ffmpeg` 時，`detect.py` 會自動將影片轉碼為 H.264（`yuv420p`）並保留原始音訊。

---

## 授權條款

本專案採用 [MIT License](LICENSE) 授權。
