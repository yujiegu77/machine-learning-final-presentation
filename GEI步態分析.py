
import cv2
import imageio
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from ultralytics import YOLO
import math


# ==================================================
# 1. 基本設定
# ==================================================

VIDEO_DIR = Path(
    r"C:\Users\USER\Desktop\機器學習程式碼\Coffee_room_01\Coffee_room_01\Videos"
)

FALL_VIDEO = "video (1).avi"
NORMAL_VIDEO = "video (26).avi"

OUTPUT_DIR = Path(
    r"C:\Users\USER\Desktop\機器學習程式碼\GEI_output"
)

# 正規化後的人體高度
TARGET_HEIGHT = 128

# 每隔幾個影格擷取一次
FRAME_INTERVAL = 3

# 跌倒與正常影片統一使用 100 格
MAX_FRAMES = 100

# YOLO 信心度
CONFIDENCE = 0.4

# YOLO 人體分割模型
MODEL_NAME = "yolov8n-seg.pt"

# 連續輪廓排列圖每列幾張
SEQUENCE_COLS = 6


# ==================================================
# 2. 檢查影片是否可以讀取
# ==================================================

def check_video(path):

    print(f"\n檢查影片：{path.name}")

    reader = None

    try:
        reader = imageio.get_reader(
            str(path),
            format="FFMPEG"
        )

        first_frame = reader.get_data(0)

        if first_frame is None:
            raise RuntimeError("無法讀取影片第一張影格")

        print("影片讀取成功！")
        print("影片尺寸：", first_frame.shape)

    except Exception as e:

        raise RuntimeError(
            f"影片讀取失敗：{path}\n{e}"
        )

    finally:

        if reader is not None:
            reader.close()


# ==================================================
# 3. 擷取並正規化人體輪廓
# ==================================================

def normalize_silhouette(mask):

    # 找出人體輪廓的有效範圍
    ys, xs = np.where(mask > 0)

    if len(xs) == 0 or len(ys) == 0:
        return None

    # 裁切人體範圍
    x_min = xs.min()
    x_max = xs.max() + 1

    y_min = ys.min()
    y_max = ys.max() + 1

    person = mask[y_min:y_max, x_min:x_max]

    original_h, original_w = person.shape

    if original_h == 0 or original_w == 0:
        return None

    # 統一高度，寬度依照比例計算
    scale = TARGET_HEIGHT / original_h

    new_w = max(
        1,
        round(original_w * scale)
    )

    # 等比例縮放，不拉伸、不壓扁
    resized = cv2.resize(
        person,
        (new_w, TARGET_HEIGHT),
        interpolation=cv2.INTER_NEAREST
    )

    # 二值化，確保只有黑白人體輪廓
    resized = np.where(
        resized > 0,
        255,
        0
    ).astype(np.uint8)

    return resized


# ==================================================
# 4. 使用 YOLO 擷取影片中的人體輪廓
# ==================================================

def extract_person_silhouettes(video_path, model):

    print("\n開始處理影片：", video_path.name)

    reader = None

    # 儲存已經正規化的人體輪廓
    normalized_silhouettes = []

    frame_index = 0
    processed_count = 0

    try:

        reader = imageio.get_reader(
            str(video_path),
            format="FFMPEG"
        )

        for frame in reader:

            frame_index += 1

            # 按照設定間隔擷取影格
            if frame_index % FRAME_INTERVAL != 0:
                continue

            frame = np.asarray(frame)

            if frame.ndim != 3 or frame.shape[2] < 3:
                continue

            # ImageIO 讀取的是 RGB
            frame = frame[:, :, :3].copy()

            # YOLO 人體分割
            results = model.predict(
                source=frame,
                classes=[0],
                conf=CONFIDENCE,
                verbose=False
            )

            if not results:
                continue

            result = results[0]

            # 確認是否有人體分割遮罩
            if result.masks is None:
                continue

            masks = result.masks.data.cpu().numpy()

            if len(masks) == 0:
                continue

            # 選擇面積最大的人的輪廓
            best_mask = None
            best_area = 0

            for current_mask in masks:

                current_mask = (
                    current_mask > 0.5
                ).astype(np.uint8) * 255

                # 將遮罩尺寸調整成原始影像大小
                if current_mask.shape != frame.shape[:2]:

                    current_mask = cv2.resize(
                        current_mask,
                        (
                            frame.shape[1],
                            frame.shape[0]
                        ),
                        interpolation=cv2.INTER_NEAREST
                    )

                area = np.count_nonzero(current_mask)

                if area > best_area:

                    best_area = area
                    best_mask = current_mask

            if best_mask is None:
                continue

            # 正規化人體輪廓
            normalized = normalize_silhouette(
                best_mask
            )

            if normalized is None:
                continue

            normalized_silhouettes.append(normalized)

            processed_count += 1

            if processed_count % 20 == 0:

                print(
                    f"已擷取 {processed_count} 張人體輪廓"
                )

            if processed_count >= MAX_FRAMES:
                break

    except Exception as e:

        raise RuntimeError(
            f"處理影片時發生錯誤：{video_path.name}\n{e}"
        )

    finally:

        if reader is not None:
            reader.close()

    print(
        f"\n{video_path.name} 人體輪廓擷取完成！"
    )

    print(
        "成功擷取影格數：",
        len(normalized_silhouettes)
    )

    if len(normalized_silhouettes) == 0:

        raise RuntimeError(
            f"{video_path.name} 沒有成功擷取到人體輪廓。"
            "請確認影片中有人物，或調整 YOLO 信心度。"
        )

    return normalized_silhouettes


# ==================================================
# 5. 水平中心對齊
# ==================================================

def align_silhouettes(silhouettes, canvas_width):

    aligned = []

    for person in silhouettes:

        h, w = person.shape

        # 建立相同大小的黑色畫布
        canvas = np.zeros(
            (TARGET_HEIGHT, canvas_width),
            dtype=np.uint8
        )

        # 以人體輪廓水平中心對齊
        x_offset = (canvas_width - w) // 2

        canvas[
            :,
            x_offset:x_offset + w
        ] = person

        aligned.append(canvas)

    return aligned


# ==================================================
# 6. 計算 GEI
# ==================================================

def calculate_gei(silhouettes):

    print("\n開始計算 GEI...")

    # 將所有人體輪廓轉成浮點數
    stack = np.stack(
        silhouettes,
        axis=0
    ).astype(np.float32)

    # 逐像素平均
    gei = np.mean(
        stack,
        axis=0
    )

    gei = np.clip(
        gei,
        0,
        255
    ).astype(np.uint8)

    return gei


# ==================================================
# 7. 儲存連續人體輪廓排列圖
# ==================================================

def save_sequence_image(silhouettes, output_path):

    print("\n製作連續人體輪廓排列圖...")

    if len(silhouettes) == 0:
        print("沒有可用的人體輪廓")
        return

    cols = SEQUENCE_COLS

    rows = math.ceil(
        len(silhouettes) / cols
    )

    h, w = silhouettes[0].shape

    # 每張影格上方預留編號空間
    label_height = 24

    cell_height = h + label_height
    cell_width = w

    sheet = np.zeros(
        (
            rows * cell_height,
            cols * cell_width
        ),
        dtype=np.uint8
    )

    for i, silhouette in enumerate(silhouettes):

        row = i // cols
        col = i % cols

        y = row * cell_height
        x = col * cell_width

        # 放入人體輪廓
        sheet[
            y + label_height:y + label_height + h,
            x:x + w
        ] = silhouette

        # 標示影格順序
        cv2.putText(
            sheet,
            f"Frame {i + 1}",
            (x + 5, y + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            255,
            1,
            cv2.LINE_AA
        )

    cv2.imwrite(
        str(output_path),
        sheet
    )

    print(
        "連續人體輪廓排列圖已儲存：",
        output_path
    )


# ==================================================
# 8. 儲存 GEI 圖片
# ==================================================

def save_gei(gei, output_path, title):

    plt.figure(figsize=(8, 4))

    plt.imshow(
        gei,
        cmap="gray",
        vmin=0,
        vmax=255,
        aspect="auto"
    )

    plt.title(title)

    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        str(output_path),
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("GEI 圖片已儲存：", output_path)


# ==================================================
# 9. 跌倒與正常 GEI 比較圖
# ==================================================

def save_comparison(fall_gei, normal_gei, output_path):

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.imshow(
        fall_gei,
        cmap="gray",
        vmin=0,
        vmax=255,
        aspect="auto"
    )

    plt.title("Fall GEI")

    plt.axis("off")

    plt.subplot(1, 2, 2)

    plt.imshow(
        normal_gei,
        cmap="gray",
        vmin=0,
        vmax=255,
        aspect="auto"
    )

    plt.title("Normal GEI")

    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        str(output_path),
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("GEI 比較圖已儲存：", output_path)


# ==================================================
# 10. 主程式
# ==================================================

def main():

    print("\n================================")
    print("       GEI 跌倒動作分析系統")
    print("================================\n")

    fall_path = VIDEO_DIR / FALL_VIDEO
    normal_path = VIDEO_DIR / NORMAL_VIDEO

    print("跌倒影片：", FALL_VIDEO)
    print("正常影片：", NORMAL_VIDEO)

    # 檢查檔案是否存在
    if not fall_path.exists():

        raise FileNotFoundError(
            f"找不到跌倒影片：{fall_path}"
        )

    if not normal_path.exists():

        raise FileNotFoundError(
            f"找不到正常影片：{normal_path}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 檢查影片
    check_video(fall_path)
    check_video(normal_path)

    # 載入 YOLO 模型
    print("\n正在載入 YOLOv8 Segmentation 模型...")

    model = YOLO(MODEL_NAME)

    print("YOLO 模型載入完成！")

    # 擷取跌倒影片
    fall_raw = extract_person_silhouettes(
        fall_path,
        model
    )

    # 擷取正常影片
    normal_raw = extract_person_silhouettes(
        normal_path,
        model
    )

    # 兩部影片共用同一個畫布寬度
    max_person_width = max(
        max(person.shape[1] for person in fall_raw),
        max(person.shape[1] for person in normal_raw)
    )

    # 至少保留 256 像素寬度
    canvas_width = max(
        256,
        max_person_width
    )

    print("\n正規化設定：")
    print("統一人體高度：", TARGET_HEIGHT)
    print("共用畫布寬度：", canvas_width)
    print("人體輪廓水平中心對齊")

    # 水平中心對齊
    fall_silhouettes = align_silhouettes(
        fall_raw,
        canvas_width
    )

    normal_silhouettes = align_silhouettes(
        normal_raw,
        canvas_width
    )

    # 計算 GEI
    fall_gei = calculate_gei(
        fall_silhouettes
    )

    normal_gei = calculate_gei(
        normal_silhouettes
    )

    # 儲存連續輪廓排列圖
    save_sequence_image(
        fall_silhouettes,
        OUTPUT_DIR / "Fall_Sequence.png"
    )

    save_sequence_image(
        normal_silhouettes,
        OUTPUT_DIR / "Normal_Sequence.png"
    )

    # 儲存 GEI
    save_gei(
        fall_gei,
        OUTPUT_DIR / "Fall_GEI.png",
        "Fall GEI"
    )

    save_gei(
        normal_gei,
        OUTPUT_DIR / "Normal_GEI.png",
        "Normal GEI"
    )

    # 儲存比較圖
    save_comparison(
        fall_gei,
        normal_gei,
        OUTPUT_DIR / "GEI_Comparison.png"
    )

    print("\n================================")
    print("       GEI 分析全部完成！")
    print("================================")

    print("\n輸出資料夾：")
    print(OUTPUT_DIR)

    print("\n總共產生五張圖片：")
    print("1. Fall_Sequence.png")
    print("2. Normal_Sequence.png")
    print("3. Fall_GEI.png")
    print("4. Normal_GEI.png")
    print("5. GEI_Comparison.png")


# ==================================================
# 11. 執行程式
# ==================================================

if __name__ == "__main__":
    main()




