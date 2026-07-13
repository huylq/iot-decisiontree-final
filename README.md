# Mô hình điều khiển máy lọc không khí

Project huấn luyện một cây quyết định nhỏ từ `data/decision_control.xlsx` để chọn chế độ:

- `0`: Off/Standby
- `1`: Low
- `2`: Medium
- `3`: High

## Phân tích dữ liệu

Sheet `all_cases` có 54 dòng, không có ô trống, gồm toàn bộ tổ hợp của 6 khoảng PM2.5, 3 khoảng nhiệt độ và 3 khoảng độ ẩm. Hai cột cuối không phải hai bài toán dự đoán khác nhau: `target_level` là nhãn số và `level_name` là tên của cùng nhãn đó.

Phân bố lớp là `0: 12`, `1: 18`, `2: 15`, `3: 9`. `rule_id` chỉ là mã dòng nên bị loại khỏi feature; `target_level` và `level_name` cũng bị loại để tránh rò rỉ nhãn. Bốn feature dùng để train là:

1. `pm25_bin`: mã thứ tự của khoảng PM2.5;
2. `temperature_bin`: mã thứ tự của khoảng nhiệt độ;
3. `humidity_bin`: mã thứ tự của khoảng độ ẩm;
4. `base_air_quality_score`: điểm nền trong file.

Cây quyết định phù hợp vì dữ liệu là bảng luật nhỏ, kết quả dễ giải thích và có thể chuyển thành các câu lệnh `if` trên vi điều khiển. Script giới hạn cây ở độ sâu 4, đánh giá bằng holdout có phân tầng và 5-fold cross-validation, sau đó train lại trên cả 54 luật để xuất bản deploy.

Lưu ý: tập hiện tại là dữ liệu luật tổng hợp rất nhỏ, không phải phép đo thực địa độc lập. Accuracy cao cho biết mô hình học đúng bảng luật, chưa chứng minh hệ thống sẽ hoạt động tốt với cảm biến nhiễu hoặc môi trường mới.

## Cài đặt và train

Trên PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/train_model.py
```

Kết quả được tạo tại:

- `artifacts/air_purifier_model.joblib`: model dùng trong Python;
- `artifacts/air_purifier_model.json`: cây ở dạng JSON dễ đọc;
- `reports/metrics.json`: accuracy, confusion matrix, feature importance và luật học được;
- `firmware/air_purifier_model.h`: hàm C/C++ không cần thư viện ML, dùng được trong firmware Arduino/ESP32.

## Dự đoán thử từ giá trị cảm biến

```powershell
python src/predict.py --pm25 20 --temperature 28 --humidity 75
```

Ví dụ trên trả về mode `2` (`Medium`). Script tự chuyển giá trị cảm biến thô sang đúng các khoảng trong file Excel.

Trong Arduino/ESP32, include file header và gọi:

```cpp
#include "air_purifier_model.h"

uint8_t mode = predict_air_purifier_mode(pm25, temperatureC, humidityPercent);
```

Nên kiểm tra lỗi/timeout của cảm biến và dùng chế độ an toàn trước khi gọi model. Vì dữ liệu độ ẩm chỉ bao phủ từ 30% trở lên, cần thu thập thêm mẫu nếu thiết bị thực tế thường chạy dưới 30% RH.

## Chạy kiểm thử

Sau khi train:

```powershell
python -m unittest discover -s tests -v
```

