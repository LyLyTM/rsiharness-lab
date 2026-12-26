# rsiharness-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **khi một agent tự sửa harness của chính mình qua
nhiều vòng, và bản sửa chỉ được chấp nhận nếu điểm trên nhiệm vụ huấn
luyện cải thiện, thì điểm trên nhiệm vụ held-out (chưa thấy) thực sự
đi đâu — và cổng chấp nhận, proposer, nhiễu đánh giá, tập validation
thay đổi kết cục đó ra sao?**

Lấy cảm hứng từ abstract của *RSIBench: Can AI Agents Improve Their
Own Harnesses?* (Yuxuan Zhang và cộng sự, arXiv:2612.41450, nộp
24/12/2026). Lab này chỉ đọc abstract, **không tái lập** benchmark của
tác giả (khẳng định của tác giả: 7 mô hình trên 100 nhiệm vụ
Terminal/Environment Learning/Software Engineering/Science, trọng số
đóng băng, mỗi vòng agent sửa harness Pi dựa trên quỹ đạo, bản sửa chỉ
thay harness hiện tại nếu điểm huấn luyện cải thiện; RSI lift là điểm
held-out cuối trừ đầu; một mô hình đạt +8,33 điểm phần trăm, một mô
hình khác chỉ +0,55 và mất 8,33 điểm phần trăm held-out ở Science dù
điểm huấn luyện tăng; chuyển giao liên miền không đều theo cặp
nguồn–đích). Mọi số dưới đây là của mô hình tự hình thức hoá trong
repo này.

## Mô hình

- Harness là bitmask của `m` module. Mỗi module `i` có hiệu ứng huấn
  luyện `a[i]` và hiệu ứng held-out `b[i]` thuộc `{-1, 0, 1}`; điểm
  của harness là tổng hiệu ứng các module đang bật. Mặc định `m=4`,
  `R=5` vòng, harness đầu tắt hết.
- Census exact trên mọi cảnh quan hiệu ứng với trọng số hữu tỉ:
  `a[i]` i.i.d. với P(+1)=1/2, P(0)=1/4, P(-1)=1/4 (bản sửa đề xuất
  nghiêng về có ích); `b[i] = a[i]` với xác suất `rho` (mặc định
  1/2), ngược lại rút lại độc lập cùng phân phối biên — `rho` là núm
  đồng thuận train/held-out, từ độc lập (0) tới trùng khớp (1).
- Mỗi vòng proposer đề xuất một bản sửa (lật một module, hoặc biến
  thể), cổng chấp nhận chỉ nhìn hiệu ứng huấn luyện (có thể nhiễu),
  bản sửa được chấp nhận thì kế thừa cho vòng sau. Phân phối harness
  qua các vòng được truyền exact bằng DP. RSI lift = điểm held-out
  cuối − đầu.
- Biến thể: cổng strict `>0` / non-strict `>=0` / luôn nhận / biên
  margin, proposer đều / tham lam theo train / cố định từ harness gốc
  (không kế thừa) / oracle held-out / best-of-k ứng viên / kỹ năng
  hỗn hợp q, nhiễu đánh giá, cổng validation-split, tương tác cặp
  module, chuyển giao liên miền, dừng theo patience, thang m.

## Phát hiện chính (benchmark 10 bảng, ~43 giây CPU)

- **Cổng train không bảo đảm lift dương, và lift co lại theo hệ số
  exact**: ở `rho=1/2`, E[train lift]=1,5254 nhưng E[held-out
  lift]=0,9534 — đúng 5/8, và tổng quát E[held] =
  `(rho + (1-rho)/4)·E[train]`; điều kiện theo train lift thực hiện
  cũng vậy (train lift 1/2/3/4 → E[held] 0,6250/1,2500/1,8750/2,5000
  exact). P(lift âm)=0,0693 và *toàn bộ* số đó là các vòng chạy đã qua
  cổng train với train lift dương. Một bản sửa được cổng chấp nhận
  (train delta +1) vẫn có held-out delta −1 với xác suất đúng 1/8;
  kết cục rủi ro nhất là đúng một bản sửa được chấp nhận:
  P(held<0 | train lift=1)=0,1250, cao hơn mọi mức train lift khác.
- **`rho` quyết định dấu của câu chuyện, train lift thì không đổi**:
  train lift đứng yên 1,5254 ở mọi `rho`, trong khi held-out lift đi
  0,3813 (`rho=0`) → 0,9534 (1/2) → 1,5254 (1) và P(lift âm) đi
  0,1874 → 0,0693 → 0. Ngay cả `rho=0` lift kỳ vọng vẫn dương vì bản
  sửa nghiêng có ích theo biên — một phần "RSI lift" đo được có thể
  chỉ là độ nghiêng có ích chung của các bản sửa, không phải đồng
  thuận train/held-out. Chuyển giao thuần sang miền đích đã trung
  tâm hoá (mix=0): E[lift]=0 exact nhưng P(lift âm)=0,2947.
- **Kế thừa là nơi lift tích luỹ**: proposer cố định từ harness gốc
  (không kế thừa bản sửa) chỉ đạt train lift 0,8662 / held 0,5414 và
  P(âm)=0,1083, so với proposer tiến hoá 1,5254 / 0,9534 / 0,0693.
  Vòng lặp kế thừa gần gấp đôi lift kỳ vọng trong mô hình này — và
  cũng là thứ duy nhất làm P(âm) giảm theo vòng (R=2: 0,0713 →
  R=20: 0,0628, bão hoà khi train lift chạm trần 2).
- **Proposer giỏi hơn cài nhiều module hại hơn, nhưng ít âm ròng
  hơn**: kỹ năng q=0→1 (đều → tham lam train) nâng held lift
  0,9534→1,2500 và hạ P(âm) 0,0693→0,0627, trong khi P(có ít nhất
  một module hại đang bật) *tăng* 0,1780→0,2275. Best-of-k ứng viên
  hội tụ về tham lam (k=4 trùng exact). Oracle proposer nhìn held-out
  đạt 1,4325 với P(âm)=0,0023 — vẫn khác 0, vì cổng train có thể
  chấp nhận một cú lật hại held-out khi mọi cú lật đều hại held-out
  nhưng một cú giúp train.
- **Cổng lỏng mua lift bằng rủi ro**: non-strict `>=0` giữ nguyên
  train lift exact nhưng held lift tăng 0,9534→1,0139 (module delta-0
  vẫn nghiêng có ích ở held-out) đồng thời P(âm) tăng
  0,0693→0,0804 và số bản sửa nhận vào gần gấp đôi. Luôn nhận:
  train/held lift cùng 0,4844, P(âm)=0,2280. Ngược lại cổng margin
  (bản sửa hai module, đòi train delta ≥2) cắt P(âm)
  0,0541→0,0242 nhưng held lift rơi 0,9773→0,7017 và 47% vòng chạy
  không đổi harness.
- **Nhiễu đánh giá + chọn ứng viên = winner's curse đo được**: nhiễu
  eps=1/5 trên delta quan sát làm proposer đều mất train lift
  1,5254→1,3446, P(âm) tăng 0,0693→0,0774, nhưng số bản sửa nhận vào
  *tăng*. Với pool k ứng viên chọn theo delta quan sát (eps=1/10),
  tổng delta quan sát của các bản sửa được nhận thổi phồng so với
  delta thật: k=4 là 2,7342 so 1,9984. Trên cảnh quan null (mọi delta
  thật = 0), xác suất ít nhất một ứng viên qua cổng strict là đúng
  `1-(1-eps)^k` (k=4, eps=1/10: 0,3439) với delta quan sát kỳ vọng
  khi được nhận bằng 1 trong khi thật bằng 0.
- **Validation-split chỉ giúp khi validation đến từ phân phối
  held-out**: cổng "train và validation cùng dương" với validation
  đồng thuận với *train* chỉ thu nhỏ quá trình — tỉ số held/train
  giữ nguyên exact như cổng train thuần, lift rơi 0,8140→0,6105
  (m=3). Validation đồng thuận với *held-out* nâng tỉ số đó và cắt
  P(âm) 0,0718→0,0232 với held lift 0,6919. Nguồn của tập validation
  quan trọng hơn việc có validation.
- **Tương tác module: chạm tối ưu train không giảm rủi ro held-out**:
  với tương tác cặp ±1 (m=3), proposer tham lam tới tối ưu train ở
  0,8828 vòng chạy (đều: 0,7122) nhưng P(lift âm) không giảm
  (0,0872 so 0,0871); bản sửa hai module tệ hơn cả hai mặt (tối ưu
  0,6548, P(âm)=0,1037) — nhảy xa qua cổng train dễ mang theo hại
  held-out hơn.
- **Dừng sớm rẻ hơn nhiều so với lift mất đi**: patience=2 (dừng sau
  2 lần bị cổng từ chối liên tiếp, trần 12 vòng) chi 3,5514 lượt
  đánh giá kỳ vọng lấy held lift 0,7406, so 12 lượt lấy 1,2104;
  patience=1 chi 1,7402 lấy 0,4626. Thang m=2→5 (R=2m): held lift
  tăng gần tuyến tính nhưng P(có module hại đang bật) tăng
  0,1138→0,2497 trong khi P(âm ròng) giảm 0,0728→0,0588.

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test
python3 benchmarks/run.py               # 10 bảng census/DP exact
```

## Giới hạn

Hiệu ứng module cộng tính (trừ bảng tương tác), ba mức -1/0/+1,
proposer chỉ lật module, cổng chỉ nhìn tổng điểm — mô hình đo *cấu
trúc* của vòng lặp cổng-train/lift-held-out, không ước lượng tỉ lệ
trên benchmark thật. Hướng v0.2: đọc toàn văn đối chiếu giao thức
vòng lặp và cách chấm gốc, hiệu ứng theo nhiệm vụ (cổng không-regression
từng nhiệm vụ), proposer học từ quỹ đạo (kỹ năng q tăng theo vòng),
chi phí sửa dị thể, nhiều miền với ma trận chuyển giao đầy đủ, chọn
mô hình tốt nhất trong nhiều vòng chạy độc lập theo điểm train.

## English summary

Exact (Fraction, no Monte Carlo) census/DP model of recursive
harness self-improvement under a training-score acceptance gate,
inspired by the RSIBench abstract (arXiv:2612.41450; abstract only,
not a reproduction). A harness is a bitmask of modules with train /
held-out effects in {-1,0,1} and agreement parameter rho. Findings:
expected held-out lift shrinks by the exact factor
`rho + (1-rho)/4` relative to train lift, yet P(negative lift) stays
positive (0.0693 at rho=1/2) entirely through runs that passed the
training gate; a single accepted revision is the riskiest outcome
(P(negative)=1/8); inheritance roughly doubles expected lift versus
a fixed-origin proposer; stronger proposers install more harmful
modules while reducing net-negative lift; noisy candidate pools show
a measurable winner's curse (spurious acceptance `1-(1-eps)^k` on a
null landscape); a validation split only helps when validation tasks
come from the held-out distribution, not when they merely agree with
training; reaching the training optimum under module interactions
does not reduce negative held-out lift.
