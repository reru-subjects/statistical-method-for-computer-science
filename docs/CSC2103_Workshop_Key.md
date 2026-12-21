# เฉลยใบงาน Workshop CSC2103 (สำหรับอาจารย์ผู้สอน)

> เอกสารนี้มีเฉลย ไม่ควรเผยแพร่ใน repository สาธารณะก่อนใช้ใบงาน

## สัปดาห์ที่ 1: สำรวจเวลาตอบสนองด้วย pandas (Descriptive Statistics Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. ค่าเฉลี่ย 30/5 = 6 · มัธยฐาน 6
2. ค่าเฉลี่ยเปลี่ยนเป็น 16 ส่วนมัธยฐานยังเป็น 6

**ข้อ 1** คำตอบ: `6.00`

```python
refresh = [2, 4, 4, 5, 7, 14]
ans1 = sum(refresh) / len(refresh)
```

**ข้อ 2** คำตอบ: `4.50`

```python
r = sorted(refresh)
ans2 = (r[2] + r[3]) / 2
```

**ข้อ 3** คำตอบ: `4.24`

```python
x = np.array(refresh)
sq = (x - x.mean()) ** 2
ans3 = (sq.sum() / (len(x) - 1)) ** 0.5
```

**ข้อ 4** คำตอบ: `10.25`

```python
s = pd.Series(refresh)
q1, q3 = s.quantile(0.25), s.quantile(0.75)
ans4 = q3 + 1.5 * (q3 - q1)
```

**ข้อ 5** คำตอบ: `2`

```python
load = pd.Series([1.1, 1.2, 1.2, 1.3, 1.4, 1.5, 1.6, 4.8, 0.1])
q1, q3 = load.quantile(0.25), load.quantile(0.75)
iqr = q3 - q1
out = load[(load < q1 - 1.5 * iqr) | (load > q3 + 1.5 * iqr)]
print(out.tolist())
ans5 = len(out)
```

**ข้อ M1** คำตอบ: `17.10`

```python
t = pd.Series([101, 104, 108, 109, 110, 113, 114, 118, 120, 123,
               124, 125, 130, 132, 138, 142, 149, 158, 174, 420])
print(t.describe().round(2))            # ดูสถิติสรุปทั้งชุด
ansM1 = t.mean() - t.median()
```

**ข้อ M2** คำตอบ: `125.89`

```python
t_no = t[t < 400]
print("SD:", round(t.std(), 2), "->", round(t_no.std(), 2))
ansM2 = t_no.mean()
```

**ข้อ M3** คำตอบ: `15.00`

```python
count, edges, _ = plt.hist(t, bins=8, edgecolor="white")
plt.xlabel("response time (ms)"); plt.ylabel("number of requests")
plt.show()
ansM3 = count[0]
```

**ข้อ M4** ควรรายงานมัธยฐาน 123.5 ms คู่กับ IQR เพราะค่าเฉลี่ย 140.6 ms ถูก 420 ดึงขึ้น ก่อนตัดสินใจควรดู log ของรายการนั้นว่าเป็นความผิดพลาดของการบันทึกหรือช้าจริง แล้วรายงานทั้งแบบรวมและไม่รวม

**คำถามท้ายการทดลอง**

1. NumPy หาร n ส่วน pandas หาร n − 1 ต้องใส่ ddof=1 ให้ NumPy
2. SD เปลี่ยนมากกว่า เพราะยกกำลังสองผลต่าง ค่าที่อยู่ไกลจึงมีน้ำหนักสูงมาก

## สัปดาห์ที่ 2: นับ คำนวณ และจำลองความน่าจะเป็น (Basic Probability Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. เลขคู่ {2,4,6} มากกว่า 4 {5,6} ซ้ำที่ 6 จึงได้ (3 + 2 − 1)/6 = 4/6 ≈ 0.667
2. 0.97

**ข้อ 1** คำตอบ: `0.1389`

```python
S = list(product(range(1, 7), repeat=2))
A = [s for s in S if s[0] + s[1] == 8]
ans1 = len(A) / len(S)
```

**ข้อ 2** คำตอบ: `0.3056`

```python
p_none = (5/6) * (5/6)        # ไม่ได้ 6 เลยทั้งสองลูก
ans2 = 1 - p_none
```

**ข้อ 3** คำตอบ: `0.79`

```python
n, a, g, both = 80, 45, 38, 20
ans3 = (a + g - both) / n
print("count =", a + g - both)
```

**ข้อ 4** คำตอบ: `495`

```python
ans4 = math.comb(12, 4)
```

**ข้อ 5** คำตอบ: `0.5`

```python
rng = np.random.default_rng(1)
heads = rng.integers(0, 2, size=(200_000, 3)).sum(axis=1)   # นับหัว (1) ในแต่ละแถว
ans5 = (heads >= 2).mean()
```

**ข้อ M1** คำตอบ: `0.3333`

```python
tb = pd.DataFrame({"slow": [3, 7], "fast": [2, 18]}, index=["error", "ok"])
tb["total"] = tb.sum(axis=1)
tb.loc["total"] = tb.sum(axis=0)
print(tb)
ansM1 = tb.loc["total", "slow"] / tb.loc["total", "total"]
```

**ข้อ M2** คำตอบ: `0.40`

```python
pe = tb.loc["error", "total"] / 30
ps = tb.loc["total", "slow"] / 30
pb = tb.loc["error", "slow"] / 30
ansM2 = pe + ps - pb
print("check by counting:", (3 + 2 + 7) / 30)
```

**ข้อ M3** คำตอบ: `0.60`

```python
ansM3 = 1 - ansM2
```

**ข้อ M4** เช่น “ใน 30 คำขอที่เก็บมา ถ้าหยิบมาหนึ่งรายการ มีโอกาส 40% ที่จะเจอปัญหาอย่างน้อยหนึ่งอย่าง และ 60% ที่ทำงานปกติและไม่ช้า”

**คำถามท้ายการทดลอง**

1. เพราะแต่ละแบบมีโอกาสไม่เท่ากัน เซิร์ฟเวอร์ปกติมีโอกาสทำงานมากกว่าล่ม
2. 83/80 = 1.04 เกิน 1 จึงผิดแน่นอน

## สัปดาห์ที่ 3: สัญญาณเตือนเชื่อได้แค่ไหน (Bayes Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. 15/20 = 0.75
2. 10/(10 + 90) = 0.10

**ข้อ 1** คำตอบ: `0.150`

```python
tb = pd.DataFrame({"error": [24, 9], "ok": [136, 81]}, index=["mobile", "desktop"])
ans1 = tb.loc["mobile", "error"] / tb.loc["mobile"].sum()
```

**ข้อ 2** คำตอบ: `0.727`

```python
ans2 = tb.loc["mobile", "error"] / tb["error"].sum()
```

**ข้อ 3** คำตอบ: `0.0115`

```python
N = tb.to_numpy().sum()
p_m = tb.loc["mobile"].sum() / N
p_e = tb["error"].sum() / N
p_both = tb.loc["mobile", "error"] / N
ans3 = p_both - p_m * p_e
```

**ข้อ 4** คำตอบ: `0.269`

```python
N = 100_000
bad = N * 0.03
good = N - bad
hit = bad * 0.95
false = good * 0.08
ans4 = hit / (hit + false)
```

**ข้อ 5** คำตอบ: `0.813`

```python
first = bayes(0.03, 0.95, 0.08)
ans5 = bayes(first, 0.95, 0.08)
```

**ข้อ M1** คำตอบ: `0.0640`

```python
p_alarm = 0.90 * 0.05 + 0.02 * 0.95
ansM1 = p_alarm
```

**ข้อ M2** คำตอบ: `0.703`

```python
ansM2 = 0.90 * 0.05 / p_alarm
```

**ข้อ M3** คำตอบ: `0.3125`

```python
ansM3 = bayes(0.01, 0.90, 0.02)
```

**ข้อ M4** เพราะอีเมลปกติมีมากขึ้น จำนวนเตือนผิดจึงมากเมื่อเทียบกับขยะจริง (จาก 70% เหลือ 31%) ควรย้ายไปโฟลเดอร์ให้ตรวจดู ไม่ลบทันที

**คำถามท้ายการทดลอง**

1. เพราะตัวหารเป็นคนละกลุ่ม คือผู้ใช้มือถือทั้งหมด กับ error ทั้งหมด
2. ไม่อิสระ เพราะอาจเตือนผิดกับไฟล์เดิมเหมือนกัน ความมั่นใจจริงจึงต่ำกว่าที่คำนวณ

## สัปดาห์ที่ 4: นับความล้มเหลวด้วยการแจกแจงไม่ต่อเนื่อง (Discrete Distribution Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. 0.8 × 0.8 = 0.64
2. 2, 3, 4

**ข้อ 1** คำตอบ: `1.10`

```python
x = np.array([0, 1, 2, 4])
p = np.array([0.4, 0.3, 0.2, 0.1])
ans1 = (x * p).sum()
```

**ข้อ 2** คำตอบ: `1.49`

```python
ans2 = (x**2 * p).sum() - ans1**2
```

**ข้อ 3** คำตอบ: `0.6634`

```python
ans3 = binom.pmf(0, 8, 0.05)
```

**ข้อ 4** คำตอบ: `0.1719`

```python
ans4 = binom.sf(6, 10, 0.5)
```

**ข้อ 5** คำตอบ: `0.1107`

```python
ans5 = poisson.sf(6, 4)
```

**ข้อ M1** คำตอบ: `0.1829`

```python
n, p = 10, 0.02
print("P(X=0) =", round(binom.pmf(0, n, p), 4), "| P(X=1) =", round(binom.pmf(1, n, p), 4))
ansM1 = 1 - binom.pmf(0, n, p)
```

**ข้อ M2** คำตอบ: `0.20`

```python
ansM2 = n * p
```

**ข้อ M3** คำตอบ: `0.174`

```python
rng = np.random.default_rng(2103)
X = rng.binomial(n, p, size=10_000)
ansM3 = (X >= 1).mean()
print("theory:", round(ansM1, 4))
```

**ข้อ M4** ต่างเพราะการสุ่ม ถ้าเพิ่มจำนวนรอบจะเข้าใกล้ขึ้น สถานการณ์ที่ไม่อิสระ เช่น ฐานข้อมูลหรือเครือข่ายล่ม ทำให้หลายคำขอล้มเหลวพร้อมกัน

**คำถามท้ายการทดลอง**

1. sf(k) คือมากกว่า k อย่างน้อย 7 จึงเท่ากับมากกว่า 6
2. เพราะมีโอกาสล้มเหลวได้ถึง 10 ครั้ง โอกาสสำเร็จทุกครั้งคือ 0.98¹⁰ ซึ่งลดลงเรื่อย ๆ

## สัปดาห์ที่ 5: พื้นที่ใต้เส้นโค้งและเปอร์เซ็นไทล์ (Continuous Distribution Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. 2 และ −1
2. น้อยกว่า 0.5 มาก (ประมาณ 0.023) เพราะ 90 อยู่ห่างไปทางขวา 2 SD

**ข้อ 1** คำตอบ: `0.80`

```python
ans1 = (68 - 60) / 10
```

**ข้อ 2** คำตอบ: `0.0668`

```python
ans2 = norm.sf(36, 30, 4)
```

**ข้อ 3** คำตอบ: `0.8186`

```python
ans3 = norm.cdf(38, 30, 4) - norm.cdf(26, 30, 4)
```

**ข้อ 4** คำตอบ: `35.13`

```python
ans4 = norm.ppf(0.90, 30, 4)
```

**ข้อ 5** คำตอบ: `0.1353`

```python
ans5 = expon.sf(6, scale=3)
```

**ข้อ M1** คำตอบ: `0.0478`

```python
mu, sd = 200, 30
print("z =", round((250 - mu) / sd, 3))
ansM1 = norm.sf(250, mu, sd)
```

**ข้อ M2** คำตอบ: `0.6827`

```python
ansM2 = norm.cdf(230, mu, sd) - norm.cdf(170, mu, sd)
```

**ข้อ M3** คำตอบ: `249.35`

```python
p95 = norm.ppf(0.95, mu, sd)
g = np.linspace(80, 320, 400)
plt.plot(g, norm.pdf(g, mu, sd))
plt.axvline(mu, linestyle="--", label="mean")
plt.axvline(p95, color="red", label="p95")
plt.xlabel("response time (ms)"); plt.legend(); plt.show()
ansM3 = p95
```

**ข้อ M4** เช่น “95% ของคำขอตอบกลับภายใน 250 ms” ต้องตรวจก่อนว่าข้อมูลจริงใกล้รูประฆัง ถ้าเบ้ขวาให้ใช้ควอนไทล์จากข้อมูลโดยตรง

**คำถามท้ายการทดลอง**

1. รู้ค่าแล้วถามโอกาสที่มากกว่าใช้ sf รู้โอกาสแล้วถามค่าใช้ ppf
2. เพราะตัวแปรต่อเนื่องมี P(X = ค่าเดียว) = 0

## สัปดาห์ที่ 6: ค่าเฉลี่ยแกว่งแค่ไหน (Sampling Distribution Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. 30/3 = 10
2. √n = 6 ดังนั้น n = 36

**ข้อ 1** คำตอบ: `5.00`

```python
ans1 = 45 / 81 ** 0.5
```

**ข้อ 2** คำตอบ: `225`

```python
ans2 = (45 / 3) ** 2
```

**ข้อ 3** คำตอบ: `0.0400`

```python
p_hat = 60 / 150
ans3 = (p_hat * (1 - p_hat) / 150) ** 0.5
```

**ข้อ 4** คำตอบ: `0.0668`

```python
se = 20 / 25**0.5
ans4 = norm.sf((106 - 100) / se)
```

**ข้อ 5** คำตอบ: `0.07`

```python
rng = np.random.default_rng(7)
data = rng.normal(100, 20, size=(50_000, 25))
xbar = data.mean(axis=1)
ans5 = (xbar > 106).mean()
```

**ข้อ M1** คำตอบ: `63.25`

```python
ansM1 = 200 / 10 ** 0.5
```

**ข้อ M2** คำตอบ: `20.00`

```python
ansM2 = 200 / 100 ** 0.5
```

**ข้อ M3** คำตอบ: `200`

```python
rng = np.random.default_rng(2103)
m10  = rng.exponential(scale=200, size=(1000, 10)).mean(axis=1)
m100 = rng.exponential(scale=200, size=(1000, 100)).mean(axis=1)
print("SD of means: n=10 ->", round(m10.std(ddof=1), 1), "| n=100 ->", round(m100.std(ddof=1), 1))
bins = np.linspace(0, 500, 41)
plt.hist(m10, bins=bins, alpha=0.6, label="n=10")
plt.hist(m100, bins=bins, alpha=0.6, label="n=100")
plt.xlabel("sample mean of waiting time"); plt.legend(); plt.show()
ansM3 = m100.mean()
```

**ข้อ M4** n มากขึ้นทำให้ค่าเฉลี่ยตัวอย่างเกาะกลุ่มใกล้ 200 มากขึ้น SD ลดจากราว 63 เหลือราว 20 ตัวอย่างความลำเอียง เช่น เก็บเฉพาะคำขอที่สำเร็จ หรือเฉพาะช่วงกลางคืน

**คำถามท้ายการทดลอง**

1. เฉลี่ยตามแถว ได้ค่าเฉลี่ยของแต่ละชุดตัวอย่าง ถ้าใช้ 0 จะเฉลี่ยตามคอลัมน์ ได้คนละความหมาย
2. โอกาสที่คำขอเพียงหนึ่งรายการเกิน 106

## สัปดาห์ที่ 7: สร้างและทดสอบช่วงความเชื่อมั่น (Confidence Interval Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. 4.2 และ 35.8 ถึง 44.2
2. กว้างขึ้น เพราะ t* ใหญ่ขึ้น

**ข้อ 1** คำตอบ: `1.000`

```python
x = np.array([12, 15, 11, 18, 14, 14])
ans1 = x.std(ddof=1) / len(x) ** 0.5
```

**ข้อ 2** คำตอบ: `2.571`

```python
ans2 = stats.t.ppf(0.975, df=5)
```

**ข้อ 3** คำตอบ: `16.57`

```python
ans3 = x.mean() + ans2 * ans1
print("lower:", round(x.mean() - ans2 * ans1, 2))
```

**ข้อ 4** คำตอบ: `0.056`

```python
p = 40 / 500
se = (p * (1 - p) / 500) ** 0.5
ans4 = p - 1.96 * se
```

**ข้อ 5** คำตอบ: `131`

```python
ans5 = math.ceil((1.96 * 35 / 6) ** 2)
```

**ข้อ M1** คำตอบ: `202.00`

```python
t = np.array([182, 190, 192, 195, 199, 201, 204, 205, 208, 211, 215, 222])
plt.boxplot(t); plt.ylabel("response time (ms)"); plt.show()
ansM1 = t.mean()
```

**ข้อ M2** คำตอบ: `14.35`

```python
n = len(t)
se = t.std(ddof=1) / n**0.5
lo95, hi95 = stats.t.interval(0.95, df=n - 1, loc=t.mean(), scale=se)
print(f"95% CI: {lo95:.2f} to {hi95:.2f}")
ansM2 = hi95 - lo95
```

**ข้อ M3** คำตอบ: `11.71`

```python
lo90, hi90 = stats.t.interval(0.90, df=n - 1, loc=t.mean(), scale=se)
print(f"90% CI: {lo90:.2f} to {hi90:.2f}")
ansM3 = hi90 - lo90
```

**ข้อ M4** เช่น “เรามั่นใจ 95% ว่าเวลาตอบสนองเฉลี่ยของระบบอยู่ระหว่างประมาณ 194.8 ถึง 209.2 ms” ถ้า n เป็น 48 (4 เท่า) SE ลดครึ่งหนึ่งและ t* ลดลงเล็กน้อย ช่วงจึงแคบลงมากกว่าครึ่งเล็กน้อย

**คำถามท้ายการทดลอง**

1. เหลือหาง 5% แบ่งสองข้าง ข้างละ 2.5% จุดบนจึงมีพื้นที่ซ้าย 97.5%
2. ช่วงนี้เป็นช่วงของค่าเฉลี่ย ไม่ใช่ของคำขอรายตัว

## สัปดาห์ที่ 9: ช้ากว่าเกณฑ์จริงหรือบังเอิญ (One-Sample t-Test Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. H₀: μ = 100, H₁: μ < 100
2. SE = 2, t = 2

**ข้อ 1** คำตอบ: `3.206`

```python
w = np.array([5.6, 4.9, 6.1, 5.8, 5.2, 6.4, 5.4])
se = w.std(ddof=1) / len(w) ** 0.5
ans1 = (w.mean() - 5) / se
```

**ข้อ 2** คำตอบ: `0.0185`

```python
ans2 = 2 * stats.t.sf(abs(ans1), df=6)
```

**ข้อ 3** คำตอบ: `0.0185`

```python
ans3 = stats.ttest_1samp(w, 5).pvalue
```

**ข้อ 4** คำตอบ: `0.0092`

```python
ans4 = stats.ttest_1samp(w, 5, alternative="greater").pvalue
```

**ข้อ 5** คำตอบ: `0.05`

```python
rng = np.random.default_rng(11)
sim = rng.normal(5, 0.5, size=(20_000, 7))       # ค่าเฉลี่ยจริงคือ 5
p = stats.ttest_1samp(sim, 5, axis=1).pvalue
ans5 = (p <= 0.05).mean()
```

**ข้อ M1** คำตอบ: `7.33`

```python
t_ms = np.array([188, 197, 200, 201, 205, 206, 208, 211, 212, 215, 221, 224])
ansM1 = t_ms.mean() - 200
```

**ข้อ M2** คำตอบ: `2.495`

```python
n = len(t_ms)
ansM2 = ansM1 / (t_ms.std(ddof=1) / n**0.5)
print("df =", n - 1)
```

**ข้อ M3** คำตอบ: `0.0149`

```python
ansM3 = stats.ttest_1samp(t_ms, 200, alternative="greater").pvalue
```

**ข้อ M4** ค่าเฉลี่ยประมาณ 207.3 ms สูงกว่าเกณฑ์ 7.3 ms ค่า p ประมาณ 0.015 จึงปฏิเสธ H₀ ที่ α = 0.05 มีหลักฐานว่าเวลาเฉลี่ยสูงกว่าเกณฑ์ แต่ที่ α = 0.01 ไม่ปฏิเสธ H₀ เพราะ 0.015 > 0.01

**คำถามท้ายการทดลอง**

1. ด้านเดียวเป็นครึ่งหนึ่งของสองด้าน เพราะค่า t อยู่ทิศเดียวกับ H₁
2. ถ้า H₀ จริง เราจะปฏิเสธผิดประมาณ 5% ของครั้ง คือความผิดพลาดแบบที่ 1

## สัปดาห์ที่ 10: ก่อน–หลังและคนละกลุ่ม (Two-Group Comparison Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. paired t-test เพราะเป็นคนเดิม
2. 6 และ 2 เป็นบวก แปลว่าหลังน้อยลง

**ข้อ 1** คำตอบ: `1.60`

```python
before = np.array([12.0, 8.5, 15.2, 9.8, 11.5])
after  = np.array([10.1, 7.9, 12.6, 8.8, 9.6])
d = before - after
ans1 = d.mean()
```

**ข้อ 2** คำตอบ: `4.49`

```python
ans2 = ans1 / (d.std(ddof=1) / len(d)**0.5)
```

**ข้อ 3** คำตอบ: `0.011`

```python
ans3 = stats.ttest_rel(before, after).pvalue
```

**ข้อ 4** คำตอบ: `0.023`

```python
room1 = [14, 17, 12, 16, 15, 18, 13]
room2 = [11, 13, 10, 15, 12, 9, 14]
ans4 = stats.ttest_ind(room1, room2, equal_var=False).pvalue
```

**ข้อ 5** คำตอบ: `4.511`

```python
obs = np.array([[40, 60], [55, 45]])
row, col = obs.sum(axis=1), obs.sum(axis=0)
exp = np.outer(row, col) / obs.sum()            # outer = คูณทุกคู่แถว x คอลัมน์
ans5 = ((obs - exp)**2 / exp).sum()
print("p =", round(stats.chi2.sf(ans5, df=1), 4))
```

**ข้อ M1** คำตอบ: `4.25`

```python
b = np.array([215, 206, 224, 231, 219, 210, 228, 216])
a = np.array([211, 207, 218, 223, 217, 204, 219, 216])
d = b - a
plt.bar(range(1, 9), d); plt.axhline(0, color="black")
plt.xlabel("machine"); plt.ylabel("before - after (ms)"); plt.show()
ansM1 = d.mean()
```

**ข้อ M2** คำตอบ: `0.0133`

```python
r = stats.ttest_rel(b, a)
ci = r.confidence_interval()
print(f"95% CI: {ci.low:.2f} to {ci.high:.2f} ms")
ansM2 = r.pvalue
```

**ข้อ M3** คำตอบ: `0.2857`

```python
ansM3 = stats.ttest_ind(b, a, equal_var=False).pvalue
```

**ข้อ M4** หลังอัปเดตเวลาลดลงเฉลี่ย 4.25 ms ต่อเครื่อง มีหลักฐานว่าลดลงจริง (p ≈ 0.013) ส่วน M3 ไม่มีนัยสำคัญเพราะความต่างระหว่างเครื่องเข้าไปปนในความแกว่ง ทำให้มองไม่เห็นผลของการอัปเดต ต้องใช้วิธีคู่เพราะเป็นเครื่องเดิม

**คำถามท้ายการทดลอง**

1. ttest_rel เปลี่ยนเพราะคู่ผิด ส่วน ttest_ind ไม่เปลี่ยนเพราะไม่สนใจคู่
2. ต้องระวัง ควรวัดภายใต้ภาระงานเท่ากันหรือมีเครื่องควบคุม เพราะอาจมีปัจจัยอื่นเปลี่ยนพร้อมกัน

## สัปดาห์ที่ 11: ลากเส้นทำนายเวลา (Simple Linear Regression Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. 19 และ −1
2. บาทต่อชั่วโมง

**ข้อ 1** คำตอบ: `0.270`

```python
tabs = np.array([2, 5, 8, 11, 14])
ram  = np.array([1.9, 2.8, 3.4, 4.5, 5.1])
dx, dy = tabs - tabs.mean(), ram - ram.mean()
ans1 = (dx * dy).sum() / (dx**2).sum()
```

**ข้อ 2** คำตอบ: `1.380`

```python
ans2 = ram.mean() - ans1 * tabs.mean()
```

**ข้อ 3** คำตอบ: `4.08`

```python
ans3 = ans2 + ans1 * 10
```

**ข้อ 4** คำตอบ: `0.15`

```python
pred = ans2 + ans1 * tabs
resid = ram - pred
print(resid.round(3))
ans4 = np.abs(resid).max()
```

**ข้อ 5** คำตอบ: `outside`

```python
def in_range(x):
    if tabs.min() <= x <= tabs.max():
        return "ok"
    return "outside"
print("10 tabs:", in_range(10))
ans5 = in_range(40)
```

**ข้อ M1** คำตอบ: `0.195`

```python
size = np.array([2, 4, 6, 8, 10, 12, 14, 16])
sec  = np.array([0.9, 1.1, 1.7, 1.8, 2.5, 2.7, 3.0, 3.7])
m = linregress(size, sec)
plt.scatter(size, sec); plt.plot(size, m.intercept + m.slope * size)
plt.xlabel("file size (MB)"); plt.ylabel("upload time (s)"); plt.show()
print(f"time = {m.intercept:.3f} + {m.slope:.3f} * size")
ansM1 = m.slope
```

**ข้อ M2** คำตอบ: `2.175`

```python
ansM2 = m.intercept + m.slope * 9
```

**ข้อ M3** คำตอบ: `0.16`

```python
ansM3 = 3.7 - (m.intercept + m.slope * 16)
```

**ข้อ M4** ไฟล์ใหญ่ขึ้น 1 MB สัมพันธ์กับเวลาอัปโหลดเพิ่มเฉลี่ยราว 0.20 วินาที 50 MB อยู่นอกช่วง 2–16 MB มาก ความเร็วเครือข่ายหรือวิธีแบ่งไฟล์อาจเปลี่ยนไป

**คำถามท้ายการทดลอง**

1. ขนาดไฟล์ (MB) ที่เปลี่ยนต่อเวลา 1 วินาที เป็นคนละคำถาม
2. เพราะข้อมูลที่โค้งหรือมีค่าโดดอาจให้ค่า r ที่ทำให้เข้าใจผิด

## สัปดาห์ที่ 12: แบบจำลองนี้ดีจริงหรือเปล่า (Model Evaluation Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. MAE = 2, RMSE = √(18/3) = √6 ≈ 2.45
2. 6

**ข้อ 1** คำตอบ: `3.00`

```python
y    = np.array([30, 45, 52, 60, 75])
pred = np.array([33, 43, 55, 58, 70])
e = y - pred
ans1 = np.abs(e).mean()
```

**ข้อ 2** คำตอบ: `3.19`

```python
ans2 = ((e**2).mean()) ** 0.5
```

**ข้อ 3** คำตอบ: `0.955`

```python
ans3 = 1 - (e**2).sum() / ((y - y.mean())**2).sum()
```

**ข้อ 4** คำตอบ: `7.00`

```python
ytr = np.array([20, 24, 31, 37, 43])
yte = np.array([26, 40])
base = np.full(len(yte), ytr.mean())
ans4 = mean_absolute_error(yte, base)
```

**ข้อ 5** คำตอบ: `2.19`

```python
rng = np.random.default_rng(3)
x = rng.uniform(0, 10, 50)
y2 = 2 + 0.5 * x**2 + rng.normal(0, 2, 50)
cv = KFold(5, shuffle=True, random_state=1)
def cv_rmse(X):
    return -cross_val_score(LinearRegression(), X, y2, cv=cv, scoring="neg_root_mean_squared_error").mean()
line  = cv_rmse(x.reshape(-1, 1))
curve = cv_rmse(np.column_stack([x, x**2]))
print("line:", round(line, 2), "| curve:", round(curve, 2))
ans5 = min(line, curve)
```

**ข้อ M1** คำตอบ: `0.165`

```python
Xtr = np.array([2, 4, 6, 8, 10, 12, 14, 16]).reshape(-1, 1)
ytr = np.array([0.9, 1.1, 1.7, 1.8, 2.5, 2.7, 3.0, 3.7])
Xte = np.array([3, 7, 11, 15]).reshape(-1, 1)
yte = np.array([1.2, 1.6, 2.8, 3.3])
model = LinearRegression().fit(Xtr, ytr)
pred = model.predict(Xte)
print("predictions:", pred.round(3), "| RMSE:", round(mean_squared_error(yte, pred)**0.5, 3))
ansM1 = mean_absolute_error(yte, pred)
```

**ข้อ M2** คำตอบ: `0.825`

```python
base = np.full(len(yte), ytr.mean())
print("baseline RMSE:", round(mean_squared_error(yte, base)**0.5, 3))
ansM2 = mean_absolute_error(yte, base)
```

**ข้อ M3** คำตอบ: `0.23`

```python
res = yte - pred
plt.scatter(pred, res); plt.axhline(0, color="black")
plt.xlabel("predicted time (s)"); plt.ylabel("residual (s)"); plt.show()
ansM3 = np.abs(res).max()
```

**ข้อ M4** แบบจำลองพลาดเฉลี่ยราว 0.17 วินาที เทียบกับ baseline ราว 0.83 วินาที แต่ 4 รายการน้อยมาก เปลี่ยนรายการเดียวผลก็เปลี่ยน และครอบคลุมแค่ช่วง 3–15 MB ควรเก็บเพิ่มหรือใช้ cross-validation

**คำถามท้ายการทดลอง**

1. เพราะ RMSE ยกกำลังสองก่อนเฉลี่ย จึงให้น้ำหนักกับการพลาดครั้งใหญ่ (5) มากกว่า
2. เป็นข้อมูลรั่ว เพราะในสถานการณ์จริงเรายังไม่รู้ค่าของชุดทดสอบ

## สัปดาห์ที่ 13: สร้างตัวกรองสแปม (Naive Bayes Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. 3/10 = 0.30
2. 0.03/0.04 = 0.75

**ข้อ 1** คำตอบ: `9`

```python
spam = ["big sale today", "sale code free"]
ham  = ["lab report today", "read the report"]
cs = Counter(" ".join(spam).split())
ch = Counter(" ".join(ham).split())
ans1 = len(set(cs) | set(ch))
```

**ข้อ 2** คำตอบ: `0.2000`

```python
ans2 = (cs["sale"] + 1) / (sum(cs.values()) + ans1)
```

**ข้อ 3** คำตอบ: `0.0667`

```python
ans3 = (ch["sale"] + 1) / (sum(ch.values()) + ans1)
```

**ข้อ 4** คำตอบ: `0.750`

```python
def p(w, c): return (c[w] + 1) / (sum(c.values()) + ans1)
s = 0.5 * p("sale", cs) * p("today", cs)
h = 0.5 * p("sale", ch) * p("today", ch)
ans4 = s / (s + h)
```

**ข้อ 5** คำตอบ: `0.800`

```python
TN, FP, FN, TP = 40, 4, 6, 24
print("accuracy :", round((TP + TN) / (TP + TN + FP + FN), 3))
print("precision:", round(TP / (TP + FP), 3))
ans5 = TP / (TP + FN)
```

**ข้อ M1** คำตอบ: `6`

```python
Xtr = ["free prize", "claim reward", "win cash", "free offer",
       "team meeting", "project update", "class schedule", "send report"]
ytr = ["spam"] * 4 + ["normal"] * 4
Xte = ["free cash", "claim prize", "free class", "team update", "project meeting", "class report"]
yte = ["spam"] * 3 + ["normal"] * 3
nb = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1))
nb.fit(Xtr, ytr)                       # ฝึกจากชุดฝึกเท่านั้น
pred = nb.predict(Xte)
print(pd.DataFrame({"message": Xte, "actual": yte, "predicted": pred}).to_string(index=False))
ansM1 = (pred == np.array(yte)).sum()
```

**ข้อ M2** คำตอบ: `3`

```python
cm = confusion_matrix(yte, pred, labels=["normal", "spam"])
print(cm)
ansM2 = cm[1, 1]                             # แถวจริง spam, คอลัมน์ทำนาย spam
```

**ข้อ M3** คำตอบ: `0.600`

```python
prob = nb.predict_proba(["free class"])[0]
print(dict(zip(nb.classes_.tolist(), prob.round(3).tolist())))
ansM3 = prob[1]
```

**ข้อ M4** free พบในสแปม 2 ครั้งจึงดึงไปสแปม class พบในปกติ 1 ครั้งจึงดึงกลับ ผลเป็น 0.6 ข้อจำกัดคือฝึกเพียง 8 ข้อความ ทดสอบ 6 ข้อความ คำซ้ำกันมากและเป็นข้อความแต่งขึ้น ผลถูกทั้งหมดจึงไม่ได้แปลว่าจะดีกับข้อความจริง

**คำถามท้ายการทดลอง**

1. คะแนนคลาสนั้นเกือบเป็น 0 ทำให้คำเดียวตัดสินทั้งข้อความ
2. precision เพราะต้องลด FP (อีเมลดีที่ถูกกัก)

## สัปดาห์ที่ 14: ตามรอยสถานะซ่อนด้วย Viterbi (Hidden Markov Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. 0.30
2. 2⁵ = 32

**ข้อ 1** คำตอบ: `0.240`

```python
obs = [1, 1, 0]
v1 = pi * B[:, obs[0]]
print(v1)
ans1 = v1[1]                                   # 0 = R, 1 = S
```

**ข้อ 2** คำตอบ: `0.0960`

```python
c2 = v1.reshape(-1, 1) * A
b2 = c2.argmax(axis=0)
v2 = c2.max(axis=0) * B[:, obs[1]]
print(v2, "from", b2)
ans2 = v2[1]
```

**ข้อ 3** คำตอบ: `0.03360`

```python
c3 = v2.reshape(-1, 1) * A
b3 = c3.argmax(axis=0)
v3 = c3.max(axis=0) * B[:, obs[2]]
print(v3, "from", b3)
ans3 = v3.max()
```

**ข้อ 4** คำตอบ: `ssr`

```python
s3 = v3.argmax()
s2 = b3[s3]
s1 = b2[s2]
ans4 = states[s1] + states[s2] + states[s3]
```

**ข้อ 5** คำตอบ: `0.1102`

```python
f = pi * B[:, 1]
f = (f @ A) * B[:, 1]
f = (f @ A) * B[:, 0]
ans5 = f.sum()
```

**ข้อ M1** คำตอบ: `0.0806`

```python
st = ["N", "H"]
pi = np.array([0.8, 0.2])
A = np.array([[0.75, 0.25], [0.30, 0.70]])
B = np.array([[0.90, 0.10], [0.20, 0.80]])
obs = [0, 1, 1]
def viterbi(obs):
    v, back, table = pi * B[:, obs[0]], [], []
    table.append(v)
    for o in obs[1:]:
        cand = v.reshape(-1, 1) * A
        back.append(cand.argmax(axis=0))
        v = cand.max(axis=0) * B[:, o]
        table.append(v)
    path = [v.argmax()]
    for b in reversed(back):
        path.insert(0, b[path[0]])
    return "".join(st[i] for i in path), v.max(), pd.DataFrame(table, columns=st)
path, best, table = viterbi(obs)
print(table)
ansM1 = best
```

**ข้อ M2** คำตอบ: `nhh`

```python
ansM2 = path
```

**ข้อ M3** คำตอบ: `0.1134`

```python
total = 0
for q in product([0, 1], repeat=3):
    s = pi[q[0]] * B[q[0], obs[0]]
    for t in (1, 2):
        s *= A[q[t-1], q[t]] * B[q[t], obs[t]]
    print("".join(st[i] for i in q), round(s, 6))
    total += s
ansM3 = total
```

**ข้อ M4** เริ่มจากปกติ แล้วน่าจะเข้าสู่โหลดสูงตั้งแต่ช่วงที่สอง เป็นการอนุมานจากสัญญาณและพารามิเตอร์ที่กำหนด ยังมีเส้นทางอื่นที่เป็นไปได้ จึงควรตรวจกับ CPU หรือ log เพิ่ม

**คำถามท้ายการทดลอง**

1. ได้ forward คือโอกาสเห็นลำดับสัญญาณรวมทุกเส้นทาง
2. เพราะช่องสูงสุดของแต่ละวันอาจไม่ได้เชื่อมกันเป็นเส้นทางเดียวกันที่ดีที่สุด

## สัปดาห์ที่ 15: วิเคราะห์ครบวงจรจากข้อมูลสกปรก (Integrated Analysis Lab)

**ขั้นที่ 1 คิดด้วยมือ**

1. 230 น่าจะพิมพ์ผิดจาก 23.0 ต้องตรวจที่มา
2. Welch’s t-test เพราะเป็นกลุ่มอิสระ

**ข้อ 1** คำตอบ: `2`

```python
csv = """user,mode,sec
1,old,31
2,old,28
3,old,35
4,old,
5,old,30
6,old,33
7,new,25
8,new,27
9,new,0.4
10,new,24
11,new,
12,new,26
12,new,26
"""
raw = pd.read_csv(io.StringIO(csv))
print(raw.describe().round(2))
ans1 = raw["sec"].isna().sum()
```

**ข้อ 2** คำตอบ: `24`

```python
d = raw.drop_duplicates().copy()
is_min = d["sec"] < 1
d.loc[is_min, "sec"] = d.loc[is_min, "sec"] * 60
ans2 = d.loc[d["user"] == 9, "sec"].iloc[0]
```

**ข้อ 3** คำตอบ: `10`

```python
d = d.dropna(subset=["sec"])
ans3 = len(d)
```

**ข้อ 4** คำตอบ: `6.20`

```python
g = d.groupby("mode")["sec"].mean()
print(g)
ans4 = g["old"] - g["new"]
```

**ข้อ 5** คำตอบ: `0.0040`

```python
old = d.loc[d["mode"] == "old", "sec"]
new = d.loc[d["mode"] == "new", "sec"]
r = stats.ttest_ind(old, new, equal_var=False)
ci = r.confidence_interval()
print(f"95% CI: {ci.low:.2f} to {ci.high:.2f} s")
ans5 = r.pvalue
```

**ข้อ M1** คำตอบ: `38`

```python
rng = np.random.default_rng(2103)
u = rng.integers(10, 200, 40)
data = pd.DataFrame({"req": range(40), "users": u, "ms": (80 + 0.9 * u + rng.normal(0, 15, 40)).round(0)})
data.loc[[3, 17], "ms"] = np.nan
data = pd.concat([data, data.iloc[[5, 6, 7]]], ignore_index=True)
print("before:", len(data), "| missing:", data["ms"].isna().sum(), "| duplicates:", data.duplicated().sum())
clean = data.drop_duplicates().dropna()
ansM1 = len(clean)
```

**ข้อ M2** คำตอบ: `0.869`

```python
m = stats.linregress(clean["users"], clean["ms"])
plt.scatter(clean["users"], clean["ms"])
xs = np.array([clean["users"].min(), clean["users"].max()])
plt.plot(xs, m.intercept + m.slope * xs, color="red")
plt.xlabel("concurrent users"); plt.ylabel("response time (ms)"); plt.show()
ansM2 = m.slope
```

**ข้อ M3** คำตอบ: `0.768`

```python
tstar = stats.t.ppf(0.975, df=len(clean) - 2)     # ถดถอยอย่างง่ายใช้ df = n - 2
lo, hi = m.slope - tstar * m.stderr, m.slope + tstar * m.stderr
print(f"95% CI of slope: {lo:.3f} to {hi:.3f} ms per user")
ansM3 = lo
```

**ข้อ M4** ต้องมี: จาก 43 แถว ตัดซ้ำ 3 ตัดค่าว่าง 2 เหลือ 38 · ผู้ใช้เพิ่ม 1 คนสัมพันธ์กับเวลาเพิ่มเฉลี่ยราว 0.9 ms พร้อมช่วง 95% จากโค้ด · ข้อจำกัด เช่น เป็นข้อมูลจำลอง ใช้ได้ในช่วงผู้ใช้ 10–199 คน และไม่ได้พิสูจน์สาเหตุ

**คำถามท้ายการทดลอง**

1. ต่ำเกินจริง ทำให้ผลต่างดูใหญ่เกินจริง
2. มีข้อมูลหรือวิธีสร้างข้อมูล กำหนด seed โค้ดเรียงลำดับ และใช้ไลบรารีรุ่นใกล้เคียงกัน
