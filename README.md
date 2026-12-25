# پیش‌بینی بدون طیف همبندی جبری گراف ($\lambda_2$)

پروژه‌ی درس نظریه گراف و یادگیری ماشین برای تخمین **همبندی جبری** (مقدار ویژه‌ی فیدلر $\lambda_2$ از ماتریس لاپلاسین ترکیبیاتی $L = D - A$) روی گراف‌های ساده، بدون جهت، بدون وزن و همبند — **بدون استفاده از هیچ ویژگی طیفی در زمان پیش‌بینی**.

- **رویکرد ۱ (اصلی):** یادگیری ماشین جدولی (`DummyMean`، `Ridge`، `RandomForest`، `XGBoost`، `MLP`) روی ۳۹ **ویژگی سریع غیرطیفی** (توجه: الگوریتم Louvain، ضرب ماتریس تُنُک $A \cdot A$ و بینیت یالی نمونه‌ای پیچیدگی دقیقاً خطی ندارند).
- **رویکرد ۲ (مقایسه‌ای روی GPU):** شبکه‌ی عصبی گراف (`GIN + Virtual Node + Global Mean/Max Pooling`) روی دقیقاً همان تقسیم‌های `train`، `val`، `test` و `test_large` با ۵ ویژگی رأسی غیرطیفی (فعلاً نتایج ۱ بذر `seed=42` در `results/` ثبت شده و اسکریپت/نوتبوک ۵ بذری + ablation `is_articulation` آماده اجرا روی Colab است).
- **تکرارپذیری:** بذر پیش‌فرض `SEED = 42` (ارزیابی ۵ بذر مدل با `42..46` و ۵ تقسیم تصادفی طبقه‌ای با `101..505`).

> **خلاصه‌ی صادقانه‌ی مزیت و محدودیت:** مزیت اصلی این پروژه **دقت بالا در برابر کران‌های کلاسیک** و **تفسیرپذیری ساختاری** است، نه سرعت بیشتر نسبت به حل‌گرهای دقیق تُنُک. در بنچمارک منصفانه (`eval_speedup_fair.py`, `n=300..5000`, `reps=5`)، خط لوله‌ی ML با ویژگی‌های NetworkX بین **`3.0×` تا `140.6×` کندتر** از سریع‌ترین حل‌گر دقیق تأییدشده است (در `0/35` حالت ML سریع‌تر بود).

---

## خلاصه‌ی نتایج کلیدی (مجموعه `test`، 945 گراف — میانگین ± انحراف ۵ بذر)

> این جدول به‌صورت خودکار توسط `make_readme_table.py` از `results/step3_nonml_baselines_overall.csv`، `results/step4_target_comparison.csv` و `results/step5_multiseed_summary.csv` تولید شده و بهترین مقدار هر ستون خودکار بولد شده است (کمینه برای `MAE/RMSE/MAPE/MdAPE/log_rmse` و بیشینه برای `R²/Spearman`).

| مدل / خط مبنا | هدف | MAE | RMSE | $R^2$ | MAPE (%) | MdAPE (%) | Spearman | `log_rmse` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| کران بالای فیدلر $\frac{n}{n-1}\delta$ | — | 2.7692 | 3.9557 | 0.4221 | 9,685.12% | 454.48% | 0.8080 | 3.0506 |
| کران پایین موهار $\frac{4}{n \cdot \widehat{\text{diam}}}$ | — | 2.2658 | 5.6721 | -0.1883 | 89.63% | 98.33% | 0.7480 | 4.1776 |
| `DummyMean` (با برش کران، ۱ بذر) | `raw` | 2.2231 | 5.0938 | 0.0416 | 9,414.90% | 233.51% | 0.7647 | 2.9590 |
| `Ridge` (با برش کران، ۵ بذر) | `log_lambda2` | 0.3741 ± 0.0000 | 0.8001 ± 0.0000 | 0.9764 ± 0.0000 | 28.20% ± 0.00% | 19.90% ± 0.00% | 0.9894 ± 0.0000 | 0.3529 ± 0.0000 |
| `RandomForest` (با برش کران، ۵ بذر) | `log_lambda2` | 0.1171 ± 0.0018 | 0.2773 ± 0.0107 | 0.9972 ± 0.0002 | 10.87% ± 0.06% | **6.68% ± 0.07%** | 0.9977 ± 0.0000 | 0.1556 ± 0.0011 |
| `XGBoost` (با برش کران، ۵ بذر) | `log_lambda2` | 0.1294 ± 0.0061 | 0.3216 ± 0.0563 | 0.9961 ± 0.0014 | 10.64% ± 0.10% | 6.74% ± 0.19% | 0.9978 ± 0.0001 | 0.1507 ± 0.0014 |
| `MLP` (با برش کران، ۵ بذر) | `log_lambda2` | 0.1391 ± 0.0210 | 0.3653 ± 0.1467 | 0.9944 ± 0.0050 | **10.19% ± 0.37%** | 6.78% ± 0.26% | **0.9980 ± 0.0002** | **0.1460 ± 0.0070** |
| `RandomForest` (با برش کران، ۵ بذر) | `ratio_delta` | 0.1208 ± 0.0008 | 0.2368 ± 0.0035 | 0.9979 ± 0.0001 | 17.19% ± 0.12% | 7.99% ± 0.14% | 0.9960 ± 0.0000 | 0.2363 ± 0.0014 |
| `XGBoost` (با برش کران، ۵ بذر) | `ratio_delta` | **0.1099 ± 0.0012** | **0.2267 ± 0.0069** | **0.9981 ± 0.0001** | 15.57% ± 0.43% | 7.68% ± 0.13% | 0.9967 ± 0.0001 | 0.2299 ± 0.0032 |

- هیچ مدل واحدی در همه‌ی معیارها بهترین نیست: **`XGBoost (ratio_delta)`** در `MAE` (`0.1099`)، `RMSE` (`0.2267`) و $R^2$ (`0.9981`) اول است؛ **`MLP (log_lambda2)`** در `MAPE` (`10.19%`)، `Spearman` (`0.9980`) و `log_rmse` (`0.1460`) اول است؛ و در میان مدل‌های `log_lambda2`، **`RandomForest`** در `MAE` (`0.1171`)، `RMSE` (`0.2773`)، $R^2$ (`0.9972`) و `MdAPE` (`6.68%`) از `MLP` و `XGBoost` بهتر است.
- روی **۱۰ شبکه‌ی واقعی** (`n=10`، مقدماتی): `MLP` به `MAPE = 17.14%` (CI95: `10.29%–26.30%`) و `XGBoost` به `MAPE = 21.84%` (CI95: `13.82%–30.79%`؛ بازه‌ی خطا از `NetScience_LCC` با `2.12%` تا `C_elegans_Neural` با `48.09%`) می‌رسند.
- نتیجه‌ی تک‌بذری `GIN + Virtual Node` (`seed=42`, فقط `test`): `MAPE = 14.72%`، `log_rmse = 0.2048` (زمان GPU `0.157 ms/graph` فقط forward pass بدون استخراج ویژگی رأسی).
- برای تحلیل کامل شامل `test_large` به تفکیک خانواده، `LOFO` کامل، پایداری ۵ تقسیم، بنچمارک منصفانه‌ی سرعت، تشخیص واقعی `Lollipop`/Louvain، `SHAP` در برابر `ablation` ۵ بذری و مقایسه‌ی جزئی `GNN` به [REPORT.md](REPORT.md) و [CHANGELOG_REVIEW.md](CHANGELOG_REVIEW.md) مراجعه کنید.

---

## مبدأ، ارجاع و مجوز ۱۰ شبکه‌ی واقعی

| شبکه | منبع فایل | حوزه | ارجاع اصلی | مجوز / شرط استفاده |
| --- | --- | --- | --- | --- |
| `Florentine_Families` | NetworkX built-in (`nx.florentine_families_graph`) | `social` | Breiger & Pattison (1986), *Social Networks* 8(3), 215–256 (Padgett & Ansell 1993) | BSD-3-Clause (bundled in NetworkX) |
| `Davis_Southern_Women` | NetworkX built-in (`nx.davis_southern_women_graph`) | `bipartite_social` | Davis, Gardner & Gardner (1941), *Deep South*, Univ. of Chicago Press | BSD-3-Clause (bundled in NetworkX) |
| `Karate_Club` | NetworkX built-in (`nx.karate_club_graph`) | `social` | Zachary (1977), *J. Anthropological Research* 33(4), 452–473 | BSD-3-Clause (bundled in NetworkX) |
| `Les_Miserables` | NetworkX built-in (`nx.les_miserables_graph`) | `cooccurrence` | Knuth (1993), *The Stanford GraphBase*, ACM Press, pp. 74–87 | BSD-3-Clause (bundled in NetworkX) |
| `Football` | `data/real_graphs/football.gml` (Newman repo) | `sports_league` | Girvan & Newman (2002), *PNAS* 99(12), 7821–7826 | Free for academic/scientific use; cite original paper (Newman network data) |
| `Dolphins` | `data/real_graphs/dolphins.gml` (Newman repo) | `animal_social` | Lusseau et al. (2003), *Behavioral Ecology and Sociobiology* 54, 396–405 | Free for academic/scientific use; cite original paper (Newman network data) |
| `Political_Books` | `data/real_graphs/polbooks.gml` (Newman repo) | `copurchasing` | V. Krebs (unpublished); Adamic & Glance (2005), *LinkKDD* | Free for academic/scientific use; cite original source (Newman network data) |
| `Adjnoun` | `data/real_graphs/adjnoun.gml` (Newman repo) | `linguistic` | Newman (2006), *Phys. Rev. E* 74, 036104 | Free for academic/scientific use; cite original paper (Newman network data) |
| `C_elegans_Neural` | `data/real_graphs/celegansneural.gml` (Newman repo) | `biological` | White et al. (1986), *Phil. Trans. R. Soc. B* 314; Watts & Strogatz (1998), *Nature* 393 | Free for academic/scientific use; cite original papers (Newman network data) |
| `NetScience_LCC` | `data/real_graphs/netscience.gml` (Newman repo) | `collaboration` | Newman (2006), *Phys. Rev. E* 74, 036104 | Free for academic/scientific use; cite original paper (Newman network data) |

> داده‌های `.gml` از مخزن داده‌های شبکه‌ی M. E. J. Newman (University of Michigan) هستند که برای استفاده‌ی علمی/آکادمیک با ذکر مرجع اصلی آزادانه در دسترس‌اند.

---

## ساختار مخزن کد

```text
.
├── src/
│   ├── spectral.py             # پاک‌سازی گراف (LCC) و محاسبه‌ی دقیق lambda2 (eigvalsh / eigsh / tracemin_lu)
│   ├── families.py             # تولیدکننده‌ی ۹ خانواده‌ی متنوع گراف
│   ├── features.py             # استخراج ۳۹ ویژگی سریع غیرطیفی + ۵ ویژگی رأسی GNN و هش 1-WL
│   ├── gnn_utils.py            # کمک‌توابع خالص numpy/pandas برای حذف ویژگی رأسی و تجمیع ۵ بذری GNN
│   ├── metrics.py              # معیارهای ارزیابی یکپارچه (MAE, RMSE, R2, MAPE, MdAPE, Spearman, log_rmse)
│   ├── bounds.py               # کران‌های کلاسیک نظریه گراف و پس‌پردازش Bound Clipping
│   └── models.py               # آموزش مدل‌های جدولی، تبدیل هدف و محافظ جلوگیری از نشت داده
├── tests/                      # 28 تست واحد (`Ran 28 tests in 11.838s, OK`)
├── build_dataset.py            # ساخت همگام data/features.csv و data/graphs_gnn.pkl (حذف تکراری‌های WL-معادل)
├── eda_baselines.py            # تحلیل اکتشافی و خط مبناهای غیرML
├── train_tabular.py            # تنظیم، آموزش، تبدیل هدف و پس‌پردازش ۵ مدل جدولی (XGBoost سقف n_estimators=3000)
├── eval_multidim.py            # ارزیابی ۵ بذر، تفکیک خانواده، LOFO و ۱۰ گراف واقعی
├── eval_extra_tables.py        # جدول ۵ بذری test/test_large به تفکیک خانواده + CI بوت‌استرپ شبکه‌های واقعی
├── eval_splits.py              # پایداری روی ۵ تقسیم تصادفی لایه‌ای متفاوت با bootstrap 95% CI
├── eval_speedup_fair.py        # بنچمارک منصفانه‌ی سرعت (eigvalsh, shift-invert, tracemin_lu, Lanczos cI-L, 7 توپولوژی، reps=5)
├── eval_speedup.py             # بنچمارک قدیمی (نگهداری‌شده صرفاً برای تاریخچه؛ دیگر در گزارش استناد نمی‌شود)
├── diag_lollipop_louvain.py    # تشخیص علت واقعی خطای گراف‌های Lollipop و بررسی شاخه‌ی مرده‌ی تک‌جامعه
├── diag_wl_hash.py             # نمایش برخورد هش 1-WL روی گراف‌های منظم هماندازه
├── make_readme_table.py        # تولید خودکار جدول README/REPORT با بولدگذاری خودکار از CSVهای results/
├── analyze_shap_and_errors.py  # تحلیل SHAP، آزمایش حذفی ۵ بذری و تحلیل خطا
├── train_gnn.py                # آموزش GIN + Virtual Node (با گزینه‌های --seed، --drop-feature، --run-tag، --aggregate-dir)
├── colab_train_gnn.ipynb       # نوت‌بوک Colab به‌روز برای ۵ بذر کامل + ۵ بذر بدون is_articulation
├── compare_gnn_vs_tabular.py   # مقایسه‌ی مستقیم رویکرد ۲ (GNN) در برابر رویکرد ۱
├── build_reports.py            # تولید خودکار README.md، REPORT.md، report.html و slides.html از CSVهای results/
├── CHANGELOG_REVIEW.md         # ثبت دقیق تغییرات عددی و اصلاحات بازبینی مستقل (قبل → بعد)
├── requirements.txt            # وابستگی‌های رویکرد ۱ (UTF-8 / LF)
├── requirements-gnn.txt        # وابستگی‌های رویکرد ۲ (torch, torch_geometric)
├── data/                       # features.csv (4.05 MB) و real_graphs/*.gml (graphs_gnn.pkl در .gitignore)
├── results/                    # جدول‌های CSV تمام آزمایش‌ها و تشخیص‌ها
└── figures/                    # نمودارهای PNG گزارش و ارائه
```

---

## بازتولید گام‌به‌گام

```powershell
# ۱. نصب وابستگی‌ها (داخل محیط مجازی)
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# ۲. اجرای تست‌های واحد (28 تست واحد (`Ran 28 tests in 11.838s, OK`))
python -m unittest discover -s tests -v

# ۳. ساخت دیتاست ۶٬۷۵۰ گرافی با حذف تکراری‌های WL-معادل
#    (توجه: 1-WL آزمون هم‌ریختی نیست؛ 750 گراف Random_Regular دقیقاً 750 زوج (n,d) متمایزند)
python build_dataset.py --per-family-main 700 --per-family-large 50 --seed 42 --output-dir data

# ۴. تحلیل اکتشافی و خط مبناهای کلاسیک
python eda_baselines.py

# ۵. آموزش مدل‌های جدولی (سقف n_estimators=3000 برای XGBoost)
python train_tabular.py --seed 42

# ۶. ارزیابی چندبذری، LOFO، ۱۰ شبکه‌ی واقعی، جدول‌های مکمل، ۵ تقسیم، بنچمارک منصفانه‌ی سرعت و تشخیص‌ها
python eval_multidim.py --seeds 42 43 44 45 46
python eval_extra_tables.py --seeds 42 43 44 45 46
python eval_splits.py
python eval_speedup_fair.py --sizes 300 1000 2000 3000 5000 --reps 5 --bundle-path models/tabular_models_bundle.pkl
python diag_lollipop_louvain.py
python diag_wl_hash.py

# ۷. تفسیرپذیری SHAP، آزمایش حذفی ۵ بذری و تحلیل خطا
python analyze_shap_and_errors.py --ablation-seeds 42 43 44 45 46

# ۸. تولید جدول README و بازسازی مستندات HTML/Markdown از CSVها
python make_readme_table.py
python build_reports.py

# ۹. گام ۷ (روی Google Colab با GPU T4 پس از نصب requirements-gnn.txt):
#    اجرای colab_train_gnn.ipynb (۵ بذر کامل + ۵ بذر بدون is_articulation) و سپس:
python compare_gnn_vs_tabular.py
```

> **نکته:** در کل 6750 گراف دیتاست، صفر گراف تک‌جامعه‌ای در Louvain وجود دارد (`louvain_n_communities >= 2`). فایل‌های باینری حجیم (`data/graphs_gnn.pkl` با حجم `174.55 MB` و `models/tabular_models_bundle.pkl` با حجم `215.63 MB`) در `.gitignore` قرار دارند.
