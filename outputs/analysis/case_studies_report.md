# Качественный разбор отобранных запросов и поисковых выдач

Отбор выполнен строго офлайн по внутриколлекционным перцентилям риска `rank_pct` в основном режиме `LOCO` (чтобы исключить влияние переключения `C_reg` на сырую вероятность). Значение `>100` обозначает отсутствие известного релевантного документа в сохранённой выдаче топ-100.

## Сводная таблица отобранных случаев

| ID | Категория | Энкодер | Коллекция | `query_id` | $Y(q)$ | Лучший ранг | `s1` | `C(q)` | `V(q)` | `e_r(q)` | `h(q)` | Перц. `B3` | Перц. `B4` | Перц. `GEOM` | Перц. `PDQPP` |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C01` | `b4_improves_over_b3` | `e5_small_v2` | `cqadupstack_android` | `55067` | 1 | `19` | 0.8964 | 0.8662 | 0.00033 | 0.7960 | 0.0739 | 0.549 | 0.628 | 0.970 | 0.618 |
| `C02` | `b4_improves_over_b3` | `e5_small_v2` | `nfcorpus` | `PLAIN-2880` | 1 | `>100` | 0.8241 | 0.8142 | 0.00052 | 0.8033 | 0.0679 | 0.656 | 0.697 | 0.266 | 0.715 |
| `C03` | `b4_improves_over_b3` | `bge_small_en_v1_5` | `scifact` | `551` | 1 | `13` | 0.8008 | 0.7524 | 0.00179 | 0.7660 | 0.0928 | 0.643 | 0.703 | 0.900 | 0.670 |
| `C04` | `b4_degrades_vs_b3` | `bge_small_en_v1_5` | `scidocs` | `df0ef17f63582603dafb1ac5c489dec1416ecbf4` | 1 | `31` | 0.7854 | 0.7116 | 0.00730 | 0.4730 | 0.2767 | 0.753 | 0.175 | 0.001 | 0.718 |
| `C05` | `b4_degrades_vs_b3` | `bge_small_en_v1_5` | `scidocs` | `5ded1e19eb785dc0707c94f62f552798db9dd2ef` | 0 | `2` | 0.7989 | 0.7538 | 0.00176 | 0.7443 | 0.0738 | 0.325 | 0.578 | 0.941 | 0.214 |
| `C06` | `b4_degrades_vs_b3` | `bge_small_en_v1_5` | `nfcorpus` | `PLAIN-520` | 1 | `>100` | 0.5861 | 0.7256 | 0.00601 | 0.6541 | 0.1208 | 0.848 | 0.734 | 0.019 | 0.709 |
| `C07` | `arguana_geometry_advantage` | `e5_small_v2` | `arguana` | `test-free-speech-debate-magghbcrg-con01a` | 1 | `>100` | 0.9083 | 0.8738 | 0.00041 | 0.7446 | 0.0826 | 0.148 | 0.149 | 0.779 | 0.912 |
| `C08` | `arguana_geometry_advantage` | `bge_small_en_v1_5` | `arguana` | `test-health-dhpelhbass-con02a` | 1 | `19` | 0.8061 | 0.7501 | 0.00238 | 0.6540 | 0.1248 | 0.210 | 0.218 | 0.821 | 0.976 |
| `C09` | `arguana_geometry_advantage` | `e5_small_v2` | `arguana` | `test-international-aghbfcpspr-con04a` | 0 | `2` | 0.9072 | 0.8670 | 0.00105 | 0.6240 | 0.1889 | 0.788 | 0.750 | 0.318 | 0.133 |
| `C10` | `cutoff_and_qrels_boundary` | `e5_small_v2` | `scifact` | `1049` | 1 | `11` | 0.8888 | 0.8465 | 0.00048 | 0.7809 | 0.0859 | 0.353 | 0.387 | 0.483 | 0.127 |
| `C11` | `cutoff_and_qrels_boundary` | `bge_small_en_v1_5` | `scidocs` | `3be10c45163c61dfb9f250412699b3f8cb0ada1d` | 1 | `13` | 0.8863 | 0.7469 | 0.00439 | 0.5394 | 0.2166 | 0.043 | 0.009 | 0.014 | 0.116 |
| `C12` | `cutoff_and_qrels_boundary` | `e5_small_v2` | `scifact` | `831` | 1 | `>100` | 0.8306 | 0.8498 | 0.00024 | 0.8434 | 0.0630 | 0.983 | 1.000 | 0.997 | 0.987 |

## 1. Улучшение выявления ошибки в B4 относительно B3

### C01: `e5_small_v2` / `cqadupstack_android` / `query_id=55067`
- **Запрос:** Getting rid of stale notification icons in the notification _bar_?
- **Исход:** `Y(q) = 1`, `nDCG@10 = 0.0000`, релевантных в корпусе: `1`, лучший ранг: `19`.
- **Признаки:** `s1 = 0.8964`, `gap_1_2 = 0.0069`, `std_top10 = 0.0064`, `C(q) = 0.8662`, `V(q) = 0.00033`, `e_r(q) = 0.7960`, `h(q) = 0.0739`.
- **Перцентили риска:** `B2 = 0.551`, `B3 = 0.549`, `B4 = 0.628` (`Δ = +0.079`), `GEOM_ONLY = 0.970`, `PDQPP = 0.618`.
- **Комментарий:** Ошибочный запрос, для которого добавление геометрических признаков в B4 заметно повышает перцентиль риска относительно B3.
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.8964`, не разм., `doc_id=67258`): «Notification Area Icons» — Ad Block FAQ > How can I make the icon in the notification area go away? > > We hear you, the icon is a bit annoying. But right now, it has to be there - > otherwise > the Android system will just stop the app, and it...
  - Ранг `2` (`score=0.8895`, не разм., `doc_id=3398`): «Is it possible to clear the 'program installed' icons at the top notification bar?» — When you perform an update of an installed program, the top notification bar displays a 'downloading' icon. When it is downloaded, it displays a 'successfully updated' icon. **Is there a way to clear these 'successful...
  - Ранг `3` (`score=0.8885`, не разм., `doc_id=30070`): «how to remove sticky (permanent) notifications from notification bar?» — I have a buggy app installed in my phone, which sometimes creates permanent download progress notification with animated icon but **fails to remove it from notification bar** by its own. I tried to remove the notifica...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=56020` (`qrel=1`, ранг `19`): «How to hide status bar notification icons?» — I'd like to figure out how to hide the icons of the status bar that would appear in the left. Is there a way to control that? Some apps such as Weather.com don't have the option to hide that icon from the status bar.

### C02: `e5_small_v2` / `nfcorpus` / `query_id=PLAIN-2880`
- **Запрос:** The Answer to the Pritikin Puzzle
- **Исход:** `Y(q) = 1`, `nDCG@10 = 0.0000`, релевантных в корпусе: `17`, лучший ранг: `>100`.
- **Признаки:** `s1 = 0.8241`, `gap_1_2 = 0.0116`, `std_top10 = 0.0061`, `C(q) = 0.8142`, `V(q) = 0.00052`, `e_r(q) = 0.8033`, `h(q) = 0.0679`.
- **Перцентили риска:** `B2 = 0.712`, `B3 = 0.656`, `B4 = 0.697` (`Δ = +0.040`), `GEOM_ONLY = 0.266`, `PDQPP = 0.715`.
- **Комментарий:** Ошибочный запрос, для которого добавление геометрических признаков в B4 заметно повышает перцентиль риска относительно B3.
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.8241`, не разм., `doc_id=MED-1127`): «Rheumatoid arthritis is caused by Proteus: the molecular mimicry theory and Karl Popper.» — Rheumatoid arthritis is a crippling and disabling joint disease affecting over 20 million people. It occurs predominantly in women and smokers, and affects the HLA-DR1/4 individuals who carry the "shared epitope" of a...
  - Ранг `2` (`score=0.8125`, не разм., `doc_id=MED-1020`): «Pan retinal photocoagulation for proliferative diabetic retinopathy: pattern scan laser versus argon laser.» — PURPOSE OF REVIEW: Diabetic retinopathy is the leading cause of visual impairment in working-age adults worldwide. Pan retinal photocoagulation (PRP) has provided an effective treatment to decrease the risk of severe...
  - Ранг `3` (`score=0.8101`, не разм., `doc_id=MED-1437`): «At the crossroad of lifespan, calorie restriction, chromatin and disease: meeting on sirtuins.» — Longevity, lifespan, cancer, cellular transformation, energy, calorie restriction, diabetes--what can tie together such a diversity of hot topics in biomedical research? Emerging findings suggest that the answer lies...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=MED-3875` (`qrel=1`, ранг `>100`): «Effect of mammalian lignans on the growth of prostate cancer cell lines.» — BACKGROUND: Mammalian lignans, enterolactone (EL) and enterodiol (ED), have been shown to inhibit breast and colon carcinoma. To date, there have been no reports of the effect of lignans on prostatic carcinoma. We inv...
  - `doc_id=MED-3876` (`qrel=1`, ранг `>100`): «Lignans and isoflavonoids in plasma and prostatic fluid in men: samples from Portugal, Hong Kong, and the United Kingdom.» — BACKGROUND: Chinese men have lower incidences of prostate cancer compared to men from Europe and North America. Asians consume large quantities of soya, a rich source of isoflavanoids phyto-oestrogens and have high pl...
  - `doc_id=MED-3877` (`qrel=1`, ранг `>100`): «Pilot study to explore effects of low-fat, flaxseed-supplemented diet on proliferation of benign prostatic epithelium and prostate-specif...» — OBJECTIVES: Dietary factors may influence the prostate and have an impact on prostatic growth and disease. A small number of studies have suggested that flaxseed-supplemented, fat-restricted diets may thwart prostate...

### C03: `bge_small_en_v1_5` / `scifact` / `query_id=551`
- **Запрос:** ITAM phosphorylation prevents the transfer of the T cell receptor (TCR) signal from the echo-domain to the cytoplasmic tail of the T cell receptor (TCR).
- **Исход:** `Y(q) = 1`, `nDCG@10 = 0.0000`, релевантных в корпусе: `1`, лучший ранг: `13`.
- **Признаки:** `s1 = 0.8008`, `gap_1_2 = 0.0266`, `std_top10 = 0.0155`, `C(q) = 0.7524`, `V(q) = 0.00179`, `e_r(q) = 0.7660`, `h(q) = 0.0928`.
- **Перцентили риска:** `B2 = 0.633`, `B3 = 0.643`, `B4 = 0.703` (`Δ = +0.060`), `GEOM_ONLY = 0.900`, `PDQPP = 0.670`.
- **Комментарий:** Ошибочный запрос, для которого добавление геометрических признаков в B4 заметно повышает перцентиль риска относительно B3.
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.8008`, не разм., `doc_id=8903143`): «Basic residues in the T-cell receptor ζ cytoplasmic domain mediate membrane association and modulate signaling.» — The T-cell receptor (TCR) consists of a TCRαβ heterodimer, a TCRζ homodimer, and CD3γε and CD3δε heterodimers. The precise mechanism of T-cell triggering following TCR ligand engagement remains elusive. Previous studi...
  - Ранг `2` (`score=0.7743`, не разм., `doc_id=9283422`): «T cell receptor-proximal signals are sustained in peripheral microclusters and terminated in the central supramolecular activation cluster.» — T cell receptor (TCR) signaling is initiated and sustained in microclusters; however, it's not known whether signaling also occurs in the TCR-rich central supramolecular activation cluster (cSMAC). We showed that the...
  - Ранг `3` (`score=0.7686`, не разм., `doc_id=8698857`): «The p38/MK2-Driven Exchange between Tristetraprolin and HuR Regulates AU–Rich Element–Dependent Translation» — TNF expression of macrophages is under stringent translational control that depends on the p38 MAPK/MK2 pathway and the AU-rich element (ARE) in the TNF mRNA. Here, we elucidate the molecular mechanism of phosphorylat...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=33499189` (`qrel=1`, ранг `13`): «Full activation of the T cell receptor requires both clustering and conformational changes at CD3.» — T cell receptor (TCR-CD3) triggering involves both receptor clustering and conformational changes at the cytoplasmic tails of the CD3 subunits. The mechanism by which TCRalphabeta ligand binding confers conformational...

## 2. Ухудшение ранжирования риска в B4 относительно B3

### C04: `bge_small_en_v1_5` / `scidocs` / `query_id=df0ef17f63582603dafb1ac5c489dec1416ecbf4`
- **Запрос:** Real World BCI: Cross-Domain Learning and Practical Applications
- **Исход:** `Y(q) = 1`, `nDCG@10 = 0.0000`, релевантных в корпусе: `5`, лучший ранг: `31`.
- **Признаки:** `s1 = 0.7854`, `gap_1_2 = 0.0054`, `std_top10 = 0.0131`, `C(q) = 0.7116`, `V(q) = 0.00730`, `e_r(q) = 0.4730`, `h(q) = 0.2767`.
- **Перцентили риска:** `B2 = 0.791`, `B3 = 0.753`, `B4 = 0.175` (`Δ = -0.578`), `GEOM_ONLY = 0.001`, `PDQPP = 0.718`.
- **Комментарий:** Ошибочный запрос на SCIDOCS (BGE), где геометрия B4 неоправданно снижает перцентиль риска по сравнению с B3.
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.7854`, не разм., `doc_id=6777d0f3b5b606f218437905346a9182712840cc`): «A general framework for brain-computer interface design» — The Brain-Computer Interface (BCI) research community has acknowledged that researchers are experiencing difficulties when they try to compare the BCI techniques described in the literature. In response to this situat...
  - Ранг `2` (`score=0.7800`, не разм., `doc_id=046f6abc4f5d738d08fe9b6453951cd5f4efa3bf`): «Learning from other subjects helps reducing Brain-Computer Interface calibration time» — A major limitation of Brain-Computer Interfaces (BCI) is their long calibration time, as much data from the user must be collected in order to tune the BCI for this target user. In this paper, we propose a new method...
  - Ранг `3` (`score=0.7629`, не разм., `doc_id=fb71549b0a0f7c06b46f3c8df05c8864b2409d02`): «Internet of Things Meets Brain-Computer Interface: A Unified Deep Learning Framework for Enabling Human-Thing Cognitive Interactivity» — A Brain-Computer Interface (BCI) acquires brain signals, analyzes and translates them into commands that are relayed to actuation devices for carrying out desired actions. With the widespread connectivity of everyday...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=a7ab6fe31ee11a6b59e4d0c15de9f81661ef0d58` (`qrel=1`, ранг `31`): «EEGNet: A Compact Convolutional Network for EEG-based Brain-Computer Interfaces» — OBJECTIVE Brain-computer interfaces (BCI) enable direct communication with a computer, using neural activity as the control signal. This neural signal is generally chosen from a variety of well-studied electroencephal...
  - `doc_id=fdddcec753050d624a72d3de6f23c5b560f1cb25` (`qrel=1`, ранг `43`): «Signal Processing Approaches to Minimize or Suppress Calibration Time in Oscillatory Activity-Based Brain–Computer Interfaces» — One of the major limitations of brain-computer interfaces (BCI) is their long calibration time, which limits their use in practice, both by patients and healthy users alike. Such long calibration times are due to the...
  - `doc_id=061356704ec86334dbbc073985375fe13cd39088` (`qrel=1`, ранг `>100`): «Very Deep Convolutional Networks for Large-Scale Image Recognition» — In this work we investigate the effect of the convolutional n etwork depth on its accuracy in the large-scale image recognition setting. Our main contribution is a thorough evaluation of networks of increasing depth,...

### C05: `bge_small_en_v1_5` / `scidocs` / `query_id=5ded1e19eb785dc0707c94f62f552798db9dd2ef`
- **Запрос:** Conditional proxy re-encryption secure against chosen-ciphertext attack
- **Исход:** `Y(q) = 0`, `nDCG@10 = 0.3973`, релевантных в корпусе: `4`, лучший ранг: `2`.
- **Признаки:** `s1 = 0.7989`, `gap_1_2 = 0.0179`, `std_top10 = 0.0276`, `C(q) = 0.7538`, `V(q) = 0.00176`, `e_r(q) = 0.7443`, `h(q) = 0.0738`.
- **Перцентили риска:** `B2 = 0.327`, `B3 = 0.325`, `B4 = 0.578` (`Δ = +0.253`), `GEOM_ONLY = 0.941`, `PDQPP = 0.214`.
- **Комментарий:** Успешный запрос на SCIDOCS (BGE), которому B4 присваивает завышенный перцентиль риска относительно B3.
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.7989`, не разм., `doc_id=b250f48f02d97f33422f9ebf2983e3213655eddc`): «A Study of Attribute-based Proxy Re-encryption Scheme in Cloud Environments» — Attribute-based proxy re-encryption (ABPRE) scheme is one of the proxy cryptography, which can delegate the reencryption capability to the proxy and re-encrypt the encrypted data by using the re-encryption key. ABPRE...
  - Ранг `2` (`score=0.7810`, рел., `doc_id=626ecbdfdf0f92ef306865cc28503350d2591008`): «Proxy Cryptography Revisited» — In this work we revisit and formally study the notion of proxy cryptography. Intuitively, various proxy functions allow two cooperating parties F (the “FBI”) and P (the “proxy”) to duplicate the functionality availabl...
  - Ранг `3` (`score=0.7393`, не разм., `doc_id=1800d4306a78c39ed222285bc95bfada75d2d14e`): «Provably secure ciphertext policy ABE» — In ciphertext policy attribute-based encryption (CP-ABE), every secret key is associated with a set of attributes, and every ciphertext is associated with an access structure on attributes. Decryption is enabled if an...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=626ecbdfdf0f92ef306865cc28503350d2591008` (`qrel=1`, ранг `2`): «Proxy Cryptography Revisited» — In this work we revisit and formally study the notion of proxy cryptography. Intuitively, various proxy functions allow two cooperating parties F (the “FBI”) and P (the “proxy”) to duplicate the functionality availabl...
  - `doc_id=ff2695513e7e0f49a0a484818c19b6346e076172` (`qrel=1`, ранг `5`): «Divertible Protocols and Atomic Proxy Cryptography» — First, we introduce the notion of divertibility as a protocol property as opposed to the existing notion as a language property (see Okamoto, Ohta [OO90]). We give a definition of protocol divertibility that applies t...
  - `doc_id=65f77b5c1a03ab2beb949714dd9bb37b60a8ff0c` (`qrel=1`, ранг `23`): «A Hard-Core Predicate for all One-Way Functions» — A central tool in constructing pseudorandom generators, secure encryption functions, and in other areas are “hard-core” predicates <italic>b</italic> of functions (permutations) ƒ, discovered in [Blum Micali 82]. Such...

### C06: `bge_small_en_v1_5` / `nfcorpus` / `query_id=PLAIN-520`
- **Запрос:** Alli
- **Исход:** `Y(q) = 1`, `nDCG@10 = 0.0000`, релевантных в корпусе: `1`, лучший ранг: `>100`.
- **Признаки:** `s1 = 0.5861`, `gap_1_2 = 0.0026`, `std_top10 = 0.0107`, `C(q) = 0.7256`, `V(q) = 0.00601`, `e_r(q) = 0.6541`, `h(q) = 0.1208`.
- **Перцентили риска:** `B2 = 0.771`, `B3 = 0.848`, `B4 = 0.734` (`Δ = -0.115`), `GEOM_ONLY = 0.019`, `PDQPP = 0.709`.
- **Комментарий:** Ошибочный запрос на NFCorpus (BGE), где B4 понижает оценку риска относительно B3.
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.5861`, не разм., `doc_id=MED-1210`): «Comparing indices of diet quality with chronic disease mortality risk in postmenopausal women in the Women's Health Initiative Observatio...» — Poor diet quality is thought to be a leading risk factor for years of life lost. We examined how scores on 4 commonly used diet quality indices-the Healthy Eating Index 2010 (HEI), the Alternative Healthy Eating Index...
  - Ранг `2` (`score=0.5835`, не разм., `doc_id=MED-910`): «Effect of cooking on garlic (Allium sativum L.) antiplatelet activity and thiosulfinates content.» — The raw form of garlic and some of its preparations are widely recognized as antiplatelet agents that may contribute to the prevention of cardiovascular disease. Herein, we examined the in-vitro antiaggregatory activi...
  - Ранг `3` (`score=0.5815`, не разм., `doc_id=MED-4388`): «Overall diet quality and age-related macular degeneration» — Objective To examine overall diet quality in relation to advanced age-related macular degeneration (AMD). Methods This case-control study identified 437 advanced AMD patients and 259 unrelated controls using stereosco...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=MED-5155` (`qrel=1`, ранг `>100`): «Effect of a Daily Supplement of Soy Protein on Body Composition and Insulin Secretion in Postmenopausal Women» — Objective: To determine if a supplement of soy protein improves body composition, body fat distribution, and glucose and insulin metabolism in non-diabetic postmenopausal women compared to an isocaloric casein placebo...

## 3. Симметричная задача ArguAna: преимущество геометрических методов

### C07: `e5_small_v2` / `arguana` / `query_id=test-free-speech-debate-magghbcrg-con01a`
- **Запрос:** Community radio just gives a megaphone to extremists. Experience suggests that the airwaves, unregulated, tend to attract pedagogues seeking followers more than democrats seeking the views of others. Particularly in areas of high sectarian divisions, technologies that propagate the views of every...
- **Исход:** `Y(q) = 1`, `nDCG@10 = 0.0000`, релевантных в корпусе: `1`, лучший ранг: `>100`.
- **Признаки:** `s1 = 0.9083`, `gap_1_2 = 0.0041`, `std_top10 = 0.0045`, `C(q) = 0.8738`, `V(q) = 0.00041`, `e_r(q) = 0.7446`, `h(q) = 0.0826`.
- **Перцентили риска:** `B2 = 0.181`, `B3 = 0.148`, `B4 = 0.149` (`Δ = +0.001`), `GEOM_ONLY = 0.779`, `PDQPP = 0.912`.
- **Комментарий:** Ошибочный запрос симметричного поиска контраргументов ArguAna: высокие оценки маскируют ошибку для B3, тогда как PDQPP и GEOM_ONLY относят запрос к зоне высокого риска.
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.9083`, не разм., `doc_id=test-free-speech-debate-magghbcrg-con02a`): «media and good government house believes community radio good» — Radio is yesterday’s technology. Proposition is right to point out the role that has traditionally been filled by relatively small scale radio – providing a relatively cheap method of getting in touch with anybody wil...
  - Ранг `2` (`score=0.9042`, не разм., `doc_id=training-free-speech-debate-fchbdeonl-con01a`): Differing nature of war (not essays against king or country but about creeds) In an unusual show of unity, most analysts are agreed that the wars of the 21st century will be markedly different from those that went bef...
  - Ранг `3` (`score=0.9027`, не разм., `doc_id=test-free-speech-debate-magghbcrg-con03a`): «media and good government house believes community radio good» — Community radio is just a platform, there is nothing innately democratic about it. To associate a medium with a particular virtue is missing the point. Radio has been used for atrocity and tyranny (Rwanda would be an...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=test-free-speech-debate-magghbcrg-con01b` (`qrel=1`, ранг `>100`): «media and good government house believes community radio good» — Opposition is letting state-sanctioned media off the hook fantastically lightly. Just staying within the Arab world, the number of broadcasters that sully the name of journalism by acting as apologists for butchers an...

### C08: `bge_small_en_v1_5` / `arguana` / `query_id=test-health-dhpelhbass-con02a`
- **Запрос:** If someone is threatening to kill themselves it is your moral duty to try to stop them Those who commit suicide are not evil, and those who attempt to take their own lives are not prosecuted. However, it is your moral duty to try and prevent people from committing suicide. You would not, for exam...
- **Исход:** `Y(q) = 1`, `nDCG@10 = 0.0000`, релевантных в корпусе: `1`, лучший ранг: `19`.
- **Признаки:** `s1 = 0.8061`, `gap_1_2 = 0.0086`, `std_top10 = 0.0072`, `C(q) = 0.7501`, `V(q) = 0.00238`, `e_r(q) = 0.6540`, `h(q) = 0.1248`.
- **Перцентили риска:** `B2 = 0.206`, `B3 = 0.210`, `B4 = 0.218` (`Δ = +0.009`), `GEOM_ONLY = 0.821`, `PDQPP = 0.976`.
- **Комментарий:** Ошибочный запрос симметричного поиска контраргументов ArguAna: высокие оценки маскируют ошибку для B3, тогда как PDQPP и GEOM_ONLY относят запрос к зоне высокого риска.
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.8061`, не разм., `doc_id=test-philosophy-elhbrd-con04a`): «ethics life house believes right die» — The death of one individual has implications for others, which by definition, do not affect the suicide herself. Even setting aside the religious concerns of many in this situation [i] , there are solid secular reason...
  - Ранг `2` (`score=0.7975`, не разм., `doc_id=test-philosophy-elhbrd-con01b`): «ethics life house believes right die» — The issue that Op highlights is the matter of intention, that the courts should not be interested in why someone took the decision to kill another person. However, that does not apply here as the intention is that of...
  - Ранг `3` (`score=0.7947`, не разм., `doc_id=test-health-hpehwadvoee-con05a`): «healthcare philosophy ethics house would allow donations vital organs even expense» — Doctors should not be asked to take the moral burden of people who want to commit suicide It is not fair to ask doctors who have committed their lives to preserving health to act as an instrument of killing a person....
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=test-health-dhpelhbass-con02b` (`qrel=1`, ранг `19`): «disease healthcare philosophy ethics life house believes assisted suicide should» — Society recognises that suicide is unfortunate but acceptable in some circumstances – those who end their own lives are not seen as evil. It seems odd that it is a crime to assist a non-crime. The illegality of assist...

### C09: `e5_small_v2` / `arguana` / `query_id=test-international-aghbfcpspr-con04a`
- **Запрос:** The very payment of reparations exerts a neo-colonial power over former colonies. The recognition that many former colonies are in desperate economic need only adds to the sense that former colonial powers desire to hold sway over them. Giving reparations induces dependency and can weaken the app...
- **Исход:** `Y(q) = 0`, `nDCG@10 = 0.6309`, релевантных в корпусе: `1`, лучший ранг: `2`.
- **Признаки:** `s1 = 0.9072`, `gap_1_2 = 0.0054`, `std_top10 = 0.0092`, `C(q) = 0.8670`, `V(q) = 0.00105`, `e_r(q) = 0.6240`, `h(q) = 0.1889`.
- **Перцентили риска:** `B2 = 0.762`, `B3 = 0.788`, `B4 = 0.750` (`Δ = -0.038`), `GEOM_ONLY = 0.318`, `PDQPP = 0.133`.
- **Комментарий:** Успешный запрос ArguAna (E5), который B3 ошибочно относит к высокому риску, а PDQPP верно помещает в нижнюю часть шкалы риска.
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.9072`, не разм., `doc_id=test-international-aghbfcpspr-pro05a`): «africa global house believes former colonial powers should pay reparations» — Reparations demonstrate a true concern for the developing world. Even alongside the colonial justifications for providing reparations, there are also many other strong reasons why former colonial powers should grant r...
  - Ранг `2` (`score=0.9018`, рел., `doc_id=test-international-aghbfcpspr-con04b`): «africa global house believes former colonial powers should pay reparations» — There is a fundamental difference here between colonisation and the modern day; whereas colonial powers were formerly damaging infrastructure [1] and natural resources [2] , in the modern day under reparations they wo...
  - Ранг `3` (`score=0.8958`, не разм., `doc_id=test-international-aghbfcpspr-pro04a`): «africa global house believes former colonial powers should pay reparations» — Reparations would effectively right the economic imbalance caused by colonialism. Given that much of the motive for colonisation was economic, many former colonies have suffered damage to their natural resources [1] o...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=test-international-aghbfcpspr-con04b` (`qrel=1`, ранг `2`): «africa global house believes former colonial powers should pay reparations» — There is a fundamental difference here between colonisation and the modern day; whereas colonial powers were formerly damaging infrastructure [1] and natural resources [2] , in the modern day under reparations they wo...

## 4. Пограничные случаи отсечения топ-10 и неполноты разметки

### C10: `e5_small_v2` / `scifact` / `query_id=1049`
- **Запрос:** Ribosomopathies have a low degree of cell and tissue specific pathology.
- **Исход:** `Y(q) = 1`, `nDCG@10 = 0.0000`, релевантных в корпусе: `1`, лучший ранг: `11`.
- **Признаки:** `s1 = 0.8888`, `gap_1_2 = 0.0103`, `std_top10 = 0.0154`, `C(q) = 0.8465`, `V(q) = 0.00048`, `e_r(q) = 0.7809`, `h(q) = 0.0859`.
- **Перцентили риска:** `B2 = 0.353`, `B3 = 0.353`, `B4 = 0.387` (`Δ = +0.033`), `GEOM_ONLY = 0.483`, `PDQPP = 0.127`.
- **Комментарий:** Пограничный промах отсечения топ-10 на SciFact (E5): релевантный документ находится сразу за границей (ранг 11–15).
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.8888`, не разм., `doc_id=8925851`): «Review article» — Ribosomopathies compose a collection of disorders in which genetic abnormalities cause impaired ribosome biogenesis and function, resulting in specific clinical phenotypes. Congenital mutations in RPS19 and other gene...
  - Ранг `2` (`score=0.8785`, не разм., `doc_id=24737389`): «Growth control and ribosomopathies.» — Ribosome biogenesis and protein synthesis are two of the most energy consuming processes in a growing cell. Moreover, defects in their molecular components can alter the pattern of gene expression. Thus it is understa...
  - Ранг `3` (`score=0.8585`, не разм., `doc_id=26112624`): «The complexity of human ribosome biogenesis revealed by systematic nucleolar screening of Pre-rRNA processing factors.» — Mature ribosomal RNAs (rRNAs) are produced from polycistronic precursors following complex processing. Precursor (pre)-rRNA processing has been extensively characterized in yeast and was assumed to be conserved in hum...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=12486491` (`qrel=1`, ранг `11`): «Ribosome-Mediated Specificity in Hox mRNA Translation and Vertebrate Tissue Patterning» — Historically, the ribosome has been viewed as a complex ribozyme with constitutive rather than regulatory capacity in mRNA translation. Here we identify mutations of the Ribosomal Protein L38 (Rpl38) gene in mice exhi...

### C11: `bge_small_en_v1_5` / `scidocs` / `query_id=3be10c45163c61dfb9f250412699b3f8cb0ada1d`
- **Запрос:** Churn prediction in telecom using Random Forest and PSO based data balancing in combination with various feature selection strategies
- **Исход:** `Y(q) = 1`, `nDCG@10 = 0.0000`, релевантных в корпусе: `5`, лучший ранг: `13`.
- **Признаки:** `s1 = 0.8863`, `gap_1_2 = 0.0028`, `std_top10 = 0.0161`, `C(q) = 0.7469`, `V(q) = 0.00439`, `e_r(q) = 0.5394`, `h(q) = 0.2166`.
- **Перцентили риска:** `B2 = 0.044`, `B3 = 0.043`, `B4 = 0.009` (`Δ = -0.034`), `GEOM_ONLY = 0.014`, `PDQPP = 0.116`.
- **Комментарий:** Пограничный промах топ-10 на SCIDOCS (BGE) с низким предсказанным риском и релевантным документом в позициях 11–15 (эффект неполноты qrels и порога отсечения).
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.8863`, не разм., `doc_id=bca4e05a45f310ceb327d67278858343e8df7089`): «Improved churn prediction in telecommunication industry using data mining techniques» — 
  - Ранг `2` (`score=0.8835`, не разм., `doc_id=5be6e653955d5ff18b7cf2dbffa94d31f11d1f06`): «Turning telecommunications call details to churn prediction: a data mining approach» — As deregulation, stew technologies, and new competitors open up the mobile telecommunications industry, churn prediction and management has become of great concern to mobile service providers: A mobile service provide...
  - Ранг `3` (`score=0.8770`, не разм., `doc_id=f7b10f5aa56bcfabedf6329808a8cf920df7b285`): «A review and analysis of churn prediction methods for customer retention in telecom industries» — Customer churn prediction has gathered greater interest in business especially in telecommunications industries. Many authors have presented different versions of the churn prediction models greatly based on the data...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=738f4d2137fc767b1802963b5e45a2216c27b77c` (`qrel=1`, ранг `13`): «Churn Prediction : Does Technology Matter ?» — The aim of this paper is to identify the most suitable model for churn prediction based on three different techniques. The paper identifies the variables that affect churn in reverence of customer complaints data and...
  - `doc_id=32f7aef5c13c715b00b966eaaba5dd2fe35df1a4` (`qrel=1`, ранг `36`): «Bayesian network classifiers for identifying the slope of the customer lifecycle of long-life customers» — Undoubtedly, Customer Relationship Management (CRM) has gained its importance through the statement that acquiring a new customer is several times more costly than retaining and selling additional products to existing...
  - `doc_id=0df013671e9e901a9126deb4957e22e3d937b1a5` (`qrel=1`, ранг `80`): «Prototype and Feature Selection by Sampling and Random Mutation Hill Climbing Algorithms» — With the goal of reducing computational costs without sacrificing accuracy, we describe two algorithms to find sets of prototypes for nearest neighbor classification. Here, the term “prototypes” refers to the referenc...

### C12: `e5_small_v2` / `scifact` / `query_id=831`
- **Запрос:** NF2 (Merlin) prevents phosphorylation and subsequent cytoplasmic sequestration of YAP in Drosophila.
- **Исход:** `Y(q) = 1`, `nDCG@10 = 0.0000`, релевантных в корпусе: `1`, лучший ранг: `>100`.
- **Признаки:** `s1 = 0.8306`, `gap_1_2 = 0.0045`, `std_top10 = 0.0023`, `C(q) = 0.8498`, `V(q) = 0.00024`, `e_r(q) = 0.8434`, `h(q) = 0.0630`.
- **Перцентили риска:** `B2 = 0.983`, `B3 = 0.983`, `B4 = 1.000` (`Δ = +0.017`), `GEOM_ONLY = 0.997`, `PDQPP = 0.987`.
- **Комментарий:** Полный промах на SciFact (E5): ни один релевантный документ не попал в топ-100 (ранг >100), при этом предикторы относят запрос к группе высокого риска.
- **Первые 3 документа выдачи:**
  - Ранг `1` (`score=0.8306`, не разм., `doc_id=4343437`): «Role of inscuteable in orienting asymmetric cell divisions in Drosophila» — Drosophila neuroblasts and epithelial cells in the procephalic neurogenic region divide perpendicular to the surface, and segregate the proteins Numb and Prospero into the basal daughter cell. We demonstrate here that...
  - Ранг `2` (`score=0.8261`, не разм., `doc_id=11535539`): «Mechanosignaling through YAP and TAZ drives fibroblast activation and fibrosis.» — Pathological fibrosis is driven by a feedback loop in which the fibrotic extracellular matrix is both a cause and consequence of fibroblast activation. However, the molecular mechanisms underlying this process remain...
  - Ранг `3` (`score=0.8255`, не разм., `doc_id=14178995`): «Summary» — The genetic diseases Hutchinson-Gilford progeria syndrome (HGPS) and restrictive dermopathy (RD) arise from accumulation of farnesylated prelamin A because of defects in the lamin A maturation pathway. Both of these d...
- **Известные релевантные документы (до 3 ближайших):**
  - `doc_id=1897324` (`qrel=1`, ранг `>100`): «A genetic screen identifies an LKB1–MARK signalling axis controlling the Hippo–YAP pathway» — The Hippo–YAP pathway is an emerging signalling cascade involved in the regulation of stem cell activity and organ size. To identify components of this pathway, we performed an RNAi-based kinome screen in human cells....
