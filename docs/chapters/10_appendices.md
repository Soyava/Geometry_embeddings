# Приложение А. Детальные поисковые выдачи для показательных запросов

В приложении собраны исходные тексты запросов, сводные числовые профили (Таблица А.1), первые три документа ранжированной выдачи (топ-3) и ближайший известный релевантный документ из `qrels` для пяти показательных случаев (`C04`, `C05`, `C07`, `C11`, `C12`) из раздела 7.5 в основном режиме переноса LOCO.

**Таблица А.1 -** Расширенный числовой профиль пяти показательных запросов в режиме переноса LOCO

| Код | Энкодер / Коллекция | $Y(q)$ / ранг | $\mathrm{nDCG@10}$ | $s_1$ | $s_1 - s_2$ | $\sigma_{10}$ | $C(q)$ | $V(q)$ | $e_r(q)$ | $h(q)$ | Перц. B3 → B4 | Перц. PDQPP |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C04 | BGE / SCIDOCS | 1 / 31 | 0,0000 | 0,7854 | 0,0054 | 0,0131 | 0,7116 | 0,00730 | 0,4730 | 0,2767 | 0,753 → 0,175 | 0,718 |
| C05 | BGE / SCIDOCS | 0 / 2 | 0,3973 | 0,7989 | 0,0179 | 0,0276 | 0,7538 | 0,00176 | 0,7443 | 0,0738 | 0,325 → 0,578 | 0,214 |
| C07 | E5 / ArguAna | 1 / >100 | 0,0000 | 0,9083 | 0,0041 | 0,0045 | 0,8738 | 0,00041 | 0,7446 | 0,0826 | 0,148 → 0,149 | 0,912 |
| C11 | BGE / SCIDOCS | 1 / 13 | 0,0000 | 0,8863 | 0,0028 | 0,0161 | 0,7469 | 0,00439 | 0,5394 | 0,2166 | 0,043 → 0,009 | 0,116 |
| C12 | E5 / SciFact | 1 / >100 | 0,0000 | 0,8306 | 0,0045 | 0,0023 | 0,8498 | 0,00024 | 0,8434 | 0,0630 | 0,983 → 1,000 | 0,987 |

Случай C04 (BGE-small-en-v1.5, SCIDOCS; резкое занижение риска моделью B4). Запрос: *«Real World BCI: Cross-Domain Learning and Practical Applications»* (`qrel`: 5 релевантных статей в корпусе, лучший ранг 31). В топ-3 попали статьи без отметки в `qrels`: (1) `score = 0,7854`, *«A general framework for brain-computer interface design»*; (2) `score = 0,7800`, *«Learning from other subjects helps reducing Brain-Computer Interface calibration time»*; (3) `score = 0,7629`, *«Internet of Things Meets Brain-Computer Interface: A Unified Deep Learning Framework...»*. Ближайший размеченный документ оказался на ранге 31 (`score = 0,7285`): *«EEGNet: A Compact Convolutional Network for EEG-based Brain-Computer Interfaces»*. Плотная концентрация топ-50 по теме BCI ($h(q) = 0{,}2767$, $e_r(q) = 0{,}4730$) заставила B4 снизить перцентиль риска с 0,753 до 0,175.

Случай C05 (BGE-small-en-v1.5, SCIDOCS; завышение риска успешного запроса моделью B4). Запрос: *«Conditional proxy re-encryption secure against chosen-ciphertext attack»* (`qrel`: 4 релевантных документа, лучший ранг 2). Топ-3 выдачи составили: (1) `score = 0,7989` (не размечен), *«A Study of Attribute-based Proxy Re-encryption Scheme in Cloud Environments»*; (2) `score = 0,7810` (релевантный в `qrels`), *«Proxy Cryptography Revisited»*; (3) `score = 0,7393` (не размечен), *«Provably secure ciphertext policy ABE»*. Более равномерный спектр ($e_r(q) = 0{,}7443$) заставил B4 поднять оценку риска с 0,325 до 0,578 при успешном поиске.

Случай C07 (E5-small-v2, ArguAna; преимущество PDQPP и `GEOM_ONLY` на симметричном поиске). Запрос (фрагмент): *«Community radio just gives a megaphone to extremists. Experience suggests that the airwaves, unregulated, tend to attract pedagogues seeking followers more than democrats seeking the views of others...»* (`qrel`: 1 релевантный контраргумент, ранг `>100`). В топ-3 попали неразмеченные тексты той же стороны спора или смежных дебатов о СМИ: (1) `score = 0,9083`, *«Radio is yesterday's technology...»*; (2) `score = 0,9042`, *«Differing nature of war...»*; (3) `score = 0,9027`, *«Community radio is just a platform, there is nothing innately democratic about it...»*. Из-за высоких косинусных сходств ($s_1 = 0{,}9083$) модели B2-B4 выдали низкий риск (0,148-0,181), тогда как PDQPP (0,912) и `GEOM_ONLY` (0,779) указали на промах.

Случай C11 (BGE-small-en-v1.5, SCIDOCS; влияние неполноты `qrels` и границы топ-10). Запрос: *«Churn prediction in telecom using Random Forest and PSO based data balancing in combination with various feature selection strategies»* (`qrel`: 5 релевантных статей, лучший ранг 13). Верхние три статьи по смыслу прямо отвечают на запрос, но отсутствуют в цитатной разметке: (1) `score = 0,8863`, *«Improved churn prediction in telecommunication industry using data mining techniques»*; (2) `score = 0,8835`, *«Turning telecommunications call details to churn prediction: a data mining approach»*; (3) `score = 0,8770`, *«A review and analysis of churn prediction methods for customer retention in telecom industries»*. Ближайший размеченный документ на ранге 13 (`score = 0,8178`): *«Churn Prediction : Does Technology Matter ?»*. Все предикторы выставили минимальный риск (0,009-0,116).

Случай C12 (E5-small-v2, SciFact; полный промах `>100`). Запрос: *«NF2 (Merlin) prevents phosphorylation and subsequent cytoplasmic sequestration of YAP in Drosophila.»* (`qrel`: 1 релевантный документ, ранг `>100`). В топ-3 попали несвязанные неразмеченные статьи: (1) `score = 0,8306`, *«Role of inscuteable in orienting asymmetric cell divisions in Drosophila»*; (2) `score = 0,8261`, *«Mechanosignaling through YAP and TAZ drives fibroblast activation and fibrosis.»*; (3) `score = 0,8255`, *«Summary»* (о прогерии HGPS). Единственный релевантный документ (ранг `>100`): *«A genetic screen identifies an LKB1-MARK signalling axis controlling the Hippo-YAP pathway»*. Плоский профиль оценок и наиболее изотропный спектр ($e_r(q) = 0{,}8434$, $h(q) = 0{,}0630$) дали единодушную максимальную оценку риска у всех моделей (0,983-1,000).

# Приложение Б. Выбранные гиперпараметры предикторов по внешним разбиениям переноса

В Таблице Б.1 собраны все гиперпараметры, выбранные строго на исходных коллекциях при внутренней перекрёстной проверке (раздел 5.5) для всех 18 внешних разбиений в режимах LOCO и `sci_med_holdout`.

**Таблица Б.1 -** Выбранные параметры регуляризации $C_{\text{reg}}$ логистической регрессии и параметры метода PDQPP ($k_1 = 5$) по всем 18 внешним разбиениям переноса

| Режим | Энкодер | Целевая коллекция | B2 ($C_{\text{reg}}$) | B3 ($C_{\text{reg}}$) | B4 ($C_{\text{reg}}$) | `GEOM_ONLY` ($C_{\text{reg}}$) | PDQPP ($k_2, k_3$) | PDQPP ($\mathrm{sign}$) | PDQPP ($C_{\text{cal}}$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LOCO | E5-small-v2 | SciFact | 0,0001 | 0,0001 | 0,0001 | 0,0001 | (10, 5) | −1 | 0,1 |
| LOCO | E5-small-v2 | NFCorpus | 0,0001 | 0,0001 | 0,0001 | 0,1 | (10, 10) | −1 | 0,1 |
| LOCO | E5-small-v2 | FiQA-2018 | 0,0001 | 0,0001 | 0,0001 | 0,0001 | (10, 10) | −1 | 0,1 |
| LOCO | E5-small-v2 | ArguAna | 0,0001 | 0,001 | 0,001 | 100 | (10, 10) | −1 | 1 |
| LOCO | E5-small-v2 | SCIDOCS | 0,0001 | 0,0001 | 0,0001 | 0,0001 | (10, 10) | −1 | 0,1 |
| LOCO | E5-small-v2 | CQADupStack Android | 0,0001 | 0,0001 | 0,0001 | 100 | (10, 10) | −1 | 0,1 |
| LOCO | BGE-small-en-v1.5 | SciFact | 0,0001 | 0,0001 | 0,001 | 0,0001 | (10, 5) | −1 | 100 |
| LOCO | BGE-small-en-v1.5 | NFCorpus | 0,001 | 0,0001 | 0,001 | 0,0001 | (10, 5) | −1 | 100 |
| LOCO | BGE-small-en-v1.5 | FiQA-2018 | 0,0001 | 0,0001 | 0,0001 | 0,0001 | (10, 5) | −1 | 100 |
| LOCO | BGE-small-en-v1.5 | ArguAna | 0,0001 | 0,0001 | 0,0001 | 0,0001 | (10, 5) | −1 | 100 |
| LOCO | BGE-small-en-v1.5 | SCIDOCS | 0,001 | 0,001 | 0,0001 | 0,0001 | (10, 5) | −1 | 100 |
| LOCO | BGE-small-en-v1.5 | CQADupStack Android | 0,0001 | 0,0001 | 0,0001 | 0,0001 | (10, 5) | −1 | 100 |
| `sci_med_holdout` | E5-small-v2 | SciFact | 0,0001 | 0,0001 | 0,0001 | 0,0001 | (10, 10) | −1 | 0,01 |
| `sci_med_holdout` | E5-small-v2 | NFCorpus | 0,0001 | 0,0001 | 0,0001 | 0,0001 | (10, 10) | −1 | 0,01 |
| `sci_med_holdout` | E5-small-v2 | SCIDOCS | 0,0001 | 0,0001 | 0,0001 | 0,0001 | (10, 10) | −1 | 0,01 |
| `sci_med_holdout` | BGE-small-en-v1.5 | SciFact | 0,001 | 0,0001 | 0,0001 | 0,001 | (10, 5) | −1 | 100 |
| `sci_med_holdout` | BGE-small-en-v1.5 | NFCorpus | 0,001 | 0,0001 | 0,0001 | 0,001 | (10, 5) | −1 | 100 |
| `sci_med_holdout` | BGE-small-en-v1.5 | SCIDOCS | 0,001 | 0,0001 | 0,0001 | 0,001 | (10, 5) | −1 | 100 |

Примечание к Таблице Б.1: в режиме `sci_med_holdout` три научно-медицинские коллекции оцениваются на единой модели, обученной на исходной тройке FiQA-2018, ArguAna и CQADupStack Android (2 748 обучающих запросов), поэтому выбранные гиперпараметры внутри каждого энкодера совпадают для всех трёх целевых коллекций. Единственные три случая расхождения $C_{\text{reg}}$ между B3 и B4 пришлись на SciFact, NFCorpus и SCIDOCS для BGE-small-en-v1.5 в режиме LOCO (переключения 0,0001 $\leftrightarrow$ 0,001), что прямо объясняет три скачка $\Delta BS$ в разделе 7.4.
