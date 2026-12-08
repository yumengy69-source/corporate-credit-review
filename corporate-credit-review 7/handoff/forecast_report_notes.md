# Forecasting next-year profitability change

## Methods for the report

We predicted the signed next-year change in EBIT divided by total assets, in percentage points (pp). A prediction of -4 means profitability falls by four points. Each company contributed one observation. We trained on 3,142 companies with outcome years 2001–2014, chose model settings on 233 companies with outcome year 2015, and evaluated the locked models on 2,815 companies with outcome years 2016–2018. Company IDs and years served as join keys. We restricted predictors to six current ratios, then compared them with the same six ratios plus their six prior-year changes. The supplied predictors were clipped at training-only 1st and 99th percentiles.

We chose validation mean absolute error (MAE) as the primary metric and defined a large decline in advance as an observed change of -10 pp or lower. MAE measures the average size of a miss in the same units as the target. Median absolute error measures the typical miss and gives less influence to extreme firms. OLS follows the parametric linear regression method in IEOR 242A Lectures 2–4, minimizing squared training residuals with an intercept. The regression tree and random forest used squared-error splits. We tried maximum depths of 2, 4 and 8 and minimum leaf sizes of 10 and 30. The forest averaged 150 bootstrap trees with a fixed seed of 242. We locked each setting using only the original-target validation MAE. For the sensitivity check we kept those same settings and clipped only the training targets to [-233.33, 221.40] pp, affecting 64 training rows.

## Results for the report

Zero change had the lowest validation MAE in the original-target comparison (105.79 pp) and the lowest overall test MAE (41.72 pp). Its test median absolute error was 2.76 pp. Among original-target models using historical changes, the best on validation was the random forest (195.44 pp, depth 4, minimum leaf size 30). Its test MAE was 71.50 pp and its median absolute error was 5.42 pp. Daniel receives both the forest and the benchmark to assess whether the forecasts improve company selection.

Historical changes had mixed value. Adding them lowered forest test MAE from 72.27 to 71.50 pp but raised median absolute error from 5.28 to 5.42 pp. They lowered the regression tree's test MAE from 91.26 to 73.19 pp and raised OLS test MAE from 102.79 to 123.10 pp. These are comparisons of the validation-selected settings for each feature set.

Clipping the forest's training outcomes lowered its test MAE from 71.50 to 42.92 pp and its median error from 5.42 to 4.76 pp. It still had a larger test MAE than zero change. Some clipped fits did beat zero change on validation. We kept clipping as a separately identified sensitivity check as planned. The dataset includes very large changes, which helps explain the gap between mean and median errors. Test year 2018 accounts for 2,336 of the 2,815 firms. The single validation year and uneven test-year counts limit generalization.

| Outcome year | Firms | Forest MAE | Forest median AE | Firms with large declines | Large-decline MAE | Large-decline median AE |
|---|---:|---:|---:|---:|---:|---:|
| 2016 | 193 | 284.15 | 6.33 | 42 | 1,019.76 | 28.20 |
| 2017 | 286 | 135.16 | 6.78 | 58 | 154.73 | 18.09 |
| 2018 | 2,336 | 46.14 | 5.28 | 226 | 104.21 | 16.24 |
| All years | 2,815 | 71.50 | 5.42 | 326 | 231.15 | 17.70 |

Table uses original-target random forest with historical changes. Errors are in pp.

## What to say on the slide

“We tested whether last year's movement in the financial ratios helps predict next year's profitability change. For the random forest, adding those changes reduced average test error by less than one percentage point. Handling the extreme training outcomes mattered much more. Clipping them brought forest error down from 71.50 to 42.92 points, close to the 41.72-point zero-change benchmark. Daniel can now test whether differences between company forecasts still help prioritize reviews.”

## AI assistance

ChatGPT helped write and run the forecasting code, check the exported forecasts and residuals, and draft the comparison slide and report notes.
