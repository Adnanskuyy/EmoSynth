# Filter funnel — F1..F6

- Judge: glm-5.3 (session c11ebaa4-ce3b-4655-a21c-23cb63d8a23d)
- Generator: deepseek-v4.1-flash@opencode-go-relay

|         |   generated |   F1_length_pass |   F2_english_pass |   F3_dedup_pass |   F4_test_contam_pass |   F5_dev_contam_drop |   F5_dev_contam_pass |   F6_judge_pass |
|:--------|------------:|-----------------:|------------------:|----------------:|----------------------:|---------------------:|---------------------:|----------------:|
| sadness |           2 |                2 |                 2 |               2 |                     2 |                    0 |                    2 |               2 |
| disgust |           2 |                2 |                 2 |               2 |                     2 |                    1 |                    1 |               1 |
| fear    |           2 |                2 |                 2 |               2 |                     2 |                    0 |                    2 |               2 |

## F7 margin log (0.85–0.90, logged not dropped)

- syn-sadness-000001 vs test: 0.8863
- syn-disgust-000001 vs test: 0.8763
- syn-sadness-000002 vs test: 0.863
- syn-fear-000001 vs test: 0.8641
- syn-disgust-000002 vs test: 0.8903
- syn-fear-000002 vs test: 0.8706
- syn-sadness-000001 vs dev: 0.8621
- syn-disgust-000001 vs dev: 0.8684
- syn-sadness-000002 vs dev: 0.8518
- syn-fear-000001 vs dev: 0.8624
- syn-fear-000002 vs dev: 0.8522
