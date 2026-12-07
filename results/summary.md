# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.22 | 0.20 | 1.00 | 945 | 7953 | live |
| base-tool-few | tool | few | 0.37 | 0.35 | 1.00 | 1915 | 10776 | live |
| base-sql-few | sql | few | 0.28 | 0.15 | 0.72 | 471 | 1785 | live |
| adapted-tool-zero | tool | zero | 0.97 | 0.95 | 1.00 | 1030 | 3025 | live |
| adapted-sql-few | sql | few | 0.45 | 0.45 | 1.00 | 471 | 1134 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "pass_k": {
  "base_best": 0.35,
  "adapted": 0.95
 },
 "tokens_per_solved": {
  "base_best": 10776,
  "adapted": 3025
 },
 "regression": {
  "contract": "sql",
  "base": 0.15,
  "adapted": 0.45,
  "delta": 0.3
 }
}
```
