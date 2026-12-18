# AHC Library

AtCoder Heuristic Contest 向けの C++20 のコード片と解法ノートです。

## 解法ノート

ダウンロード後、以下の HTML をブラウザーで開いてください。

- [AHC001〜074 の問題と解法](docs/ahc_overview.html) — キーワードや解法で絞り込めます。
- [ベイズ推定入門](docs/bayesian_inference_intro.html) — 袋から玉を取り出す例から始めて、情報量や MCMC を扱います。

## ライブラリ

[library/](library/) から使うファイルの内容を解答にコピーします。必要な標準ヘッダーと `std::` の名前解決は利用側で用意してください。

| 用途 | ファイル |
| --- | --- |
| 乱数・時間計測 | `random.cpp`, `timer.cpp` |
| 焼きなまし | `annealing.cpp` |
| ビームサーチ・バンディット | `beam.cpp`, `bandit.cpp`, `bandit_beam.cpp` |
| 木上のビームサーチ | `tree_beam.cpp`, `subtree_beam_selection.cpp` |
| データ構造 | `int_set.cpp`, `fast_array.cpp`, `hash_map.cpp`, `radix_heap.cpp`, `rollback_dsu.cpp` |
| 割当・順列最適化 | `hungarian.cpp`, `k_best_assignment.cpp`, `bounded_displacement.cpp` |

`bandit_beam.cpp` を使うときは `bandit.cpp` と `beam.cpp` を先に置きます。
`k_best_assignment.cpp` は `#include "hungarian.cpp"` を `hungarian.cpp` の内容で置き換えます。

[入力に応じたパラメータ調整](library/tuning/README.md) では、Python で学習し、提出用の C++ 関数を生成できます。
