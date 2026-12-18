# 入力に応じたパラメータ調整

入力の先頭行が `N M` の問題で、焼きなましの初期温度と終了温度を入力ごとに決める例です。
Pythonでいろいろな温度の組を試し、提出用のC++関数 `tuned_parameters` を生成します。

## 提出用のC++で使う

解答側で標準入力から `N M` を読みます。温度は入力に含まれないので、学習済みの関数で計算します。

```cpp
#include <iostream>
#include "tuned_policy.hpp"

int main() {
    int N, M;
    std::cin >> N >> M;
    // 残りの問題入力もここで読む

    auto [start_temp, end_temp] = tuned_parameters({double(N), double(M)});
    // この2つの温度を使って焼きなましを実行する
}
```

提出時は `#include "tuned_policy.hpp"` を生成したヘッダーの中身で置き換えます。

## Pythonで学習する

- `x = [N, M]` は入力から読み取る特徴量です。C++の関数に渡す順序と揃えます。
- `theta = [start_temp, end_temp]` は試す温度の組です。C++の戻り値もこの順序です。

問題に合わせて `run_and_score(path, theta, seed)` を用意します。
指定された入力ファイルと温度の組、乱数seedで解答を実行し、採点した生スコアを返す関数です。
学習中は解答側で `theta` を直接指定できるようにしておきます。

```python
from hashlib import sha256
from pathlib import Path
from library.tuning.session import Session

pool = []
for path in sorted(Path("tools/in").glob("*.txt")):
    data = path.read_bytes()
    N, M = map(int, data.splitlines()[0].split())
    pool.append(dict(path=str(path), sha256=sha256(data).hexdigest(), x=[N, M]))

state = Path("build/tuning/state.json")
contract = "solver-v1"  # 解法・採点方法・実行条件を識別する名前

if state.exists():
    session = Session.load(state, contract=contract)
else:
    # 最初の4入力で、初期温度と終了温度をそれぞれ2通り試す
    warmup = []
    for p in pool[:4]:
        for start in (10, 100):
            for end in (0.1, 1.0):
                theta = [start, end]
                score = run_and_score(p["path"], theta, 1)
                warmup.append(dict(input_sha256=p["sha256"], x=p["x"],
                                   theta=theta, solver_seed=1, score=score))

    session = Session.create(
        state, pool=pool, warmup=warmup, contract=contract,
        feature_bounds=[(20, 80), (1, 500)],  # N, M の範囲
        parameter_bounds=[(10, 100), (0.1, 1.0)],  # 初期温度, 終了温度の範囲
        budget=1000, sign=1,  # 初期評価込み。最大化は 1、最小化は -1
    )

while session.remaining:
    for job in session.ask():
        path = pool[job["index"]]["path"]
        score = run_and_score(path, job["theta"], job["solver_seed"])
        session.tell(job["id"], score)

session.export("build/tuning/export")
```

中断後は同じコードと入力順で再実行すると、未完了分から再開します。
出力先には未作成のディレクトリを指定し、生成された `tuned_policy.hpp` を解答と同じ場所に置きます。
