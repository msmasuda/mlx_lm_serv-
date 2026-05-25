# mlx-lm OpenAI-compatible API

[mlx-lm](https://github.com/ml-explore/mlx-lm) をバックエンドに、FastAPI で OpenAI 互換の `/v1/chat/completions` を提供するシンプルなサーバーです。Apple Silicon 上でローカル LLM を動かし、OpenAI SDK や curl からそのまま呼び出せます。

ブラウザ用のチャット画面も同梱しており、追加のフロントエンド構築なしで会話を試せます。

## 要件

- macOS（Apple Silicon）
- Python 3.10+

## セットアップ

```bash
cd mlx_lm_serv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 必要ならモデル名を編集
```

## 起動

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

または:

```bash
python -m app.main
```

初回起動時、設定したモデルが Hugging Face からダウンロードされるため時間がかかります。

## チャット画面

サーバー起動後、ブラウザで次を開きます。

**http://localhost:8000/**

`app/static/index.html` を FastAPI から配信しています。同一オリジンで API に接続するため、CORS の設定は不要です。

### 機能

| 項目 | 説明 |
|------|------|
| ストリーミング表示 | `POST /v1/chat/completions`（`stream: true`）に接続し、返答を逐次表示 |
| 会話履歴 | 送信済みメッセージを保持し、マルチターン会話に対応 |
| モデル表示 | ヘッダーに `.env` の `MLX_MODEL` を表示（長い名前は省略、ホバーで全文） |
| 状態表示 | `/health` を参照し、「準備完了」「読み込み中…」などを表示（10 秒ごとに更新） |

### 操作

- **Enter** — 送信
- **Shift + Enter** — 改行

モデル読み込みが完了するまで（ヘッダーが「準備完了」になるまで）、送信を待ってください。

### モデルの変更

`.env` の `MLX_MODEL` を変更したあと、サーバーを再起動してください。チャット画面のモデル名は `/health` 経由で自動更新されます。

```env
MLX_MODEL=mlx-community/Mistral-7B-Instruct-v0.3-4bit
```

## 環境変数

| 変数 | デフォルト | 説明 |
|------|------------|------|
| `MLX_MODEL` | `mlx-community/Llama-3.2-3B-Instruct-4bit` | MLX モデル ID またはローカルパス |
| `HOST` | `0.0.0.0` | バインドアドレス |
| `PORT` | `8000` | ポート |

## API

### `POST /v1/chat/completions`

OpenAI Chat Completions と同様のリクエスト・レスポンス形式です。

**非ストリーミング例:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "こんにちは"}],
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

**ストリーミング例:**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "短い俳句を一首"}],
    "stream": true
  }'
```

### `GET /v1/models`

利用可能なモデル一覧（設定モデル 1 件）を返します。

### `GET /health`

サーバーとモデル読み込み状態を返します。チャット画面はこのエンドポイントでモデル名と状態を取得します。

```json
{
  "status": "ok",
  "model_loaded": true,
  "model": "mlx-community/Llama-3.2-3B-Instruct-4bit",
  "model_id": "Llama-3.2-3B-Instruct-4bit"
}
```

## OpenAI Python SDK から使う

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",
)

response = client.chat.completions.create(
    model="any",
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

## プロジェクト構成

```
app/
  config.py          # 環境変数・設定
  schemas.py         # OpenAI 互換 Pydantic モデル
  inference.py       # mlx-lm 推論ラッパー
  main.py            # FastAPI エントリポイント（`/` でチャット画面を配信）
  static/
    index.html       # チャット UI（HTML / CSS / JavaScript）
```
