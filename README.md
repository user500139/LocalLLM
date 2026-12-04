# LocalLLM 本机接口

供当前 Mac 上的程序调用。HTTP 服务监听 `127.0.0.1`。文字和图片可以通过已登录的 Codex CLI 请求模型，计入账号的 Codex 用量。原生音频通过 OpenAI Platform 的音频模型处理，按 API 用量计费。两条路径都在 OpenAI 云端推理。

| 客户端设置 | 值 |
| --- | --- |
| Base URL | `http://127.0.0.1:18765/v1` |
| Model | 文字和图片用 `codex-local`，语音理解或听写用 `gpt-audio-1.5` |
| API Key | 读取 `~/Library/Application Support/LocalLLM/api-token` 的文件内容，去掉末尾换行 |
| 认证 | `Authorization: Bearer <本机令牌>` |

首次启动时，服务会生成本机令牌。ChatGPT 登录由 Codex 管理。默认从 `PATH` 查找 `codex`。如果系统中安装了多份 Codex，可将要使用的 CLI 绝对路径保存到 `~/Library/Application Support/LocalLLM/codex-bin`，再用以下命令检查其登录状态。

```sh
codex_bin=$(cat "$HOME/Library/Application Support/LocalLLM/codex-bin")
"$codex_bin" login status
```

## 发送文字

```sh
sed 's/^/Authorization: Bearer /' "$HOME/Library/Application Support/LocalLLM/api-token" |
  curl --disable --noproxy '*' -sS http://127.0.0.1:18765/v1/chat/completions \
  -H @- \
  -H 'Content-Type: application/json' \
  -d '{"model":"codex-local","messages":[{"role":"user","content":"用一句话解释什么是采样率。"}]}'
```

回复在 `choices[0].message.content`。多轮调用时，由客户端在 `messages` 里传回此前的提问和回答，再追加本轮问题。每个请求独立。适配器把角色和消息一起交给 Codex；`system` 与 `developer` 在这里是对话标签，不提供官方 Chat Completions 的原生角色隔离。

## 发送图片

下面的 Python 示例使用标准库。将 `photo.png` 改为实际图片的位置。JPEG 和 WebP 分别使用 `image/jpeg` 和 `image/webp`。

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

image = base64.b64encode(Path("photo.png").read_bytes()).decode("ascii")
token = (Path.home() / "Library/Application Support/LocalLLM/api-token").read_text().strip()
messages = [{"role": "user", "content": [
    {"type": "text", "text": "请描述图片中最明显的特征。"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
]}]
request = Request(
    "http://127.0.0.1:18765/v1/chat/completions",
    data=json.dumps({"model": "codex-local", "messages": messages}).encode(),
    headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
)
with urlopen(request, timeout=240) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

## 发送语音并取得文字回答

选择 `gpt-audio-1.5`，将文字指令和 WAV 或 MP3 的 Base64 数据放在同一条消息里。模型能按指令逐字转写，也能听懂录音后摘要或回答问题。音频自动提交给官方 Chat Completions 接口。[OpenAI 音频聊天指南](https://developers.openai.com/api/docs/guides/audio-chat-completions)

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

folder = Path.home() / "Library/Application Support/LocalLLM"
token = (folder / "api-token").read_text().strip()
audio = base64.b64encode(Path("speech.wav").read_bytes()).decode("ascii")
body = {
    "model": "gpt-audio-1.5",
    "modalities": ["text"],
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "用一句话概括这段录音。"},
        {"type": "input_audio", "input_audio": {"format": "wav", "data": audio}},
    ]}],
}
req = Request("http://127.0.0.1:18765/v1/chat/completions",
              data=json.dumps(body).encode(),
              headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
with urlopen(req, timeout=120) as res:
    print(json.load(res)["choices"][0]["message"]["content"])
```

客户端使用原来的本机令牌。音频后端从服务进程环境或当前用户的私有文件 `~/Library/Application Support/LocalLLM/openai-api-key` 读取 OpenAI Platform API Key。该文件只含 Key 本身，权限设为 `0600`。换 Key 时只需更新本机私有配置。本地服务也接受旧模型名 `gpt-audio`，对应同名上游；OpenAI 公布的替代模型是 `gpt-audio-1.5`。[OpenAI 模型弃用公告](https://developers.openai.com/api/docs/deprecations)

## 能力范围

提供 `GET /v1/models` 和 `POST /v1/chat/completions`，均采用非流式 JSON。每个请求体最多 32 MiB。`codex-local` 支持文字、多轮历史及通过 Base64 data URL 传入的 PNG、JPEG、WebP 图片，每次最多 4 张，每张解码后最多 5 MiB、3200 万像素。音频模型支持文字和原生 `input_audio`，当前返回文字。所有模型都支持 `stream: false`、`n: 1`。

## 启停

在此目录运行以下命令。后台服务随当前 macOS 用户会话运行；重新登录系统后需要再次启动。

```sh
./local-llm start
./local-llm status
./local-llm stop
```

也可以单独运行 `python3 server.py` 在前台启动。健康检查地址是 `http://127.0.0.1:18765/health`。调用超时时可提高客户端超时设置。登录状态和账号额度可从 Codex 查看。[官方非交互模式说明](https://learn.chatgpt.com/docs/non-interactive-mode)
